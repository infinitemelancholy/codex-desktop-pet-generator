"""Assemble explicit frozen outfit builds without changing project selection."""
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import uuid

from .export import (MODEL_RUNTIME_FILES, _file, _relative, scene_dependencies,
                     validate_package_structure)
from .project import SKILL_ROOT, load_project, primary_character, sha256, write_json
from .quality import GATES, refresh_evidence
from .windows_paths import (copyfile, exists, is_dir, makedirs, native, read_text, remove_tree,
                            rename, resolve, walk_files)


def _relocate_dependencies(dependencies, declared, prefix):
    for owner, field in dependencies:
        relative = owner[field]
        if relative not in declared:
            raise ValueError('Scene dependency is not a declared package-root resource')
        owner[field] = prefix+relative


def assemble_builds(project, outfit_revisions, *, revision=None):
    """Return a candidate buildRecord for the caller to register explicitly.

    Mapping order explicitly selects the default outfit (its first entry).
    outfitScenes maps each appearance to a scene whose texture/motion URLs are
    package-root relative, matching RuntimeBridge's resource resolution.
    Each selected source revision is copied once, even if several appearances
    use it. Only scene resource URLs and the combined manifests change.
    """
    root, document = load_project(project)
    character_id = primary_character(document)['id']
    if not isinstance(outfit_revisions, dict) or not outfit_revisions:
        raise ValueError('Explicit outfit-to-build mapping required')
    for outfit in outfit_revisions:
        if '/' in _relative(outfit, 'Outfit ID'):
            raise ValueError('Outfit IDs must be single path-safe names')
    if len({outfit.casefold() for outfit in outfit_revisions}) != len(outfit_revisions):
        raise ValueError('Outfit IDs must have distinct Windows paths')
    revision = 'assembled-'+uuid.uuid4().hex[:12] if revision is None else revision
    if '/' in _relative(revision, 'Revision'):
        raise ValueError('Revision must be a single path-safe name')
    target = root / 'builds' / revision
    evidence_root = root / 'evidence' / revision
    evidence_target = evidence_root / 'quality.json'
    if (exists(target) or exists(evidence_root)
            or any(str(item['revision']).casefold() == revision.casefold() for item in document['builds'])):
        raise FileExistsError('Preserve existing build and evidence revision')
    sources, checked_sources = [], {}
    for outfit, source_revision in outfit_revisions.items():
        selected = next((item for item in document['builds'] if item['revision'] == source_revision), None)
        if selected is None:
            raise ValueError('Unknown source build: '+str(source_revision))
        if source_revision not in checked_sources:
            build = resolve(root / selected['path'])
            if not build.is_relative_to(root):
                raise ValueError('Source build escapes private project')
            build_path = Path(native(build, force=True))
            character_bytes = _file(build_path, 'character.json').read_bytes()
            package = json.loads(character_bytes)
            if package.get('runtimeKind') != 'local-model-v1':
                raise ValueError('Assembly requires a frozen local-model outfit build')
            if package['revision'] != source_revision:
                raise ValueError('Source package revision mismatch: '+str(source_revision))
            if package['characterId'] != character_id:
                raise ValueError('Outfit assembly requires the project character: '+character_id)
            for name, expected in package.get('runtimeModules', {}).items():
                if sha256(_file(build_path, _relative(name, 'Runtime module'))) != expected:
                    raise ValueError('Source build runtime module changed: '+name)
            for name, expected in package.get('runtimeSupportFiles', {}).items():
                if sha256(_file(build_path, _relative(name, 'Runtime support file'))) != expected:
                    raise ValueError('Source build runtime support file changed: '+name)
            ledger = refresh_evidence(json.loads(read_text(root / 'evidence' / str(source_revision) / 'quality.json')))
            if ledger['revision'] != source_revision:
                raise ValueError('Source quality ledger revision mismatch')
            checked_sources[source_revision] = build_path, package, hashlib.sha256(character_bytes).hexdigest(), ledger
        build, package, package_hash, ledger = checked_sources[source_revision]
        if outfit not in package['outfits']:
            raise ValueError('Source build does not explicitly contain outfit '+outfit)
        sources.append((outfit, source_revision, build, package, package_hash, ledger))

    stage_name = '.'+revision+'-'+uuid.uuid4().hex[:8]
    stage = target.with_name(stage_name)
    evidence_stage = evidence_root.with_name(stage_name)
    makedirs(stage)
    published_build = False
    try:
        scenes, outfits, clips, origins, quality_items, quality_gates = {}, {}, {}, [], {}, {}
        capabilities = {field: {} for field in ('requiredCapabilities', 'executableCapabilities')}
        unavailable_actions = []
        default_scene, closures, rewritten_scenes = None, {}, {}
        for outfit, source_revision, build, package, package_hash, ledger in sources:
            if source_revision not in closures:
                prefix = 'appearances/'+outfit+'/'
                appearance = stage / prefix
                declared, folded = set(), set()
                for resource in package['resources']:
                    relative = _relative(resource['path'], 'Source resource')
                    parts = PurePosixPath(relative)
                    if '__pycache__' in parts.parts or parts.suffix in ('.pyc', '.pyo'):
                        continue
                    if relative.casefold() in folded:
                        raise ValueError('Source resource path collision: '+relative)
                    folded.add(relative.casefold())
                    path = _file(build, relative)
                    destination = appearance / relative
                    makedirs(destination.parent, exist_ok=True)
                    copyfile(path, destination)
                    if sha256(destination) != resource['sha256']:
                        raise ValueError('Copied outfit resource hash mismatch: '+relative)
                    declared.add(relative)
                source_manifest_relative = _relative(package['runtimeManifest'], 'Source runtime manifest')
                if source_manifest_relative not in declared:
                    raise ValueError('Source runtime manifest is not a declared resource')
                source_manifest = json.loads(read_text(appearance / source_manifest_relative))
                validate_package_structure(appearance, package, source_manifest)
                closures[source_revision] = prefix, appearance, declared, source_manifest
            prefix, appearance, declared, source_manifest = closures[source_revision]
            scene_relative = package.get('outfitScenes', {}).get(outfit, package['modelScene'])
            scene = json.loads(read_text(appearance / scene_relative))
            performances = tuple(scene.get('performances', {}).values())
            performance_scenes = dict.fromkeys(performance['sceneURL'] for performance in performances)
            _relocate_dependencies(scene_dependencies(scene), declared, prefix)
            _relocate_dependencies(((performance, field) for performance in performances
                                    for field in ('sceneURL', 'motionURL') if field in performance), declared, prefix)
            for relative in performance_scenes:
                performance = json.loads(read_text(appearance / relative))
                if performance.get('sceneResourceBase') == 'package-root':
                    _relocate_dependencies(scene_dependencies(performance), declared, prefix)
                    rewritten_scenes.setdefault(appearance / relative, performance)
            scene.update(revision=revision, sourceRevision=source_revision,
                         sceneResourceBase='package-root')
            rewritten_scenes[appearance / scene_relative] = scene
            scenes[outfit] = prefix+scene_relative
            if default_scene is None:
                default_scene = scene
            outfit_data = copy.deepcopy(package['outfits'][outfit])
            if 'model' in outfit_data:
                outfit_data['model'] = prefix+outfit_data['model']
            outfits[outfit] = outfit_data
            group = copy.deepcopy(source_manifest['outfits'][outfit])
            _relocate_dependencies(((clip, field) for clip in group['clips'].values()
                                    for field in ('performanceScene', 'performanceMotion') if field in clip), declared, prefix)
            assets = source_manifest['assets']

            def relocate(value):
                if isinstance(value, dict):
                    for key, item in value.items():
                        if key in ('asset', 'nativeAtlas'):
                            if item not in assets:
                                raise ValueError('Unknown outfit asset reference')
                            value[key] = outfit+'::'+item
                        else:
                            relocate(item)
                elif isinstance(value, list):
                    for item in value:
                        relocate(item)

            relocate(group)
            clips[outfit] = group
            origins.append(dict(outfit=outfit, revision=source_revision,
                           characterPackageSha256=package_hash,
                           assets={outfit+'::'+key:prefix+value for key,value in assets.items()}))
            selected_ids = {identity for identity, item in ledger['items'].items()
                            if item['outfit'] == outfit and item['category'] != 'assemblies'}
            for identity in selected_ids:
                if identity in quality_items:
                    raise ValueError('Quality item collision during outfit assembly')
                quality_items[identity] = copy.deepcopy(ledger['items'][identity])
            for identity, gate in ledger['gates'].items():
                if gate['item'] in selected_ids:
                    quality_gates[identity] = dict(copy.deepcopy(gate), reusedFromRevision=source_revision)
            for field, selected in capabilities.items():
                if outfit in ledger.get(field, {}):
                    selected[outfit] = copy.deepcopy(ledger[field][outfit])
            unavailable_actions.extend(copy.deepcopy(item) for item in ledger.get('unavailableRequiredActions', [])
                                       if item['outfit'] == outfit)
        for path, scene in rewritten_scenes.items():
            write_json(path, scene, compact=True)
        for name in MODEL_RUNTIME_FILES:
            copyfile(SKILL_ROOT / 'assets/runtime' / name, stage / name)
        default_outfit = next(iter(outfit_revisions))
        default_scene.update(outfitScenes=scenes, defaultOutfit=default_outfit,
                             sceneResourceBase='package-root')
        write_json(stage / 'model-scene.json', default_scene, compact=True)
        assets = {key:value for origin in origins for key,value in origin['assets'].items()}
        manifest = dict(version=2, petId='bound-by-explicit-host', characterId=character_id,
                        assets=assets, outfits=clips, modelScene='model-scene.json',
                        outfitScenes=scenes, defaultOutfit=default_outfit, ready=False,
                        completeModelPassed=False, fullActionPassed=False)
        write_json(stage / 'runtime/manifest.json', manifest)
        report = dict(revision=revision, assemblySourceRevisions=outfit_revisions,
                      outfits=list(outfits), defaultOutfit=default_outfit,
                      resourceClosureCopied=True, completeModelPassed=False,
                      fullActionPassed=False, nativeVisualPassed=False, installed=False)
        write_json(stage / 'build-report.json', report)
        runtime_names = MODEL_RUNTIME_FILES
        resources = [dict(path=path.relative_to(stage).as_posix(), sha256=sha256(path), kind=path.suffix[1:] or 'file')
                     for path in sorted(walk_files(stage))
                     if path.relative_to(stage).as_posix() not in runtime_names
                     and '__pycache__' not in path.relative_to(stage).parts
                     and path.suffix not in ('.pyc', '.pyo')]
        package = dict(schemaVersion=1, runtimeKind='local-model-v1', characterId=character_id,
                       displayName=document['displayName'], revision=revision, style=document['style'],
                       outfits=outfits, runtimeManifest='runtime/manifest.json', modelScene='model-scene.json',
                       outfitScenes=scenes, defaultOutfit=default_outfit, resources=resources,
                       runtimeModules={name:sha256(stage/name) for name in runtime_names if name.endswith('.js')},
                       runtimeSupportFiles={name:sha256(stage/name) for name in runtime_names if not name.endswith('.js')},
                       sources=[dict(outfit=origin['outfit'], revision=origin['revision'],
                                     characterPackageSha256=origin['characterPackageSha256']) for origin in origins])
        write_json(stage / 'character.json', package)
        validate_package_structure(stage, package, manifest)
        assembly_id = 'assembly:'+revision
        quality_items[assembly_id] = dict(category='assemblies', outfit=default_outfit,
                                          dependencies=[identity for identity in quality_items if identity.startswith('model:')])
        for gate in GATES:
            quality_gates[assembly_id+'/'+gate] = dict(item=assembly_id, gate=gate, status='unrun', evidence=[])
        ledger = dict(schema='petgen-quality-v1', revision=revision, items=quality_items,
                      gates=quality_gates, userAccepted=dict(status='unrun', evidence=[]))
        ledger.update({field: selected for field, selected in capabilities.items() if selected})
        if capabilities['requiredCapabilities'] or unavailable_actions:
            ledger['unavailableRequiredActions'] = unavailable_actions
        write_json(evidence_stage / 'quality.json', ledger)
        rename(stage, target)
        published_build = True
        rename(evidence_stage, evidence_root)
    except Exception:
        for unpublished in (target if published_build else stage, evidence_stage):
            if is_dir(unpublished):
                remove_tree(unpublished)
        raise
    record = dict(revision=revision, path=target.relative_to(root).as_posix(),
                  sourceRevisions=dict(outfit_revisions), completeModelPassed=False,
                  fullActionPassed=False, installed=False)
    return dict(buildRoot=str(target), qualityPath=str(evidence_target), buildRecord=record,
                outfitScenes=scenes,
                projectRecordUpdated=False, **report)
