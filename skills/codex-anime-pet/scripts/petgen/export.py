"""Export an external character package as a relocatable Codex runtime.

The exporter checks package structure and byte provenance. It does not approve
animation quality or change the manifest's readiness/acceptance declarations.
No Python is imported from the character package or selected runtime directory.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import tempfile
import zipfile

from .windows_paths import exists, is_file, makedirs, native, open_path, plain, read_text, replace, resolve, walk_files, write_text


RUNTIME_FILES = (
    'requirements.txt', 'start.vbs', 'stop.vbs', 'launch.py', 'bridge.py',
    'native_transport.py', 'windows_branding.py', 'connection.py',
    'state_store.py', 'asset_bundle.py', 'lazy_assets.py', 'pet_recovery.py',
    'runtime_payload.py', 'scheduler.js', 'cel-timeline.js',
    'transition-router.js', 'volume-mesh.js', 'gpu-compositor.js',
    'renderer-player.js', 'renderer-presence.js', 'official-chatgpt-white.ico',
)
# The legacy runtime does not use this module; the generic renderer does.
OPTIONAL_RUNTIME_FILES = ('host-binding.js', 'model-renderer.js', 'model-preview.html', 'native-player.js')
MODEL_RUNTIME_FILES = (
    'host-binding.js', 'model-renderer.js', 'native-player.js',
    'model-preview.html', 'motion-runtime.js', 'expression-runtime.js', 'transition-runtime.js', 'action-position-runtime.js',
    'action-picker.js',
    'native_transport.py', 'lazy_assets.py',
)


def _relative(value, label):
    if (not isinstance(value, str) or not value or any(character in value for character in '\\:<>"|?*')
            or value.startswith('/') or any(part in ('', '.', '..') for part in value.split('/'))
            or any(part.endswith((' ', '.')) for part in value.split('/'))):
        raise ValueError(f'{label} must be a normalized package-relative path')
    parts = PurePosixPath(value).parts
    if any(re.fullmatch(r'(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?', part)
           for part in parts):
        raise ValueError(f'{label} contains a reserved Windows filename')
    return value


def _file(root, relative):
    path = root / relative
    if not resolve(path).is_relative_to(root) or not is_file(path):
        raise ValueError(f'Missing or escaping package file: {relative}')
    # A copied bundle must not retain links to the original machine.
    if any(Path(native(parent)).is_symlink() for parent in (path, *path.parents) if parent != root):
        raise ValueError(f'Package file cannot traverse a symbolic link: {relative}')
    return path


def validate_scene_cast(scene, character_id, label, *, allow_guest=False):
    actors = scene.get('actors', ())
    if scene.get('characterId', character_id) != character_id:
        raise ValueError('Scene must retain the primary character: '+label)
    if len(actors) <= 1:
        if allow_guest:
            raise ValueError('A duet must declare its primary character and guest: '+label)
        return
    if not allow_guest or len(actors) != 2:
        raise ValueError('Only an explicitly included duet may contain a guest: '+label)
    cast = {actor['actor']: actor['characterId'] for actor in actors}
    if (cast.keys() != {'main', 'partner'} or cast['main'] != character_id
            or not isinstance(cast['partner'], str) or not cast['partner'] or cast['partner'] == character_id):
        raise ValueError('A duet requires the primary character and one distinct guest: '+label)


def _outfit_surface(scene, resource_base, resources):
    """Compare the frozen render inputs separately from pose and motion."""

    def texture_digest(url):
        return resources[(resource_base / url).as_posix()]

    def materials(entries):
        return {name: {**item, 'textureURL': texture_digest(item['textureURL'])} if 'textureURL' in item else item
                for name, item in entries.items()}

    fields = ('positions', 'triangles', 'uv', 'known_faces', 'semantic_known_faces',
              'face_owners', 'vertex_owners', 'backFaceUV', 'backKnownFaces',
              'inferredMaterialAvailable', 'inferredBackMaterialAvailable', 'imageSize', 'textureSize', 'backTextureSize',
              'skin_joints', 'skin_weights', 'joint_rest', 'joint_names', 'joint_parents', 'joint_offsets',
              'expressionMorphs', 'gazeEyes', 'filteredMaterialOwners')
    back = texture_digest(scene['backTextureURL']) if 'backTextureURL' in scene else None
    return (texture_digest(scene['textureURL']), back, tuple(scene.get(name) for name in fields),
            materials({key: scene[key] for key in ('directionalPaint', 'directionalFlow', 'directionalCutout', 'frontUnderpaint') if key in scene}),
            materials(scene.get('expressionMaterials', {})),
            [{**item, 'materials': materials(item['materials'])} for item in scene.get('expressionMaterialGroups', [])])


def scene_dependencies(scene):
    dependencies = [(scene, field) for field in ('textureURL', 'backTextureURL', 'motionURL', 'positionStreamURL') if field in scene]
    groups = [scene.get('expressionMaterials', {})]
    groups.extend(group['materials'] for group in scene.get('expressionMaterialGroups', []))
    dependencies.extend((material, 'textureURL') for group in groups
                        for material in group.values() if 'textureURL' in material)
    dependencies.extend((scene[key], 'textureURL') for key in ('directionalPaint', 'directionalFlow', 'directionalCutout', 'frontUnderpaint') if key in scene)
    evidence = scene.get('materialEvidence', {})
    if (not isinstance(evidence, dict) or any(side not in ('front', 'back')
            or not isinstance(record, dict) or 'textureURL' not in record
            or not re.fullmatch(r'[a-f0-9]{64}', str(record.get('textureSha256', '')))
            for side, record in evidence.items())):
        raise ValueError('Material evidence requires front or back records with a texture URL and SHA-256')
    dependencies.extend((record, 'textureURL') for record in evidence.values())
    return dependencies


def _validate_scene_resources(scene, relative, resource_base, resources):
    back_fields = {'backTextureURL', 'backTextureSha256', 'backTextureSize'}
    if back_fields.intersection(scene) and not back_fields.issubset(scene):
        raise ValueError('Independent back texture needs a URL, SHA-256 and size: '+relative)
    for owner, field in scene_dependencies(scene):
        dependency = (resource_base / _relative(owner[field], 'Scene dependency')).as_posix()
        if dependency not in resources:
            raise ValueError(f'Scene dependency is not declared: {relative}: {dependency}')
        expected = owner.get(field.removesuffix('URL')+'Sha256')
        if (expected is not None or field == 'backTextureURL') and expected != resources[dependency]:
            raise ValueError(f'Scene dependency SHA-256 mismatch: {relative}: {dependency}')
    if 'textureURL' not in scene:
        raise ValueError('Scene requires a texture: '+relative)
    if scene.get('positionMode') == 'world-stream':
        if not scene.get('positionStreamURL') or not scene.get('positionStreamSha256'):
            raise ValueError('Position stream must be declared with its exact scene SHA256')
        if any(scene.get(field) for field in ('motionURL', 'motionTrack', 'performances')):
            raise ValueError('Snapshot stream cannot declare action playback')


def validate_package_cast(root, character):
    if character.get('guestPerformances'):
        raise ValueError('Choose frozen single-character outfit builds for assembly and export')
    root = resolve(root)
    character_id = character['characterId']
    resources = {item['path']: item['sha256'] for item in character['resources']}
    outfit_scenes = character.get('outfitScenes', {})
    if outfit_scenes and outfit_scenes.keys() != character['outfits'].keys():
        raise ValueError('Outfit scenes must cover the declared outfits')
    default = character.get('defaultOutfit')
    if (default is not None and default not in character['outfits']) or (outfit_scenes and default is None):
        raise ValueError('Invalid default outfit')
    scenes = dict.fromkeys((character['modelScene'], *outfit_scenes.values()))
    loaded = {}

    def read_scene(relative):
        _relative(relative, 'Outfit scene')
        if relative not in resources:
            raise ValueError('Scene is not a declared resource: '+relative)
        if relative not in loaded:
            scene = json.loads(read_text(_file(root, relative)))
            validate_scene_cast(scene, character_id, relative)
            resource_base = PurePosixPath()
            if relative not in scenes and scene.get('sceneResourceBase') != 'package-root':
                resource_base = PurePosixPath(relative).parent
            _validate_scene_resources(scene, relative, resource_base, resources)
            loaded[relative] = scene, resource_base
        return loaded[relative]

    by_scene = {}
    for relative in scenes:
        scene, resource_base = read_scene(relative)
        performances = by_scene[relative] = scene.get('performances', {})
        if performances:
            surface = _outfit_surface(scene, resource_base, resources)
        for action, record in performances.items():
            if action.startswith('duo.'):
                raise ValueError('New build requires a single-character performance: '+action)
            performance_path = record['sceneURL']
            performance, performance_base = read_scene(performance_path)
            if _outfit_surface(performance, performance_base, resources) != surface:
                raise ValueError('Performance changes the outfit mesh, rig or materials: '+action)
    return {outfit: by_scene[character.get('outfitScenes', {}).get(outfit, character['modelScene'])]
            for outfit in character['outfits']}


def _manifest_structure(manifest, resources, outfits, performances):
    assets = manifest.get('assets')
    if not isinstance(assets, dict) or not assets:
        raise ValueError('Runtime manifest needs declared assets')
    for name, relative in assets.items():
        if not isinstance(name, str) or not name:
            raise ValueError('Runtime asset IDs must be nonempty text')
        _relative(relative, f'asset {name}')
        if relative not in resources:
            raise ValueError(f'Runtime asset is not a declared resource: {relative}')
    groups = manifest.get('outfits')
    if not isinstance(groups, dict) or set(groups) != set(outfits):
        raise ValueError('Runtime outfit IDs must match character.json')
    for outfit, group in groups.items():
        if not isinstance(group, dict) or not isinstance(group.get('clips'), dict):
            raise ValueError(f'Outfit needs a clips map: {outfit}')
        clips = []
        performance_ids = set()
        for action, clip in group['clips'].items():
            if action.startswith('duo.'):
                raise ValueError('New build requires a single-character performance: '+action)
            if not isinstance(clip, dict) or not ('performanceScene' in clip or 'performanceMotion' in clip):
                clips.append(clip)
                continue
            performance_ids.add(action)
            performance = performances.get(outfit, {}).get(action, {})
            scene = _relative(clip.get('performanceScene'), 'Performance scene')
            motion = _relative(clip.get('performanceMotion'), 'Performance motion')
            if (scene != performance.get('sceneURL') or scene not in resources
                    or motion != performance.get('motionURL') or motion not in resources
                    or performance.get('motionSha256') != resources[motion]):
                raise ValueError(f'Performance clip must match declared scene and motion: {outfit}/{action}')
            duration = clip.get('duration')
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0 or type(clip.get('loop')) is not bool:
                raise ValueError(f'Performance needs finite duration and loop status: {outfit}/{action}')
        dances = group.get('dances', {})
        if not isinstance(dances, dict):
            raise ValueError(f'Outfit dances must be a map: {outfit}')
        if performance_ids != performances.get(outfit, {}).keys():
            raise ValueError('Runtime and outfit scene performance IDs differ: '+outfit)
        clips.extend(dances.values())
        if 'look' in group:
            clips.append(group['look'])
        atlas = group.get('nativeAtlas')
        if atlas is not None and atlas not in assets:
            raise ValueError(f'Unknown native atlas: {outfit}/{atlas}')
        for clip in clips:
            if not isinstance(clip, dict) or not isinstance(clip.get('frames'), list) or not clip['frames']:
                raise ValueError(f'Clip needs nonempty frames: {outfit}')
            for frame in clip['frames']:
                if not isinstance(frame, dict):
                    raise ValueError(f'Frame must be an object: {outfit}')
                duration = frame.get('duration')
                if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f'Frame needs finite positive duration: {outfit}')
                if not isinstance(frame.get('layers'), list) or not frame['layers']:
                    raise ValueError(f'Frame needs layers: {outfit}')
                for layer in frame['layers']:
                    if not isinstance(layer, dict) or layer.get('asset') not in assets:
                        raise ValueError(f'Layer references undeclared asset: {outfit}')
                    for field in ('source', 'target'):
                        bounds = layer.get(field)
                        if (not isinstance(bounds, list) or len(bounds) != 4
                                or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
                                or bounds[2] <= 0 or bounds[3] <= 0):
                            raise ValueError(f'Layer needs finite positive {field} bounds: {outfit}')
    # Nested face/motion resources use the same asset field as base layers.
    def references(value):
        if isinstance(value, dict):
            if 'asset' in value and value['asset'] not in assets:
                raise ValueError(f'Unknown nested runtime asset: {value["asset"]}')
            for item in value.values():
                references(item)
        elif isinstance(value, list):
            for item in value:
                references(item)
    references(groups)


def validate_package_structure(root, character, manifest):
    if not isinstance(manifest, dict) or manifest.get('version') != 2:
        raise ValueError('Codex runtime manifest must have version 2')
    resources = {item['path']: item['sha256'] for item in character['resources']}
    performances = {}
    if character.get('guestPerformances') or manifest.get('schedule', {}).get('duoScenes'):
        raise ValueError('Build a single-character revision before exporting this package')
    if character.get('runtimeKind') == 'local-model-v1':
        for field in ('modelScene', 'outfitScenes', 'defaultOutfit'):
            if manifest.get(field) != character.get(field):
                raise ValueError('Character and runtime manifest must agree on '+field)
        performances = validate_package_cast(root, character)
        for outfit in character['outfits'].values():
            if 'model' in outfit and _relative(outfit['model'], 'Outfit model') not in resources:
                raise ValueError('Outfit model is not a declared resource: '+outfit['model'])
    _manifest_structure(manifest, resources, character['outfits'], performances)


def export_codex(package_root, output_root, runtime_root, host_id):
    """Validate declared inputs once, copy a closed runtime, and publish its ZIP.

    Resource paths and manifest asset paths are relative to package_root. The
    resource manifest itself must be declared in resources with its SHA-256.
    runtimeKind='local-model-v1' requires the complete generic JS runtime;
    those modules come from package_root and must match its runtimeModules.
    Newer builds lock non-JavaScript runtime bytes in runtimeSupportFiles.
    runtime_root supplies the legacy runtime's compatibility files.
    omitted runtimeKind retains the legacy runtime's compatibility file set.
    output_root and its sibling output_root.name + '.zip' must not exist.
    """
    package_root = resolve(package_root)
    runtime_root = resolve(runtime_root)
    output_root = Path(plain(Path(output_root).absolute()))
    archive = output_root.with_name(output_root.name + '.zip')
    if not isinstance(host_id, str) or not host_id.strip():
        raise ValueError('An explicit Codex host pet ID is required')
    if exists(output_root) or exists(archive):
        raise FileExistsError('Preserve the existing export; choose a new output directory')
    resolved_output = resolve(output_root)
    if (resolved_output.is_relative_to(package_root)
            or resolved_output.is_relative_to(runtime_root)
            or package_root.is_relative_to(resolved_output)
            or runtime_root.is_relative_to(resolved_output)):
        raise ValueError('Export directory must be separate from package and runtime inputs')
    with open_path(_file(package_root, 'character.json'), 'rb') as source:
        character_bytes = source.read()
    character = json.loads(character_bytes)
    if not isinstance(character, dict) or character.get('schemaVersion') != 1:
        raise ValueError('character.json must have schemaVersion 1')
    for field in ('characterId', 'displayName'):
        if not isinstance(character.get(field), str) or not character[field].strip():
            raise ValueError(f'character.json needs {field}')
    if type(character.get('revision')) not in (str, int) or not str(character['revision']):
        raise ValueError('character.json needs a revision')
    runtime_kind = character.get('runtimeKind', 'legacy')
    if runtime_kind not in ('legacy', 'local-model-v1'):
        raise ValueError(f'Unsupported runtimeKind: {runtime_kind}')
    required_runtime = (tuple(name for name in MODEL_RUNTIME_FILES
                              if name not in ('action-position-runtime.js', 'action-picker.js')
                              or name in character.get('runtimeModules', {}))
                        if runtime_kind == 'local-model-v1' else RUNTIME_FILES)
    optional_runtime = () if runtime_kind == 'local-model-v1' else OPTIONAL_RUNTIME_FILES
    outfits = character.get('outfits')
    if not isinstance(outfits, dict) or not outfits or any(not isinstance(key, str) or not key for key in outfits):
        raise ValueError('character.json needs a nonempty outfit map')
    entries = character.get('resources')
    if not isinstance(entries, list) or not entries:
        raise ValueError('character.json needs declared resources')
    resources = {}
    reserved = {name.casefold() for name in (*required_runtime, *optional_runtime, 'character.json', 'manifest.json', 'export-report.json')}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Resource entries must be objects')
        relative = _relative(entry.get('path'), 'resource path')
        if relative.casefold() in reserved:
            raise ValueError(f'Resource collides with a runtime file: {relative}')
        reserved.add(relative.casefold())
        if not isinstance(entry.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', entry['sha256']):
            raise ValueError(f'Resource needs SHA-256: {relative}')
        if not isinstance(entry.get('kind'), str) or not entry['kind']:
            raise ValueError(f'Resource needs kind: {relative}')
        resources[relative] = (entry['sha256'], _file(package_root, relative))
    manifest_relative = _relative(character.get('runtimeManifest'), 'runtimeManifest')
    if manifest_relative not in resources:
        raise ValueError('runtimeManifest must be declared in resources')
    runtime_source = package_root if runtime_kind == 'local-model-v1' else runtime_root
    runtime_files = {name: _file(runtime_source, name) for name in required_runtime}
    runtime_files.update({name: _file(runtime_source, name) for name in optional_runtime
                          if exists(runtime_source / name)})
    runtime_content = {}
    for name, path in runtime_files.items():
        with open_path(path, 'rb') as source:
            runtime_content[name] = source.read()
    support_frozen = False
    if runtime_kind == 'local-model-v1':
        runtime_hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in runtime_content.items()}
        modules = {name: digest for name, digest in runtime_hashes.items() if name.endswith('.js')}
        if character.get('runtimeModules') != modules:
            raise ValueError('Frozen model runtimeModules differ from its packaged module bytes')
        if 'runtimeSupportFiles' in character:
            support = {name: digest for name, digest in runtime_hashes.items() if name not in modules}
            if character['runtimeSupportFiles'] != support:
                raise ValueError('Frozen model runtimeSupportFiles differ from its packaged support bytes')
            support_frozen = True
    makedirs(output_root.parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='petgen-export-', dir=native(output_root.parent, force=True)) as temporary:
        workspace = Path(plain(temporary))
        stage = workspace / 'runtime'
        makedirs(stage)
        inventory = {}
        for relative, (expected, source) in resources.items():
            target = stage / relative
            makedirs(target.parent, exist_ok=True)
            checksum = hashlib.sha256()
            with open_path(source, 'rb') as incoming, open_path(target, 'wb') as outgoing:
                for block in iter(lambda: incoming.read(1024 * 1024), b''):
                    checksum.update(block)
                    outgoing.write(block)
            if checksum.hexdigest() != expected:
                raise ValueError(f'Resource SHA-256 mismatch: {relative}')
            inventory[relative] = expected
        manifest = json.loads(read_text(stage / manifest_relative))
        validate_package_structure(stage, character, manifest)
        manifest['petId'] = host_id
        for relative, raw in runtime_content.items():
            with open_path(stage / relative, 'wb') as target:
                target.write(raw)
            inventory[relative] = hashlib.sha256(raw).hexdigest()
        with open_path(stage / 'character.json', 'wb') as target:
            target.write(character_bytes)
        inventory['character.json'] = hashlib.sha256(character_bytes).hexdigest()
        exported_manifest = json.dumps(manifest, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8')
        with open_path(stage / 'manifest.json', 'wb') as target:
            target.write(exported_manifest)
        inventory['manifest.json'] = hashlib.sha256(exported_manifest).hexdigest()
        report = {
            'schemaVersion': 1, 'characterId': character['characterId'], 'runtimeKind': runtime_kind,
            'hostId': host_id, 'files': inventory,
            'structureValidated': True, 'resourceHashesValidated': True,
            'frozenRuntimeSupportFilesValidated': support_frozen,
            'visualAcceptanceEvaluated': False, 'nativeAcceptanceEvaluated': False,
            'installed': False,
        }
        write_text(stage / 'export-report.json', json.dumps(report, ensure_ascii=False, indent=2))
        staged_archive = workspace / 'runtime.zip'
        with zipfile.ZipFile(native(staged_archive), 'w', zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(walk_files(stage)):
                bundle.write(native(path), path.relative_to(stage).as_posix())
        replace(stage, output_root)
        replace(staged_archive, archive)
    return {'outputRoot': str(output_root), 'archive': str(archive), **report}
