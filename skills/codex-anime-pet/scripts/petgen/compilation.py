"""Build a frozen local model and real rig-bound motion preview."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import shutil
import uuid

import numpy as np
from PIL import Image

from .compact import build_compact_mesh
from .contact_occlusion import contact_depth_faces, freeze_contact_layer
from .expression import build_facial_binding
from .export import MODEL_RUNTIME_FILES
from .materials import apply_directional_patches, copy_hidden_eye_paint, stabilize_directional_paint
from .mesh import load_npz, save_npz
from .motion import bind_rig_sample, default_action_tracks, is_motion_action, DEFAULT_ACTION_IDS
from .motion_influence import unskinned_observed_motion_joints
from .rig_motion import compile_project_rig_motion_overrides
from .motion_reference import compile_project_motion_overrides
from .multiview import build_registered_views
from .part_binding import bind_surface_parts
from .motion_bounds import RENDER_BOUNDS_MODE, derive_solo_render_bounds
from .position_streams import ACTION_SCHEMA, load_position_stream
from .posed_alpha import registered_surface_alpha
from .project import SKILL_ROOT, load_project, primary_character, sha256, write_json
from .quality import create_ledger, summarize, apply_capabilities
from .rig import build_rig, reconcile_material_seams
from .semantics import parse_descriptor
from .support import solve_support
from .surface_depth import bake_surface_depth
from .transitions import DRAG_HOLD, DRAG_RELEASE
from .windows_paths import is_dir, is_file, read_text, copyfile, makedirs, native, rename, remove_tree, replace, resolve, walk_files


@contextmanager
def _stage_build(root, revision, project):
    target = root / 'builds' / revision
    evidence = root / 'evidence' / revision
    stage = target.with_name('.' + revision)
    evidence_stage = evidence.with_name(stage.name)
    makedirs(stage)
    published_build = published_evidence = False
    index = '.project-index.json'
    try:
        yield stage, evidence_stage
        # Keep the pending index with this build so a failed replacement can roll it back too.
        write_json(evidence_stage / index, project)
        rename(stage, target)
        published_build = True
        rename(evidence_stage, evidence)
        published_evidence = True
        replace(evidence / index, root / 'project.json')
    except Exception:
        for unpublished in (target if published_build else stage,
                            evidence if published_evidence else evidence_stage):
            if is_dir(unpublished):
                remove_tree(unpublished)
        raise


def _validate_view_visibility(samples):
    if (not isinstance(samples, list) or len(samples) < 2
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(v) not in (int, float) or not math.isfinite(v) for v in pair)
                   or not 0 <= pair[1] <= 1 for pair in samples)
            or samples[0][0] != 0 or samples[-1][0] != 360 or samples[0][1] != samples[-1][1]
            or any(b[0] <= a[0] for a, b in zip(samples, samples[1:]))):
        raise ValueError('View visibility needs increasing yaw samples over a closed 0 to 360 degree turn')


def _validate_transition_recovery(rules, motions):
    if not isinstance(rules, dict):
        raise ValueError('Transition recovery requires a source-to-recovery map')
    ordinary = {action for action in motions if not action.startswith('interaction.drag.')}
    destinations = ordinary.copy()
    if DRAG_HOLD in motions and DRAG_RELEASE in motions:
        destinations.add(DRAG_HOLD)
    for source, rule in rules.items():
        if source not in ordinary or motions[source]['loop'] or not isinstance(rule, dict):
            raise ValueError(f'Transition recovery needs a compiled nonlooping source action: {source}')
        phase, duration = rule.get('phaseMs'), rule.get('maxDurationMs')
        if (not isinstance(phase, list) or len(phase) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in phase)
                or not 0 <= phase[0] < phase[1] <= motions[source]['durationMs']
                or type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
                or type(rule.get('duringEntry', False)) is not bool):
            raise ValueError(f'Invalid transition recovery interval or duration for {source}')
        targets = rule.get('destinations')
        if (not isinstance(targets, list) or not targets
                or any(not isinstance(target, str) or target == source or target not in destinations
                       for target in targets)):
            raise ValueError(f'Transition recovery for {source} needs executable destination actions')


def build_project(directory, image_id, descriptor_path, owner_mask_path, *, outfit_id="default", max_cell_size=12, view_specification=None, frozen_model=None, position_stream=None):
    if position_stream is not None and frozen_model is None:
        raise ValueError("Position stream requires an exact frozen --model vertex order")
    root, project = load_project(directory)
    source = next((item for item in project["references"] if item["id"] == image_id), None)
    if source is None or "imageSize" not in source:
        raise ValueError("Select an imported character image")
    if source["role"] == "underlayer":
        raise ValueError("An underlayer omits a visible part. Select the complete character image for --image.")
    primary_character(project, source['characterId'])
    if source['outfitId'] != outfit_id:
        raise ValueError(f"Source belongs to outfit {source['outfitId']}; select it with --outfit")
    if source.get("review") == "failed" or not source.get("mayBeReference", True):
        raise ValueError("Rejected or unreviewed generated art cannot become a model source")
    with Image.open(native(root / source["path"])) as image:
        pixels = np.array(image.convert("RGBA"), dtype=np.uint8)
    raw_descriptor = json.loads(Path(descriptor_path).read_text("utf8"))
    source_owners = np.load(owner_mask_path, allow_pickle=False)
    descriptor = parse_descriptor(raw_descriptor, image_size=(pixels.shape[1], pixels.shape[0]),
                                  owner_mask=source_owners if frozen_model is None else None,
                                  source_alpha=pixels[:, :, 3])
    view_report = None
    frozen_header = None
    frozen_sha = None
    if frozen_model is not None:
        mesh, frozen_header = load_npz(frozen_model)
        frozen_sha = sha256(frozen_model)
        if not np.array_equal(mesh['texture'], pixels):
            raise ValueError('Frozen model does not use this canonical source RGBA')
        if frozen_header.get('outfitId', outfit_id) != outfit_id:
            raise ValueError('Frozen model belongs to a different outfit')
        paint = mesh.get('material_atlas', mesh['texture']).copy()
    elif view_specification is None:
        mesh = build_compact_mesh(pixels, source_owners, max_cell_size=max_cell_size,
                                  observed_material_mask=pixels[:, :, 3] > 0)
        paint = pixels
    else:
        explicit_binding = ('sewnOwnerPairs', 'ownerJointWeights', 'ownerWeightProfiles', 'ownerWeightBands',
                            'bindingUnknownWeightContinuation', 'bindingWeightRegions', 'unknownWeightRegions',
                            'surfacePartBindings', 'materialSkinSeams', 'footSkinBindings')
        automatic_binding = not any(field in raw_descriptor for field in explicit_binding)
        mesh, paint, view_report = build_registered_views(
            root, project, view_specification, source,
            binding_joints=descriptor["rigDescriptor"]["joints"] if automatic_binding else None)
    alpha_registration = registered_surface_alpha(mesh, source, view_report, frozen_header, project, root)
    inferred_material = mesh.get('inferred_material_available')
    if inferred_material is not None and (inferred_material.shape != (len(mesh['triangles']),)
                                          or inferred_material.dtype.kind != 'b'):
        raise ValueError('Inferred material availability must be booleans per face')
    elevation_chart = mesh.get('canonical_elevation_chart')
    if elevation_chart is not None:
        if (elevation_chart.shape != (len(mesh['positions']), 3)
                or elevation_chart.dtype.kind != 'f'
                or not np.isfinite(elevation_chart).all()
                or not ((elevation_chart == -1).all(axis=1)
                        | (((elevation_chart[:, :2] >= 0) & (elevation_chart[:, :2] <= 1)).all(axis=1)
                           & (elevation_chart[:, 2] > 0) & (elevation_chart[:, 2] < 1))).all()):
            raise ValueError('Canonical elevation paint requires alternate atlas UV and view cutoff per vertex')
        corner_cutoff = elevation_chart[:, 2][mesh['triangles']]
        if (corner_cutoff != corner_cutoff[:, :1]).any():
            raise ValueError('Canonical elevation paint requires a complete source chart per triangle')
    back_fields = {'back_face_uv', 'back_known_faces'} & mesh.keys()
    if back_fields:
        if back_fields != {'back_face_uv', 'back_known_faces'}:
            raise ValueError('Back material requires back_face_uv and back_known_faces together')
        back_uv, back_known = mesh['back_face_uv'], mesh['back_known_faces']
        if (back_uv.shape != (len(mesh['triangles']), 3, 2)
                or back_uv.dtype.kind not in 'fiu' or not np.isfinite(back_uv).all()
                or np.any((back_uv < 0) | (back_uv > 1))
                or back_known.shape != (len(mesh['triangles']),) or back_known.dtype.kind != 'b'):
            raise ValueError('Back material needs atlas UV per triangle corner and availability booleans per face')
    inferred_back_material = mesh.get('inferred_back_material_available')
    paint_evidence = mesh.get('material_evidence')
    reverse_evidence = mesh.get('back_material_evidence')
    reverse_paint = mesh.get('back_material_atlas')
    if reverse_paint is not None and (not back_fields or reverse_paint.ndim != 3
                                      or reverse_paint.shape[2] != 4 or reverse_paint.dtype != np.uint8
                                      or min(reverse_paint.shape[:2]) < 1):
        raise ValueError('A separate reverse atlas requires RGBA8 pixels and registered back-face UVs')
    if inferred_back_material is not None:
        if not back_fields:
            raise ValueError('Inferred back material requires explicit back_face_uv and back_known_faces')
        if inferred_back_material.shape != (len(mesh['triangles']),) or inferred_back_material.dtype.kind != 'b':
            raise ValueError('Inferred back material availability must be booleans per face')
    for name, evidence, source_image in (
            ('front', paint_evidence, paint), ('back', reverse_evidence, reverse_paint)):
        if evidence is not None and (source_image is None or evidence.shape != source_image.shape or evidence.dtype != np.uint8):
            raise ValueError(f'Material evidence requires one RGBA8 texel per {name} atlas texel')
    facial_binding = build_facial_binding(mesh, raw_descriptor.get('features', {}),
        [pixels.shape[1], pixels.shape[0]], pixels, raw_descriptor.get('gazeFeatures', []),
        front_source_index=view_report['frontSourceIndex'] if view_report else 0,
        front_faces=mesh.get('feature_front_faces') if frozen_model is not None else None)
    for key in ('featureUV', 'feature_front_faces'):
        mesh[key] = facial_binding[key]
    rig_descriptor = {**descriptor["rigDescriptor"],
                      **{key: raw_descriptor[key] for key in ("sewnOwnerPairs", "sewnTransitionRings", "ownerJointWeights", "ownerWeightProfiles", "ownerWeightBands", "bindingUnknownWeightContinuation", "bindingWeightRegions", "unknownWeightRegions") if key in raw_descriptor}}
    foot_bindings = raw_descriptor.get('footSkinBindings')
    if 'footSkinBindings' in raw_descriptor and not isinstance(foot_bindings, dict):
        raise ValueError('footSkinBindings requires a map of foot owners')
    if frozen_model is not None:
        saved_foot_bindings = frozen_header.get('footSkinBindings')
        if foot_bindings is not None and foot_bindings != saved_foot_bindings:
            raise ValueError('A changed footSkinBindings recipe requires rebuilding with --views')
        foot_bindings = saved_foot_bindings
        rig = {key: mesh[key] for key in ('joint_names', 'joint_parents', 'joint_rest', 'joint_offsets',
                                         'bone_lengths', 'skin_joints', 'skin_weights')}
        if saved_hair := frozen_header.get('hairBinding'):
            from .hair_binding import restore_source_rig
            rig = restore_source_rig(mesh, rig, saved_hair)
            if 'hairVolume' not in raw_descriptor:
                raw_descriptor.setdefault('hairStrands', saved_hair['registration'])
    elif view_report:
        binding_mesh = dict(mesh, positions=mesh['binding_positions'],
                            source_uv=mesh['binding_positions'][:, :2],
                            vertex_owners=mesh['binding_vertex_owners'], triangles=mesh['binding_triangles'])
        rig = build_rig(binding_mesh, rig_descriptor, projected_owners=source_owners if automatic_binding else None)
        if foot_bindings is not None:
            from .leg_binding import bind_foot_interiors
            rig = bind_foot_interiors(binding_mesh, rig, foot_bindings)
        for key in ('skin_joints', 'skin_weights'):
            rig[key] = rig[key][mesh['shared_grid_ids']]
    else:
        if foot_bindings is not None:
            raise ValueError('footSkinBindings requires a registered multiview mesh')
        rig = build_rig(mesh, rig_descriptor)
    surface_part_bindings = 'surfacePartBindings' in raw_descriptor
    if surface_part_bindings:
        if position_stream is not None:
            raise ValueError('surfacePartBindings requires rig motion, not a frozen world-position stream')
        rig = bind_surface_parts(mesh, rig, raw_descriptor['surfacePartBindings'])
    if surface_part_bindings or 'materialSkinSeams' in raw_descriptor:
        if position_stream is not None:
            raise ValueError('materialSkinSeams requires rig motion, not a frozen world-position stream')
        rig = reconcile_material_seams(mesh, rig, raw_descriptor.get('materialSkinSeams', []),
                                       same_owner=surface_part_bindings)
    stream = None
    action_stream = False
    if position_stream is not None:
        stream = load_position_stream(position_stream, vertex_count=len(mesh['positions']),
            joint_count=len(rig['joint_rest']), frozen_model_sha256=frozen_sha,
            allowed_action=is_motion_action)
        action_stream = stream['schema'] == ACTION_SCHEMA
        if raw_descriptor.get('motionOverrides') or raw_descriptor.get('rigMotionOverrides'):
            raise ValueError('World-position streams cannot use action motion overrides')
        if 'transitionGround' in raw_descriptor:
            raise ValueError('Transition ground requires rig-based motion')
        if 'transitionRecovery' in raw_descriptor:
            raise ValueError('Transition recovery requires rig-based motion')
    underpaint = raw_descriptor.get('frontUnderpaint')
    if underpaint is not None:
        url = underpaint.get('textureURL') if isinstance(underpaint, dict) else None
        if not isinstance(url, str) or not url or Path(url).is_absolute():
            raise ValueError('Underpaint needs an atlas path relative to the descriptor')
        underpaint_atlas = (Path(descriptor_path).resolve().parent / url).resolve(strict=True)
        with Image.open(underpaint_atlas) as overlay_image:
            if overlay_image.format != 'PNG' or overlay_image.mode != 'RGBA' or overlay_image.height % 2:
                raise ValueError('Underpaint needs an RGBA PNG with equal-height front and back halves')
            overlay_image.verify()
        layers = underpaint.get('layers')
        if not isinstance(layers, list) or not layers:
            raise ValueError('Underpaint needs at least one material layer')
        assigned_faces = set()
        for layer in layers:
            if (not isinstance(layer, dict) or not isinstance(layer.get('weight'), str) or not layer['weight']
                    or not isinstance(layer.get('actions'), list) or not layer['actions']
                    or not all(isinstance(action, str) and action for action in layer['actions'])
                    or not isinstance(layer.get('faces'), list) or not layer['faces']):
                raise ValueError('Underpaint layers need a weight channel, actions and registered faces')
            for row in layer['faces']:
                face = row.get('face') if isinstance(row, dict) else None
                if type(face) is not int or not 0 <= face < len(mesh['triangles']) or face in assigned_faces:
                    raise ValueError('Each underpainted triangle must exist and belong to just one layer')
                uv = np.asarray(row.get('uv'))
                if uv.shape != (3, 2) or uv.dtype.kind not in 'fiu' or not np.all((uv >= 0) & (uv <= 1)):
                    raise ValueError('Underpaint needs three finite normalized UV pairs per face')
                assigned_faces.add(face)
    directional_paint = raw_descriptor.get('directionalPaint')
    flow_material = None
    cutout_material = None
    if directional_paint is not None:
        if not isinstance(directional_paint, dict):
            raise ValueError('directionalPaint requires a registered atlas descriptor')
        texture_url = directional_paint.get('textureURL')
        if not isinstance(texture_url, str) or not texture_url or Path(texture_url).is_absolute():
            raise ValueError('Directional paint textureURL must be relative to the descriptor')
        atlas = (Path(descriptor_path).resolve().parent / texture_url).resolve(strict=True)
        tile_size = directional_paint.get('tileSize')
        columns = directional_paint.get('columns')
        sample_count = directional_paint.get('sampleCount')
        if (not isinstance(tile_size, list) or len(tile_size) != 2
                or any(type(n) is not int or n < 1 for n in tile_size)
                or type(sample_count) is not int or sample_count < 2
                or type(columns) is not int or not 1 <= columns <= sample_count):
            raise ValueError('Directional paint needs positive tile dimensions, columns and at least two samples')
        bounds = directional_paint.get('projectionBounds', raw_descriptor.get(
            'renderBounds', [0, 0, pixels.shape[1], pixels.shape[0]]))
        fade = directional_paint.get('frontFadeDegrees', [0, 20])
        if (not isinstance(bounds, list) or len(bounds) != 4
                or any(type(n) not in (float, int) or not math.isfinite(n) for n in bounds)
                or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]):
            raise ValueError('Directional paint projection bounds must have a positive area')
        if fade is not None and (not isinstance(fade, list) or len(fade) != 2
                or any(type(n) not in (float, int) or not math.isfinite(n) for n in fade)
                or not 0 <= fade[0] < fade[1] <= 180):
            raise ValueError('Directional paint front fade must be two increasing angles from 0 to 180 degrees')
        joints = list(rig['joint_names'])
        anchor = directional_paint.get('anchorJoint')
        excluded = directional_paint.get('excludeJoints', [])
        matte = directional_paint.get('matte', False)
        if anchor is not None and (not isinstance(anchor, str) or anchor not in joints):
            raise ValueError('Directional paint anchorJoint must name a model joint')
        if (not isinstance(excluded, list)
                or any(not isinstance(name, str) or name not in joints for name in excluded)
                or len(excluded) != len(set(excluded))):
            raise ValueError('Directional paint excludeJoints must contain distinct model joint names')
        if stream is not None and not stream.get('morphMode') and (anchor is not None or excluded):
            raise ValueError('Joint-bound directional paint requires a rig or world-stream joint matrices')
        if type(matte) is not bool:
            raise ValueError('Directional paint matte must be boolean')
        view_interpolation = directional_paint.get('interpolation', project.get('directionalViewInterpolation', 'linear'))
        if view_interpolation not in ('linear', 'bidirectional-flow'):
            raise ValueError('Directional paint interpolation must be linear or bidirectional-flow')
        correspondences = directional_paint.get('viewCorrespondences', [])
        if not isinstance(correspondences, list):
            raise ValueError('viewCorrespondences must list aligned regions between adjacent views')
        for entry in correspondences:
            if (not isinstance(entry, dict) or type(entry.get('fromSample')) is not int
                    or not 0 <= entry['fromSample'] < sample_count):
                raise ValueError('A view correspondence must start at a registered sample')
            for key, size in [('outerBox', 4), ('innerBox', 4), ('displacement', 2)]:
                values = entry.get(key)
                if (not isinstance(values, list) or len(values) != size
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                    raise ValueError(f'A view correspondence needs {size} finite tile coordinates in {key}')
            outer, inner = entry['outerBox'], entry['innerBox']
            if any(not 0 <= outer[i] < inner[i] < inner[i+2] < outer[i+2] <= tile_size[i] for i in range(2)):
                raise ValueError('The inner correspondence box must lie inside its feathered outer box and view tile')
        material_blend = directional_paint.get('viewMaterialBlend')
        if material_blend is not None:
            if not isinstance(material_blend, dict) or not matte:
                raise ValueError('Directional view material blend requires a matte and a descriptor')
            outer = material_blend.get('outerBox')
            inner = material_blend.get('innerBox')
            rows = material_blend.get('displacementRows')
            coverage = material_blend.get('coverageRange')
            feather = material_blend.get('phaseFeather')
            ranges = material_blend.get('keyRanges')
            samples = material_blend.get('samples')

            def finite_values(values, length):
                return (isinstance(values, list) and len(values) == length
                        and all(type(value) in (int, float) and math.isfinite(value) for value in values))

            if (not finite_values(outer, 4) or not finite_values(inner, 4)
                    or any(not 0 <= outer[i] < inner[i] < inner[i + 2] < outer[i + 2] <= tile_size[i]
                           for i in range(2))
                    or not finite_values(rows, 2) or not 0 <= rows[0] < rows[1] <= tile_size[1]
                    or not finite_values(coverage, 2) or not 0 <= coverage[0] < coverage[1] <= 1
                    or type(feather) not in (int, float) or not 0 < feather <= .5
                    or not isinstance(ranges, list) or len(ranges) != 5
                    or any(not finite_values(pair, 2) or not -1 <= pair[0] < pair[1] <= 1 for pair in ranges)):
                raise ValueError('Directional view material blend needs in-tile bounds and increasing blend ranges')
            if (not isinstance(samples, list) or not samples
                    or any(not isinstance(entry, dict)
                           or type(entry.get('fromSample')) is not int or not 0 <= entry['fromSample'] < sample_count
                           or type(entry.get('horizontalShift')) not in (int, float)
                           or not 0 < abs(entry['horizontalShift']) < tile_size[0] for entry in samples)
                    or len({entry['fromSample'] for entry in samples}) != len(samples)):
                raise ValueError('Directional view material blend requires distinct adjacent sample pairs and in-tile shifts')
        outside_matte = directional_paint.get('transparentOutside', False)
        if type(outside_matte) is not bool or (outside_matte and not matte):
            raise ValueError('transparentOutside requires a full-silhouette directional matte')
        angular_rows = (sample_count + columns - 1) // columns
        lid_band = directional_paint.get('eyelidBand')
        gaze_band = directional_paint.get('gazeBand')
        chart_height = tile_size[1]
        if 'eyelidBand' in directional_paint:
            if (not isinstance(lid_band, dict)
                    or any(type(lid_band.get(key)) is not int for key in ('top', 'height', 'steps'))
                    or lid_band['top'] < 0 or lid_band['height'] <= 0
                    or lid_band['top'] + lid_band['height'] > tile_size[1] or lid_band['steps'] < 1):
                raise ValueError('Directional eyelid band needs an in-tile top and height and positive closure steps')
            chart_height += lid_band['steps'] * lid_band['height']
        if 'gazeBand' in directional_paint:
            if (not isinstance(gaze_band, dict)
                    or any(type(gaze_band.get(key)) is not int for key in ('top', 'height'))
                    or gaze_band['top'] < 0 or gaze_band['height'] <= 0
                    or gaze_band['top'] + gaze_band['height'] > tile_size[1]):
                raise ValueError('Directional gaze band must fit within the angular tile')
            chart_height += 4 * gaze_band['height']
        raised_band = directional_paint.get('raisedArmBand')
        raised_source = None
        if 'raisedArmBand' in directional_paint:
            if (not isinstance(raised_band, dict)
                    or any(type(raised_band.get(key)) is not int for key in ('top', 'height'))
                    or raised_band['top'] < 0 or raised_band['height'] <= 0
                    or raised_band['top'] + raised_band['height'] > tile_size[1]):
                raise ValueError('Raised-arm paint band must fit within the angular tile')
            hands = raised_band.get('handJoints')
            torso = raised_band.get('torsoJoint')
            lift = raised_band.get('liftRange')
            if (not isinstance(hands, list) or len(hands) != 2
                    or any(name not in joints for name in hands) or torso not in joints
                    or len(set([*hands, torso])) != 3 or (stream is not None and not stream.get('morphMode'))):
                raise ValueError('Raised-arm paint requires a skinned torso and two distinct hand joints')
            if (not isinstance(lift, list) or len(lift) != 2
                    or any(type(n) not in (float, int) or not math.isfinite(n) for n in lift)
                    or not 0 <= lift[0] < lift[1]):
                raise ValueError('Raised-arm liftRange must contain two increasing model-space distances')
            hand_indices = sorted(map(joints.index, hands), key=lambda i: rig['joint_rest'][i, 0])
            raised_binding = dict(top=raised_band['top'], height=raised_band['height'], liftRange=lift,
                                  torsoJoint=joints.index(torso), handJoints=hand_indices)
            if 'textureURL' in raised_band:
                url = raised_band['textureURL']
                if not isinstance(url, str) or not url or Path(url).is_absolute():
                    raise ValueError('Raised-arm textureURL must be relative to the descriptor')
                raised_source = (Path(descriptor_path).resolve().parent / url).resolve(strict=True)
            else:
                chart_height += raised_band['height']
        depth_bands = directional_paint.get('surfaceDepthBands', [])
        if not isinstance(depth_bands, list):
            raise ValueError('surfaceDepthBands must be a list of projected material regions')
        cutouts = directional_paint.get('surfaceCutouts', [])
        if not isinstance(cutouts, list):
            raise ValueError('surfaceCutouts must list projected cutout bands')
        cutout_mask = directional_paint.get('cutoutMask')
        excluded_owners = directional_paint.get('excludeOwners', [])
        available_owners = set(mesh['face_owners']) if depth_bands or cutouts or excluded_owners or cutout_mask is not None else set()
        if (not isinstance(excluded_owners, list)
                or any(type(owner) is not int or owner not in available_owners for owner in excluded_owners)):
            raise ValueError('Directional paint excludeOwners must name owners in the mesh')
        if cutout_mask is not None:
            if not isinstance(cutout_mask, dict) or not matte:
                raise ValueError('A directional cutout mask requires a registered silhouette matte')
            url = cutout_mask.get('textureURL')
            owners = cutout_mask.get('owners')
            top, height = cutout_mask.get('top'), cutout_mask.get('height')
            threshold = cutout_mask.get('threshold', 0.5)
            if (not isinstance(url, str) or not url or Path(url).is_absolute()
                    or not isinstance(owners, list) or not owners
                    or any(type(owner) is not int or owner not in available_owners for owner in owners)
                    or type(top) is not int or type(height) is not int or not 0 <= top < top + height <= tile_size[1]
                    or type(threshold) not in (int, float) or not 0 < threshold < 1):
                raise ValueError('A cutout mask needs a relative PNG, mesh owners, a tile band and a threshold in (0, 1)')
            cutout_source = (Path(descriptor_path).resolve().parent / url).resolve(strict=True)
            overlay = cutout_mask.get('overlay')
            if overlay is not None:
                if (not isinstance(overlay, dict) or not isinstance(overlay.get('owners'), list) or not overlay['owners']
                        or any(type(n) is not int or n not in available_owners for n in overlay['owners'])):
                    raise ValueError('A cutout overlay needs its receiving mesh owners')
                _validate_view_visibility(overlay.get('visibility'))
            with Image.open(cutout_source) as mask_image:
                mask_mode = mask_image.mode
                if (mask_image.format != 'PNG' or mask_mode not in (('RGB', 'RGBA') if overlay else ('L',))
                        or mask_image.size != (columns * tile_size[0], angular_rows * height)):
                    raise ValueError('Cutout PNG dimensions or channels do not match the angular grid and overlay')
                mask_image.verify()
            if mask_mode == 'RGBA':
                with Image.open(cutout_source) as mask_image:
                    if mask_image.getchannel('A').getextrema() != (255, 255):
                        raise ValueError('An RGBA cutout overlay must have a fully opaque alpha channel')
            cutout_material = dict(textureURL='textures/directional-cutout.png', owners=owners,
                                   top=top, height=height, threshold=threshold)
            if overlay:
                cutout_material['overlay'] = dict(owners=overlay['owners'], visibility=overlay['visibility'])
        for band in cutouts:
            if (not matte or not isinstance(band, dict)
                    or not isinstance(band.get('owners'), list) or not band['owners']
                    or any(type(owner) is not int or owner not in available_owners for owner in band['owners'])
                    or band.get('facing') not in ('front', 'back', 'both')
                    or any(type(band.get(key)) is not int for key in ('top', 'height'))
                    or not 0 <= band['top'] < band['top'] + band['height'] <= tile_size[1]):
                raise ValueError('A surface cutout requires mesh owners, facing, an in-tile row range and a matte')
        for band in depth_bands:
            if (not isinstance(band, dict) or not isinstance(band.get('owners'), list) or not band['owners']
                    or any(type(owner) is not int or owner < 0 or owner not in available_owners for owner in band['owners'])
                    or any(type(band.get(key)) is not int for key in ('top', 'height'))
                    or not 0 <= band['top'] < band['top'] + band['height'] <= tile_size[1]
                    or type(band.get('bottomFeatherRows', 0)) is not int
                    or not 0 <= band.get('bottomFeatherRows', 0) <= band['height']
                    or type(band.get('tolerance')) not in (int, float) or not math.isfinite(band['tolerance'])
                    or band['tolerance'] <= 0 or not matte):
                raise ValueError('Each depth band requires material owners, an in-tile row range, a positive depth tolerance and a matte')
        frozen_height = chart_height + sum(band['height'] for band in depth_bands)
        with Image.open(atlas) as paint_image:
            if (paint_image.format != 'PNG' or paint_image.mode != 'RGBA'
                    or paint_image.width != tile_size[0] * columns
                    or paint_image.height not in (chart_height * angular_rows, frozen_height * angular_rows)):
                raise ValueError('Directional paint must be an RGBA PNG matching the declared tile grid')
            paint_image.verify()
        directional_paint = dict(textureURL='textures/directional-paint.png', tileSize=tile_size,
                                 columns=columns, sampleCount=sample_count, projectionBounds=bounds,
                                 frontFadeDegrees=fade, anchorJoint=None if anchor is None else joints.index(anchor),
                                 excludedJoints=[joints.index(name) for name in excluded], matte=matte)
        if correspondences:
            directional_paint['viewCorrespondences'] = correspondences
        if material_blend is not None:
            directional_paint['viewMaterialBlend'] = material_blend
        if cutouts:
            directional_paint['surfaceCutouts'] = cutouts
        if excluded_owners:
            directional_paint['excludeOwners'] = excluded_owners
        if lid_band is not None:
            directional_paint['eyelidBand'] = {key: lid_band[key] for key in ('top', 'height', 'steps')}
        if outside_matte:
            directional_paint['transparentOutside'] = True
        if gaze_band is not None:
            directional_paint['gazeBand'] = {key: gaze_band[key] for key in ('top', 'height')}
        if raised_band is not None:
            directional_paint['raisedArmBand'] = raised_binding
    revision = f'r{project["revision"]}-{uuid.uuid4().hex[:10]}'
    build_path = root / "builds" / revision
    hair_rig, hair_tracks = rig, ()
    hair_metadata, hair_arrays = {}, {}
    hair_sources = set()
    hair_recipe, hair_dependencies, hair_report = None, {}, None
    hair_registration = raw_descriptor.get('hairStrands')
    if 'hairVolume' in raw_descriptor and 'hairStrands' in raw_descriptor:
        raise ValueError('Choose an automatic hair volume recipe or explicit hairStrands')
    fill = raw_descriptor.get('frontBackgroundFill', {}).get('faces')
    if 'hairVolume' in raw_descriptor:
        if stream is not None:
            raise ValueError('Hair volumes require a rig-clock build')
        from .hair_layer_sources import load_hair_volumes
        hair_registration, hair_recipe, hair_dependencies, hair_report = load_hair_volumes(
            root, project, source, descriptor_path, raw_descriptor['hairVolume'], mesh, rig,
            view_report=view_report, front_only_from=raw_descriptor.get('frontOnlyFacesFrom'),
            protected_faces=range(*fill) if fill else ())
    elif view_report is not None and stream is None and hair_registration is None:
        from .hair_view_discovery import discover_hair_volumes
        hair_registration, hair_recipe, hair_dependencies, hair_report = discover_hair_volumes(
            root, project, source, view_specification, raw_descriptor['parts'], mesh, rig, view_report,
            front_only_from=raw_descriptor.get('frontOnlyFacesFrom'),
            protected_faces=range(*fill) if fill else ())
    if hair_recipe is not None:
        hair_sources = {view['referenceId'] for strand in hair_recipe['strands'] for view in strand['views']}
    if hair_registration is not None:
        if stream is not None:
            raise ValueError('Hair strands require a rig-clock build')
        from .hair_binding import freeze_source_rig, prepare_hair_strands
        hair_rig, hair_tracks = prepare_hair_strands(mesh, rig, hair_registration,
            front_only_from=raw_descriptor.get('frontOnlyFacesFrom'),
            protected_faces=range(*fill) if fill else ())
        hair_metadata['hairBinding'], hair_arrays = freeze_source_rig(rig, hair_rig, hair_registration)
    with _stage_build(root, revision, project) as (target, evidence):
        header = save_npz(target / "models" / (outfit_id + ".npz"), {**mesh, **hair_rig, **hair_arrays},
                          metadata=dict(geometryKind=frozen_header['geometryKind'] if frozen_header else view_report['geometryKind'] if view_report else "owner-split-compact-front", geometryInterpolationApproximate=True,
                                        sourceSha256=source["sha256"], sourceReference=image_id, outfitId=outfit_id,
                                        hiddenGeometry="unknown-unsupplied", completeModelPassed=False,
                                        **hair_metadata,
                                        **({'footSkinBindings': foot_bindings} if foot_bindings else {}),
                                        **({'registeredSurfaceAlpha': alpha_registration} if alpha_registration else {})))
        texture = target / "textures" / "source.png"
        texture.parent.mkdir()
        Image.fromarray(paint).save(texture)
        material_evidence_refs = {}
        for side, evidence_map in (('front', paint_evidence), ('back', reverse_evidence)):
            if evidence_map is not None:
                evidence_path = texture.with_name(f'material-evidence-{side}.png')
                Image.fromarray(evidence_map).save(native(evidence_path))
                material_evidence_refs[side] = dict(textureURL=evidence_path.relative_to(target).as_posix(),
                                                    textureSha256=sha256(evidence_path))
        if reverse_paint is not None:
            reverse_texture = texture.with_name('reverse.png')
            Image.fromarray(reverse_paint).save(native(reverse_texture))
        fallback_texture = texture
        if 'material_atlas' in mesh:
            fallback_texture = texture.with_name("front.png")
            Image.fromarray(pixels).save(fallback_texture)
        if frozen_model is not None:
            write_json(target / 'canonical-model-reuse.json', dict(inputSha256=frozen_sha,
                       inputFingerprint=frozen_header['fingerprint'], geometryRebuilt=False,
                       skinWeightsRebuilt=surface_part_bindings, sourceSha256=source['sha256']))
        material_sources = []
        for name, material in facial_binding.get('expressionMaterials', {}).items():
            if 'textureURL' not in material:
                continue
            original = raw_descriptor['features']['materials'][name]['textureURL']
            material_path = (Path(descriptor_path).resolve().parent / original).resolve(strict=True)
            if material.get('renderMode') == 'painted-closure-v1':
                with Image.open(material_path) as strip:
                    rows, remainder = divmod(strip.height, material['samples'])
                    if strip.format != 'PNG' or strip.mode != 'RGBA' or not rows or remainder:
                        raise ValueError('Painted eyelid texture must be an RGBA PNG with equal-height samples')
                    if strip.crop((0, 0, strip.width, rows)).getchannel('A').getbbox() is not None:
                        raise ValueError('The first painted eyelid sample must be transparent')
            destination = target / 'textures' / ('face-'+name+material_path.suffix)
            shutil.copyfile(material_path, destination)
            material['textureURL'] = destination.relative_to(target).as_posix()
            raw_descriptor['features']['materials'][name]['textureURL'] = '../'+material['textureURL']
            material_sources.append(dict(channel=name, sha256=sha256(destination),
                                         sourceKind=material.get('sourceKind'), path=material['textureURL']))
        if material_sources:
            write_json(target / 'expression-materials-report.json', dict(sources=material_sources,
                       sourceFaceReplaced=False, facialVisualPassed=False))
        if underpaint is not None:
            underpaint_url = 'textures/front-underpaint.png'
            copyfile(underpaint_atlas, target / underpaint_url)
            raw_descriptor['frontUnderpaint']['textureURL'] = '../' + underpaint_url
        if directional_paint is not None:
            destination = target / directional_paint['textureURL']
            stabilization = raw_descriptor['directionalPaint'].pop('stabilization', None)
            hidden_eyes = raw_descriptor['directionalPaint'].pop('hiddenEyeSamples', None)
            patches = raw_descriptor['directionalPaint'].pop('reviewedPatches', None)
            if stabilization is None and hidden_eyes is None and patches is None and raised_source is None and not depth_bands:
                copyfile(atlas, destination)
            else:
                with Image.open(atlas) as paint_image:
                    angular_pixels = np.array(paint_image.crop((0, 0, paint_image.width, chart_height * angular_rows)))
                if stabilization is not None:
                    if not isinstance(stabilization, dict) or not isinstance(stabilization.get('sourceSamples'), list):
                        raise ValueError('Directional paint stabilization needs a list of authored sourceSamples')
                    mask_url = stabilization.get('editableMaskURL')
                    coverage = None
                    if mask_url is not None:
                        if not isinstance(mask_url, str) or not mask_url or Path(mask_url).is_absolute():
                            raise ValueError('Directional paint editableMaskURL must be descriptor-relative')
                        with Image.open(Path(descriptor_path).parent / mask_url) as mask:
                            if mask.mode != 'L':
                                raise ValueError('Directional paint editable mask must be 8-bit grayscale')
                            coverage = np.asarray(mask, dtype=np.float32) / 255
                    angular_pixels = stabilize_directional_paint(angular_pixels, tile_size, columns,
                                                                 sample_count, stabilization['sourceSamples'],
                                                                 editable_coverage=coverage)
                if hidden_eyes is not None:
                    copy_hidden_eye_paint(angular_pixels, directional_paint, hidden_eyes)
                if patches is not None:
                    ownership = apply_directional_patches(angular_pixels, patches, Path(descriptor_path).parent,
                        rest_registration=(mesh, pixels.shape[1], directional_paint))
                    if ownership:
                        write_json(target / 'directional-ownership-report.json', dict(patches=ownership))
                if raised_source is not None:
                    with Image.open(raised_source) as alternate:
                        width = tile_size[0] * columns
                        if (alternate.format != 'PNG' or alternate.mode != 'RGBA' or alternate.width != width
                                or alternate.height not in (angular_rows * tile_size[1], angular_rows * chart_height)):
                            raise ValueError('Raised-arm paint needs an RGBA atlas with matching neutral tiles')
                        strips = []
                        for row in range(angular_rows):
                            top = row * tile_size[1] + raised_band['top']
                            strips.append(np.asarray(alternate.crop((0, top, width, top + raised_band['height']))))
                    angular_pixels = np.concatenate([angular_pixels, *strips])
                    del raised_band['textureURL']
                if depth_bands:
                    depths, radius = bake_surface_depth(mesh, pixels.shape[1], directional_paint, depth_bands)
                    directional_paint.update(surfaceDepthBands=depth_bands, surfaceDepthRadius=radius)
                    angular_pixels = np.concatenate([angular_pixels, *depths])
                Image.fromarray(angular_pixels).save(native(destination), compress_level=3)
            directional_paint['textureSha256'] = sha256(destination)
            if directional_paint['matte'] and alpha_registration:
                directional_paint['registeredSurfaceAlpha'] = True
            if view_interpolation == 'bidirectional-flow':
                from .view_flow import bake_view_flow
                with Image.open(native(destination)) as paint_image:
                    base_tiles = np.asarray(paint_image.crop((0, 0, paint_image.width, angular_rows * tile_size[1])))
                flow_url = 'textures/directional-flow.png'
                flow_path = target / flow_url
                Image.fromarray(bake_view_flow(base_tiles, tile_size, columns, sample_count)).save(native(flow_path))
                flow_material = dict(textureURL=flow_url, textureSha256=sha256(flow_path))
            if cutout_material is not None:
                cutout_path = target / cutout_material['textureURL']
                shutil.copyfile(cutout_source, cutout_path)
                cutout_material['textureSha256'] = sha256(cutout_path)
                cutout_mask['textureURL'] = '../' + cutout_material['textureURL']
            raw_descriptor['directionalPaint']['textureURL'] = '../' + directional_paint['textureURL']
            raw_descriptor['directionalPaint']['interpolation'] = view_interpolation
        if view_report:
            specification = resolve(view_specification, strict=True)
            frozen_views = json.loads(read_text(specification))
            spec_root = specification.parent
            view_recipe = target / 'recipe' / 'views'
            makedirs(view_recipe, exist_ok=True)
            for view in [*frozen_views['views'], *frozen_views.get('materialViews', []), *frozen_views.get('backMaterials', [])]:
                reference_id = view['referenceId']
                source_view = next(item for item in project['references'] if item['id'] == reference_id)
                source_target = view_recipe / (reference_id+'-source.png')
                owner_target = view_recipe / (reference_id+'-owners.npy')
                source_path = spec_root / view['sourcePath'] if view.get('sourcePath') else root / source_view['path']
                copyfile(source_path, source_target)
                copyfile(spec_root / view['ownersPath'], owner_target)
                if 'silhouetteTolerancePath' in view:
                    tolerance_target = view_recipe / (reference_id+'-silhouette-tolerance.png')
                    copyfile(spec_root / view['silhouetteTolerancePath'], tolerance_target)
                    view['silhouetteTolerancePath'] = 'views/'+tolerance_target.name
                view.update(sourcePath='views/'+source_target.name, ownersPath='views/'+owner_target.name)
            for material in frozen_views.get('backMaterials', []):
                if layer := material.get('targetFrontLayer'):
                    layer_target = view_recipe / (layer['maskSha256'] + '-front-layer.npy')
                    copyfile(spec_root / layer['maskPath'], layer_target)
                    if sha256(layer_target) != layer['maskSha256']:
                        raise ValueError('Back material targetFrontLayer mask changed while freezing')
                    layer['maskPath'] = 'views/' + layer_target.name
            write_json(target / "recipe" / "views.json", frozen_views)
            write_json(target / "multiview-report.json", view_report)
        bindings = raw_descriptor.get("channelBindings", {})
        library = dict(actions={}) if stream is not None else default_action_tracks()
        motions, unbound = {}, set()
        unbound_by_action = {}
        support_legs = raw_descriptor.get("supportLegs")
        support_failures = []
        for action_id, action in library["actions"].items():
            frames = []
            action_unbound = set()
            for frame in action["frames"]:
                bound = bind_rig_sample(rig, frame, bindings, image_height=pixels.shape[0])
                action_unbound.update(bound["unboundChannels"])
                support_evidence = None
                if support_legs:
                    root_index = list(rig["joint_parents"]).index(-1)
                    root_translation = np.asarray(bound["jointPositions"])[root_index] - rig["joint_rest"][root_index]
                    supported = solve_support(rig, bound["localRotations"], root_translation,
                                              bound["supportRequests"], support_legs)
                    bound.update(jointPositions=supported["joint_positions"],
                                 jointRotations=supported["joint_rotations"],
                                 localRotations=supported["local_rotations"].tolist())
                    support_evidence = supported["evidence"]
                    if not support_evidence["supportAnchorsPassed"]:
                        support_failures.append(dict(action=action_id, timeMs=frame["actionElapsedMs"],
                                                     evidence=support_evidence))
                matrices = np.broadcast_to(np.eye(4), (len(rig["joint_names"]), 4, 4)).copy()
                matrices[:, :3, :3] = bound["jointRotations"]
                matrices[:, :3, 3] = bound["jointPositions"]
                frames.append(dict(timeMs=frame["actionElapsedMs"], clockMs=frame["clockMs"],
                                   jointMatrices=matrices.transpose(0, 2, 1).reshape(-1, 16).tolist(),
                                   localRotations=bound["localRotations"],
                                   support=bound["supportRequests"], supportEvidence=support_evidence,
                                   bodySupportRequests=bound.get("bodySupportRequests", []),
                                   expression=frame["expression"]))
            motions[action_id] = dict(durationMs=action["durationMs"], loop=action["loop"], frames=frames)
            unbound_by_action[action_id] = action_unbound
        override_report = None
        if motion_overrides := raw_descriptor.get('motionOverrides'):
            override_report = compile_project_motion_overrides(root, project, motion_overrides, rig,
                character_id=source['characterId'], outfit_id=outfit_id, allowed_action_ids=is_motion_action,
                model={**mesh, **rig}, descriptor=raw_descriptor)
            motions.update(override_report['actions'])
            joint_maps = {row['actionId']: row['jointMap'] for row in motion_overrides}
            for report in override_report['motionOverrideReport']:
                action_id = report['actionId']
                unbound_by_action[action_id] = set()
                report['unskinnedObservedMotionJoints'] = unskinned_observed_motion_joints(
                    motions[action_id], rig, joint_maps[action_id], mesh['triangles'])
            write_json(target / 'motion-reference-report.json', {key:value for key,value in override_report.items() if key != 'actions'})
            for item in override_report['observationSources']:
                record = next(record for record in project['references'] if record['id'] == item['id'])
                destination = target / 'recipe' / 'motion-references' / (record['id']+'.json')
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / record['path'], destination)
        rig_override_report = None
        if raw_descriptor.get('rigMotionOverrides'):
            rig_override_report = compile_project_rig_motion_overrides(root, project, raw_descriptor['rigMotionOverrides'], rig,
                character_id=source['characterId'], outfit_id=outfit_id, allowed_action_ids=is_motion_action)
            if override_report and set(override_report['actions']) & set(rig_override_report['actions']):
                raise ValueError('An action cannot have both observed-2D and numeric-3D overrides')
            motions.update(rig_override_report['actions'])
            for action_id in rig_override_report['actions']:
                unbound_by_action[action_id] = set()
            write_json(target / 'rig-motion-reference-report.json', {key:value for key,value in rig_override_report.items() if key != 'actions'})
            for item in rig_override_report['motionSources']:
                destination = target / 'recipe' / 'motion-references' / (item['id']+'.json')
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / item['path'], destination)
        for key in ('motionOverrides', 'rigMotionOverrides'):
            for request in raw_descriptor.get(key) or ():
                action = request['actionId']
                if action != 'idle' and not action.startswith('interaction.drag.'):
                    motions[action]['playback'] = 'on-demand'
                if 'label' in request:
                    label = request['label']
                    if not isinstance(label, str) or not label.strip():
                        raise ValueError('Motion label must be nonempty text: '+request['actionId'])
                    motions[action]['label'] = label.strip()
        if action_stream:
            motions = {action_id:dict(durationMs=clip['durationMs'], loop=clip['loop'], frames=[])
                       for action_id,clip in stream['actions'].items()}
        unbound = set().union(*unbound_by_action.values())
        if stream is None:
            motion_library = dict(defaultAction="idle", actions=motions, fullActionPassed=False,
                                  unboundChannels=sorted(unbound))
            if 'transitionGround' in raw_descriptor:
                motion_library['transitionGround'] = raw_descriptor['transitionGround']
            if 'transitionRecovery' in raw_descriptor:
                _validate_transition_recovery(raw_descriptor['transitionRecovery'], motions)
                motion_library['transitionRecovery'] = raw_descriptor['transitionRecovery']
            if hair_tracks:
                from .hair_binding import bake_hair_actions
                residuals = bake_hair_actions(motions, hair_tracks)
                write_json(evidence / 'hair-contact-residuals.json', residuals, compact=True)
            write_json(target / "motions.json", motion_library, compact=True)
        rig = hair_rig
        rest_matrices = np.broadcast_to(np.eye(4), (len(rig["joint_names"]), 4, 4)).copy()
        rest_matrices[:, :3, 3] = rig["joint_rest"]
        scene = {key: mesh[key].tolist() for key in ("positions", "triangles", "uv", "known_faces", "vertex_owners", "face_owners", "semantic_known_faces")}
        if elevation_chart is not None:
            valid = np.flatnonzero(elevation_chart[:, 0] >= 0)
            scene['canonicalElevationPaint'] = dict(vertices=valid.tolist(), charts=elevation_chart[valid].tolist())
        if underpaint is not None:
            if any(action not in motions for layer in layers for action in layer['actions']):
                raise ValueError('Underpaint layer references an unavailable action')
            scene['frontUnderpaint'] = dict(textureURL=underpaint_url, layers=layers)
        primary_face_count = len(mesh['triangles'])
        if 'inferredCoverageFaces' in raw_descriptor:
            coverage = raw_descriptor['inferredCoverageFaces']
            if stream is not None or not (directional_paint and directional_paint['matte']):
                raise ValueError('Inferred coverage requires a skinned model and directional matte')
            region = coverage.get('range') if isinstance(coverage, dict) else None
            angles = coverage.get('fadeDegrees') if isinstance(coverage, dict) else None
            if (not frozen_sha or not isinstance(region, list) or len(region) != 2
                    or any(type(i) is not int for i in region)
                    or not 0 < region[0] < region[1] == primary_face_count):
                raise ValueError('Inferred coverage must be a nonempty trailing face range on a frozen model')
            if (not isinstance(angles, list) or len(angles) != 2
                    or any(type(i) not in (int, float) for i in angles)
                    or not 0 <= angles[0] < angles[1] <= 180):
                raise ValueError('Inferred coverage fade requires increasing angles between 0 and 180 degrees')
            primary_face_count = region[0]
            scene['inferredCoverageFaces'] = dict(range=region, fadeDegrees=angles)
            if 'liningRange' in coverage:
                lining = coverage['liningRange']
                if (not isinstance(lining, list) or len(lining) != 2 or any(type(i) is not int for i in lining)
                        or not region[0] <= lining[0] < lining[1] == region[1]):
                    raise ValueError('liningRange must be a nonempty trailing part of the inferred coverage')
                scene['inferredCoverageFaces']['liningRange'] = lining
            if 'compositeBehind' in coverage:
                if type(coverage['compositeBehind']) is not bool:
                    raise ValueError('compositeBehind must be boolean')
                scene['inferredCoverageFaces']['compositeBehind'] = coverage['compositeBehind']
            if 'viewLining' in coverage:
                layer = coverage['viewLining']
                if (not isinstance(layer, dict) or 'liningRange' not in coverage or not coverage.get('compositeBehind')
                        or type(layer.get('firstFace')) is not int
                        or not coverage['liningRange'][0] <= layer['firstFace'] < region[1]):
                    raise ValueError('A view lining must start inside the composited lining range')
                samples = layer.get('visibility')
                _validate_view_visibility(samples)
                scene['inferredCoverageFaces']['viewLining'] = dict(firstFace=layer['firstFace'], visibility=samples)
            reveal = coverage.get('revealUnderRaisedArm', False)
            if type(reveal) is not bool or (reveal and 'raisedArmBand' not in directional_paint):
                raise ValueError('Raised-arm surface coverage needs a directional raisedArmBand binding')
            if reveal:
                scene['inferredCoverageFaces']['revealUnderRaisedArm'] = True
        if 'frontActionHiddenFaces' in raw_descriptor:
            hidden = raw_descriptor['frontActionHiddenFaces']
            if not isinstance(hidden, dict):
                raise ValueError('Front-view exclusions must map action IDs to face indices')
            for action_id, faces in hidden.items():
                if (action_id not in motions or not isinstance(faces, list)
                        or any(type(i) is not int or not 0 <= i < primary_face_count for i in faces)
                        or len(set(faces)) != len(faces)):
                    raise ValueError('Front-view exclusions require a compiled action and unique valid face indices')
            scene['frontActionHiddenFaces'] = hidden
        if 'frontOnlyFacesFrom' in raw_descriptor:
            first = raw_descriptor['frontOnlyFacesFrom']
            if type(first) is not int or not 0 <= first < primary_face_count:
                raise ValueError('frontOnlyFacesFrom must index the first front-only face in the final mesh')
            scene['frontOnlyFacesFrom'] = first
        arm_completions = raw_descriptor.get('frontContactArmCompletions')
        if arm_completions is not None and ('frontContactUpperArmFaces' not in raw_descriptor
                or not isinstance(arm_completions, dict) or set(arm_completions) != {'left', 'right'}):
            raise ValueError('Supplemental sleeve surfaces need registered upper arms and a face range on each side')
        if 'frontContactArmCompletionActions' in raw_descriptor:
            actions = raw_descriptor['frontContactArmCompletionActions']
            if (arm_completions is None or not isinstance(actions, list)
                    or any(not isinstance(action, str) or action not in motions for action in actions)):
                raise ValueError('Continuous sleeve surfaces require registered face ranges and compiled actions')
            scene['frontContactArmCompletionActions'] = actions
        if 'frontSleeveSkinRings' in raw_descriptor:
            binding = raw_descriptor['frontSleeveSkinRings']
            if (not frozen_sha or stream is not None or not isinstance(binding, dict)
                    or not isinstance(binding.get('actionIds'), list) or not binding['actionIds']
                    or any(not isinstance(action, str) or action not in motions for action in binding['actionIds'])
                    or not isinstance(binding.get('rings'), list) or not binding['rings']):
                raise ValueError('Sleeve rings need a frozen skinned model, compiled actions and vertex rings')
            occupied = set()
            for ring in binding['rings']:
                start, count = ring['firstVertex'], ring['vertexCount']
                if (type(start) is not int or type(count) is not int or count < 3
                        or not 0 <= start <= len(mesh['positions']) - count):
                    raise ValueError('Sleeve ring vertex range is outside the frozen mesh')
                vertices = range(start, start + count)
                if not occupied.isdisjoint(vertices):
                    raise ValueError('Sleeve ring vertex ranges overlap')
                occupied.update(vertices)
                front = np.asarray(ring['front'], dtype=float)
                center = np.asarray(ring['center'], dtype=float)
                if (front.shape != (3,) or not np.isclose(front @ front, 1., atol=1e-5)
                        or center.shape != (3,) or not np.isfinite(center).all()
                        or not math.isfinite(ring['frontOffset'])):
                    raise ValueError('Sleeve rings need a finite center, offset and unit rest normal')
                ids = rig['skin_joints'][vertices]
                weights = rig['skin_weights'][vertices]
                if not (np.all(ids == ids[0]) and np.allclose(weights, weights[0], rtol=0, atol=1e-7)):
                    raise ValueError('Vertices of a sleeve ring must share their center skin binding')
                chain = ring['joints']
                if (not isinstance(chain, list) or len(chain) != 4
                        or any(type(j) is not int or not 0 <= j < len(rig['joint_rest']) for j in chain)
                        or any(rig['joint_parents'][b] != a for a, b in zip(chain, chain[1:]))
                        or any(np.linalg.norm(rig['joint_offsets'][j]) < 1e-7 for j in chain[2:])
                        or any(j not in chain for j, w in zip(ids[0], weights[0]) if w > 0)):
                    raise ValueError('Sleeve rings need the bound clavicle, shoulder, elbow and wrist chain')
            scene['frontSleeveSkinRings'] = binding
        contact_layer = freeze_contact_layer(raw_descriptor, descriptor_path, owner_mask_path,
                                             source, pixels, source_owners, target)
        if 'frontContactFaces' in raw_descriptor:
            ranges=raw_descriptor['frontContactFaces']
            cursor=0
            for name in ('base','originalLeft','originalRight','underlay','replacementLeft','replacementRight'):
                pair=ranges[name]
                if (not isinstance(pair,list) or len(pair)!=2 or any(type(i) is not int for i in pair)
                        or pair[0]!=cursor or pair[1]<cursor):
                    raise ValueError('Front hand material ranges must be contiguous face intervals')
                cursor=pair[1]
            if arm_completions is not None:
                for side in ('left', 'right'):
                    pair = arm_completions[side]
                    if (not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int for i in pair)
                            or pair[0] != cursor or pair[1] < cursor):
                        raise ValueError('Supplemental sleeve ranges must follow the replacement hands in mesh order')
                    cursor = pair[1]
                scene['frontContactArmCompletions'] = arm_completions
            if ranges['underlay'][0]!=scene.get('frontOnlyFacesFrom') or cursor!=primary_face_count:
                raise ValueError('Hand materials must partition the registered mesh and its front-only layer')
            scene['frontContactFaces']=ranges
            if contact_layer is not None:
                occluders = contact_depth_faces(mesh, raw_descriptor['parts'], source_owners, pixels,
                                                ranges['base'], layers=contact_layer)
                if occluders:
                    scene['frontContactDepthFaces'] = occluders
        if 'obliqueContactActions' in raw_descriptor:
            actions = raw_descriptor['obliqueContactActions']
            contact = scene.get('frontContactFaces')
            if (not frozen_sha or contact is None or not isinstance(actions, list) or not actions
                    or any(not isinstance(action, str) or action not in motions for action in actions)
                    or len(set(actions)) != len(actions)):
                raise ValueError('Oblique contact needs frozen hand geometry and unique compiled action IDs')
            painted = [contact['replacementLeft'], contact['replacementRight']]
            if arm_completions is not None:
                painted.extend(arm_completions.values())
            for first, stop in painted:
                if (first >= stop or not np.all(mesh['known_faces'][first:stop])
                        or (back_fields and not np.all(back_known[first:stop]))):
                    raise ValueError('Oblique sleeves and palms need complete bound material')
            scene['obliqueContactActions'] = actions
        if 'frontBackgroundFill' in raw_descriptor:
            fill = raw_descriptor['frontBackgroundFill']
            underlay_range = scene.get('frontContactFaces', {}).get('underlay')
            faces = fill.get('faces') if isinstance(fill, dict) else None
            if (not frozen_sha or underlay_range is None or not isinstance(faces, list) or len(faces) != 2
                    or any(type(i) is not int for i in faces)
                    or not underlay_range[0] <= faces[0] < faces[1] == underlay_range[1]
                    or not isinstance(fill.get('actionId'), str) or fill['actionId'] not in motions):
                raise ValueError('Front background fill needs a frozen underlay suffix and a compiled action')
            scene['frontBackgroundFill'] = {'actionId': fill['actionId'], 'faces': faces}
        if 'frontContactPalmFrom' in raw_descriptor:
            starts = raw_descriptor['frontContactPalmFrom']
            if 'frontContactFaces' not in scene or set(starts) != {'left', 'right'}:
                raise ValueError('Palm boundaries require registered replacement ranges for both hands')
            for side, start in starts.items():
                first, last = scene['frontContactFaces']['replacement'+side.capitalize()]
                if type(start) is not int or not first <= start <= last:
                    raise ValueError('Palm boundary is outside its replacement range: '+side)
            scene['frontContactPalmFrom'] = starts
        if 'frontContactPalmMaterials' in raw_descriptor:
            materials = raw_descriptor['frontContactPalmMaterials']
            if ('frontContactPalmFrom' not in scene or not isinstance(materials, dict)
                    or not materials or set(materials) - {'left', 'right'}):
                raise ValueError('Alternate palm paint needs registered palm ranges and named sides')
            atlas_size = np.array(mesh['material_atlas'].shape[1::-1])
            for side, material in materials.items():
                if not isinstance(material, dict):
                    raise ValueError('Palm material must provide an expression, actions and atlas offset')
                offset = material.get('texelOffset')
                actions = material.get('actions')
                if (not isinstance(material.get('weight'), str) or not material['weight']
                        or not isinstance(actions, list) or not actions
                        or any(not isinstance(action, str) or action not in motions for action in actions)
                        or not isinstance(offset, list) or len(offset) != 2
                        or any(type(n) is not int for n in offset)):
                    raise ValueError('Palm material requires an expression, compiled actions and integer atlas offset')
                start = scene['frontContactPalmFrom'][side]
                end = scene['frontContactFaces']['replacement' + side.title()][1]
                palm_uv = mesh['uv'][mesh['triangles'][start:end]]
                samples = [palm_uv]
                if back_fields:
                    samples.append(back_uv[start:end])
                for uv in samples:
                    shifted = uv * atlas_size + offset
                    if shifted.size == 0 or np.any(shifted < 0.5) or np.any(shifted > atlas_size - 0.5):
                        raise ValueError('Alternate palm tile must cover the registered UVs within the atlas')
            scene['frontContactPalmMaterials'] = materials
        if 'frontContactUpperArmFaces' in raw_descriptor:
            arms = raw_descriptor['frontContactUpperArmFaces']
            if 'frontContactFaces' not in scene or type(arms.get('faceOwner')) is not int or arms['faceOwner'] <= 0:
                raise ValueError('An upper-arm layer needs a registered face owner and hand ranges')
            left, right = arms['left'], arms['right']
            if (any(not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int for i in pair)
                    for pair in (left, right)) or not 0 <= left[0] <= left[1] == right[0] <= right[1]
                    or right[1] != scene['frontContactFaces']['base'][1]
                    or not np.any(mesh['vertex_owners'] == arms['faceOwner'])):
                raise ValueError('Upper arms must end the base face range and name an existing face owner')
            scene['frontContactUpperArmFaces'] = arms
        if 'frontOcclusionGroups' in raw_descriptor:
            binding = raw_descriptor['frontOcclusionGroups']
            if (not frozen_sha or not isinstance(binding, dict)
                    or not isinstance(binding.get('actionIds'), list) or not binding['actionIds']
                    or any(not isinstance(action, str) or action not in motions for action in binding['actionIds'])
                    or len(set(binding['actionIds'])) != len(binding['actionIds'])):
                raise ValueError('Front occlusion needs a frozen mesh and unique compiled action IDs')
            base_end = scene.get('frontContactFaces', {}).get('base', [0, primary_face_count])[1]
            stop = scene.get('frontContactUpperArmFaces', {}).get('left', [base_end])[0]
            for name in ('coverFaces', 'rearFaces'):
                faces = binding.get(name)
                if (not isinstance(faces, list) or not faces
                        or any(type(face) is not int or not 0 <= face < stop for face in faces)
                        or len(set(faces)) != len(faces)):
                    raise ValueError('Front occlusion needs unique face indices within the ordinary base: '+name)
            if not set(binding['coverFaces']).isdisjoint(binding['rearFaces']):
                raise ValueError('Front occlusion cover and rear faces must be disjoint')
            scene['frontOcclusionGroups'] = {name: binding[name] for name in ('actionIds', 'coverFaces', 'rearFaces')}
        if inferred_material is not None:
            scene['inferredMaterialAvailable'] = inferred_material.tolist()
        if back_fields:
            scene.update(backFaceUV=back_uv.tolist(), backKnownFaces=back_known.tolist())
        if inferred_back_material is not None:
            scene['inferredBackMaterialAvailable'] = inferred_back_material.tolist()
        scene.update({key: rig[key].tolist() for key in ("skin_joints", "skin_weights", "joint_rest")})
        scene.update(imageSize=[pixels.shape[1], pixels.shape[0]], textureSize=[paint.shape[1], paint.shape[0]], textureURL="textures/source.png",
                     jointMatrices=rest_matrices.transpose(0, 2, 1).reshape(-1, 16).tolist(),
                     joint_names=rig["joint_names"].tolist(), joint_parents=rig["joint_parents"].tolist(),
                     joint_offsets=rig["joint_offsets"].tolist(),
                     motionURL="motions.json", characterId=source["characterId"], revision=revision,
                     motionSha256=sha256(target / "motions.json") if stream is None else None,
                     completeModelPassed=False, fullActionPassed=False)
        if not back_fields and 'material_atlas' not in mesh and 'face_source_index' not in mesh:
            scene['mipmappedSource'] = True
        if reverse_paint is not None:
            scene.update(backTextureURL='textures/reverse.png', backTextureSha256=sha256(reverse_texture),
                         backTextureSize=[reverse_paint.shape[1], reverse_paint.shape[0]])
        for field in ('filteredMaterialOwners', 'opaqueBackingOwners'):
            if field not in raw_descriptor:
                continue
            owners = raw_descriptor[field]
            if field == 'opaqueBackingOwners' and isinstance(owners, dict):
                kinds = owners.get('partKinds')
                if not isinstance(kinds, list) or not kinds or any(not isinstance(k, str) for k in kinds):
                    raise ValueError('opaqueBackingOwners.partKinds must list declared part kinds')
                parts = [part for part in raw_descriptor['parts'] if part['kind'] in kinds]
                if {part['kind'] for part in parts} != set(kinds):
                    raise ValueError('opaqueBackingOwners.partKinds must match the declared parts of this character')
                owners = [part['owner'] for part in parts]
            present = set(mesh['face_owners'])
            if not isinstance(owners, list) or any(type(owner) is not int or owner < 0 or owner not in present for owner in owners):
                raise ValueError(f'{field} must name existing material owner IDs')
            scene[field] = owners
        if stream is not None:
            makedirs(target / 'streams')
            copyfile(position_stream, target / 'streams/positions.json')
            scene.pop('motionURL');scene.pop('motionSha256')
            scene.update(positionMode='world-stream', positionStreamURL='streams/positions.json',
                         positionStreamSha256=sha256(target / 'streams/positions.json'))
            if stream.get('morphMode'):
                scene['worldMorphMode'] = stream['morphMode']
            if action_stream:
                scene.update(positionStreamSchema=ACTION_SCHEMA, frozenModelSha256=stream['frozenModelSha256'])
        if 'renderBounds' in raw_descriptor:
            scene['renderBounds'] = raw_descriptor['renderBounds']
        if directional_paint is not None:
            scene['directionalPaint'] = directional_paint
            if flow_material is not None:
                scene['directionalFlow'] = flow_material
            if cutout_material is not None:
                scene['directionalCutout'] = cutout_material
        scene.update({key: facial_binding[key] for key in ('expressionMorphs', 'gazeEyes', 'expressionMaterials') if key in facial_binding})
        if 'surfaceMorphs' in raw_descriptor:
            surface = raw_descriptor['surfaceMorphs']
            if not frozen_sha or surface.get('modelSha256') != frozen_sha:
                raise ValueError('Sparse surface morphs require the exact frozen model they were registered on')
            morphs = scene['expressionMorphs']
            channels = morphs['channels']
            for name, channel in surface['channels'].items():
                indices, deltas = channel['indices'], np.asarray(channel['deltas'], dtype=float)
                if (not name or name in channels or name in morphs.get('aliases', {})
                        or not indices or any(type(i) is not int or not 0 <= i < len(mesh['positions']) for i in indices)
                        or len(set(indices)) != len(indices) or deltas.shape != (len(indices), 3)
                        or not np.isfinite(deltas).all()):
                    raise ValueError('Invalid registered surface morph: '+name)
                channels[name] = dict(indices=indices, deltas=deltas.tolist())
                if 'viewVisibility' in channel:
                    if stream is not None:
                        raise ValueError('View-driven surface morphs require a skinned rig')
                    _validate_view_visibility(channel['viewVisibility'])
                    channels[name]['viewVisibility'] = channel['viewVisibility']
            if len(channels) > 16:
                raise ValueError('The renderer supports up to sixteen active morph channels')
            surface['modelSha256'] = sha256(target / 'models' / (outfit_id + '.npz'))
        if stream is None and (override_report or rig_override_report) and not scene.get('frontContactFaces'):
            fitted_bounds = derive_solo_render_bounds(mesh, rig, motions, scene['imageSize'],
                                                      scene.get('renderBounds'), scene.get('expressionMorphs'),
                                                      motion_library.get('transitionGround'))
            if fitted_bounds is not None:
                scene.update(renderBounds=fitted_bounds, renderBoundsMode=RENDER_BOUNDS_MODE)
        if hair_recipe is not None:
            from .hair_layer_sources import freeze_hair_volumes
            freeze_hair_volumes(target / 'recipe', hair_dependencies)
            raw_descriptor['hairVolume'] = hair_recipe
            write_json(target / 'hair-volume-report.json', {'strands': hair_report})
        write_json(target / "recipe" / "descriptor.json", raw_descriptor)
        np.save(target / "recipe" / "owners.npy", source_owners, allow_pickle=False)
        if material_evidence_refs:
            scene['materialEvidence'] = material_evidence_refs
        write_json(target / "model-scene.json", scene, compact=True)
        runtime_names = MODEL_RUNTIME_FILES
        for name in runtime_names:
            path = SKILL_ROOT / "assets" / "runtime" / name
            copyfile(path, target / name)
        mask_unknown = int(np.count_nonzero((pixels[:, :, 3] > 0) & (source_owners == 0)))
        report = dict(revision=revision, sourceSha256=source["sha256"],
                      modelFingerprint=header["fingerprint"], vertices=len(mesh["positions"]),
                      triangles=len(mesh["triangles"]), actions=len(motions), unboundChannels=sorted(unbound),
                      expressionChannels=list(scene["expressionMorphs"]["channels"]),
                      unboundExpressions=scene["expressionMorphs"]["unboundExpressions"],
                      supportConditioned=bool(support_legs), supportUnresolvedFrames=len(support_failures),
                      supportAnchorsPassed=bool(support_legs) and not support_failures,
                      unknownSemanticPixels=mask_unknown, knownFrontMaterialPixels=int(np.count_nonzero(pixels[:, :, 3])),
                      semanticAssignmentComplete=mask_unknown == 0,
                      frontModelBuilt=True, hiddenGeometrySupplied=False, completeModelPassed=False,
                      multiviewGeometrySupplied=view_report is not None,
                      referencedMotionActions=(list(override_report['actions']) if override_report else [])
                          + (list(rig_override_report['actions']) if rig_override_report else []),
                      defaultMotionSampleRate=library.get('sampleRate'),
                      positionStreamActions=list(stream['actions']) if action_stream else [],
                      fullActionPassed=False, nativeVisualPassed=False, installed=False)
        fitted = [joint for joint in descriptor['jointPixels'] if joint.get('basis') == 'visible-part-row']
        if fitted:
            report['partFittedJoints'] = fitted
        write_json(target / "build-report.json", report)
        write_json(target / "support-report.json", dict(conditioned=bool(support_legs),
                   failures=support_failures, meshSoleContactPassed=False, collisionPassed=False))
        required_actions = list(dict.fromkeys([*DEFAULT_ACTION_IDS, *motions]))
        ledger = create_ledger([outfit_id], revision=revision, actions=required_actions,
                               source_hashes={outfit_id: source["sha256"]})
        if stream is not None and not action_stream:
            reason = 'Actor-clock hold snapshots provide no action playback; action-keyed solver clips are unavailable'
            ledger = apply_capabilities(ledger,
                required={outfit_id: dict(actions=list(DEFAULT_ACTION_IDS), reachableEdges=[])},
                executable={outfit_id: dict(actions=[], reachableEdges=[])},
                unavailable_reasons={'action:'+outfit_id+':'+action:reason for action in DEFAULT_ACTION_IDS})
        if action_stream:
            from .transitions import reachable_edges
            required_edges = reachable_edges(required_actions)['reachableEdges']
            executable_edges = reachable_edges(list(stream['actions']))['reachableEdges']
            ledger = apply_capabilities(ledger,
                required={outfit_id:dict(actions=required_actions, reachableEdges=required_edges)},
                executable={outfit_id:dict(actions=list(stream['actions']), reachableEdges=executable_edges)},
                unavailable_reasons={'action:'+outfit_id+':'+action:'Required action has no authored world-position clip'
                                     for action in DEFAULT_ACTION_IDS if action not in stream['actions']})
        selected_sources = [source]
        if view_report:
            ids = {item['referenceId'] for item in view_report['views']}
            ids.update(item['referenceId'] for item in view_report.get('backMaterials', []))
            selected_sources = [item for item in project['references'] if item['id'] in ids]
            ledger['items']['model:'+outfit_id]['sourceHashes'] = {item['id']:item['sha256'] for item in selected_sources}
        if hair_sources:
            selected_ids = {item['id'] for item in selected_sources}
            selected_sources.extend(item for item in project['references'] if item['id'] in hair_sources - selected_ids)
        if override_report:
            for action in override_report['motionOverrideReport']:
                ledger['items']['action:'+outfit_id+':'+action['actionId']]['observationSha256'] = action['observationSha256']
            selected_ids = {item['id'] for item in selected_sources}
            observation_ids = {item['id'] for item in override_report['observationSources']}
            selected_sources.extend(item for item in project['references'] if item['id'] in observation_ids-selected_ids)
        if rig_override_report:
            for action in rig_override_report['rigMotionOverrideReport']:
                ledger['items']['action:'+outfit_id+':'+action['actionId']]['motionSha256'] = action['motionSha256']
            selected_ids = {item['id'] for item in selected_sources}
            motion_ids = {item['id'] for item in rig_override_report['motionSources']}
            selected_sources.extend(item for item in project['references'] if item['id'] in motion_ids-selected_ids)
        source_records = {item['id']: item for item in project['references']}
        selected_ids = {item['id'] for item in selected_sources}
        for item in selected_sources:
            for ancestor in item.get('references', ()):
                if ancestor not in selected_ids:
                    selected_sources.append(source_records[ancestor])
                    selected_ids.add(ancestor)
        write_json(evidence / "quality.json", ledger)
        asset_id = "source"
        # These raster frames are explicit local fallback; primary animation uses
        # the frozen rig matrices above. Their existence never signs action gates.
        clips = {action: dict(duration=value["durationMs"], loop=value["loop"], ready=False,
                        frames=[dict(duration=value["durationMs"], layers=[dict(asset=asset_id,
                            source=[0, 0, pixels.shape[1], pixels.shape[0]], target=[0, 0, 192, 208])])])
                 for action, value in motions.items()}
        manifest = dict(version=2, petId="bound-by-explicit-host", characterId=source["characterId"],
                        nativeFallbackPolicy="restore-host", assets={asset_id: fallback_texture.relative_to(target).as_posix()},
                        outfits={outfit_id: dict(clips=clips, dances={})},
                        modelScene="model-scene.json", ready=False,
                        completeModelPassed=False, fullActionPassed=False)
        if stream is not None:
            manifest['assets']['position-stream'] = scene['positionStreamURL']
            manifest['positionStreamSha256'] = scene['positionStreamSha256']
        write_json(target / "runtime" / "manifest.json", manifest)
        resource_paths = [path for path in walk_files(target)
                          if path.name not in runtime_names
                          and '__pycache__' not in path.relative_to(target).parts
                          and path.suffix not in ('.pyc', '.pyo')]
        package = dict(schemaVersion=1, runtimeKind="local-model-v1", characterId=source["characterId"], displayName=project["displayName"],
                       revision=revision, style=project["style"], outfits={outfit_id: dict(model="models/" + outfit_id + ".npz")},
                       runtimeManifest="runtime/manifest.json", modelScene="model-scene.json",
                       runtimeModules={name: sha256(target/name) for name in runtime_names if name.endswith('.js')},
                       runtimeSupportFiles={name: sha256(target/name) for name in runtime_names if not name.endswith('.js')},
                       expressionMaterialSources=material_sources,
                       sources=[{key: value for key, value in item.items() if key != "toolReceipt"} for item in selected_sources],
                       resources=[dict(path=path.relative_to(target).as_posix(), sha256=sha256(path), kind=path.suffix[1:] or "file")
                                  for path in resource_paths])
        write_json(target / "character.json", package)
        project["builds"].append(dict(revision=revision, path=build_path.relative_to(root).as_posix(),
                                      sourceSha256=source["sha256"], modelFingerprint=header["fingerprint"],
                                      completeModelPassed=False, fullActionPassed=False, installed=False))
    return dict(buildRoot=str(build_path), **report)


def check_build(directory, revision=None):
    root, project = load_project(directory)
    if not project["builds"]:
        raise ValueError("Project has no build to inspect")
    selected = next((item for item in project["builds"] if item["revision"] == revision), None) if revision else project["builds"][-1]
    if selected is None:
        raise ValueError("Unknown build revision: " + str(revision))
    target = root / selected["path"]
    package = json.loads(read_text(target / "character.json"))
    mismatches = [item["path"] for item in package["resources"]
                  if not is_file(target / item["path"]) or sha256(target / item["path"]) != item["sha256"]]
    mismatches.extend(name for name, expected in package.get('runtimeModules', {}).items()
                      if not is_file(target/name) or sha256(target/name) != expected)
    support_frozen = 'runtimeSupportFiles' in package
    if support_frozen:
        support_files = package['runtimeSupportFiles']
        required_support = {name for name in MODEL_RUNTIME_FILES if not name.endswith('.js')}
        support_mismatches = sorted(required_support ^ support_files.keys())
        support_mismatches.extend(name for name in sorted(required_support & support_files.keys())
                                  if not is_file(target/name) or sha256(target/name) != support_files[name])
        mismatches.extend(support_mismatches)
        support_frozen = not support_mismatches
    quality = summarize(json.loads(read_text(root / "evidence" / selected["revision"] / "quality.json")))
    report = json.loads(read_text(target / "build-report.json"))
    pose_reviews = []
    motion_report = target / "motion-reference-report.json"
    if is_file(motion_report):
        for action in json.loads(read_text(motion_report)).get("motionOverrideReport", []):
            reviews = {key: action[key] for key in ("sourcePoseReview", "retargetPoseReview") if key in action}
            if reviews:
                pose_reviews.append(dict(actionId=action["actionId"], **reviews))
    return dict(revision=selected["revision"], buildRoot=str(target), resourceHashesPassed=not mismatches,
                frozenRuntimeSupportFilesValidated=support_frozen,
                mismatches=mismatches, build=report, quality=quality, motionPoseReviews=pose_reviews,
                installable=not mismatches and quality["preInstallGatesPassed"])
