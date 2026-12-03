"""Register isolated reverse-surface paint against an existing rest mesh."""

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .project import sha256
from .surfaces import _frontmost_triangle_depth, _owned_chart_footprints
from .windows_paths import native, resolve


def load_back_materials(root, records, entries, spec_root, front_source, exterior_ids, *, front_view=None):
    """Validate imported sources and freeze the orthographic projection contract."""
    if not isinstance(entries, list):
        raise ValueError('backMaterials must list isolated reverse-surface registrations')
    exterior_hashes = {records[reference_id]['sha256'] for reference_id in exterior_ids}
    exterior_hashes.add(front_source['sha256'])
    loaded = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('referenceId'), str):
            raise ValueError('Back material requires an imported surface referenceId')
        reference_id = entry['referenceId']
        source = records.get(reference_id)
        if (not source or reference_id in seen or source.get('role') != 'surface'
                or source.get('characterId') != front_source['characterId']
                or source.get('outfitId') != front_source['outfitId']
                or source.get('review') == 'failed' or not source.get('mayBeReference', True)
                or source['sha256'] in exterior_hashes):
            raise ValueError('Back material needs a unique eligible same-character and outfit source distinct from exterior images')
        seen.add(reference_id)

        origin = source['origin']
        material_kind = entry.get('materialKind', 'generated')
        if (material_kind not in ('observed', 'generated')
                or material_kind == 'observed' and origin not in ('uploaded', 'linked')):
            raise ValueError('Observed back material needs an explicit observed registration backed by an uploaded or linked source')
        if origin in ('generated', 'derived'):
            pending, ancestors = list(source.get('references', ())), set()
            while pending:
                ancestor = pending.pop()
                if ancestor not in ancestors:
                    ancestors.add(ancestor)
                    pending.extend(records.get(ancestor, {}).get('references', ()))
            if front_source['id'] not in ancestors:
                raise ValueError('Generated back material must identify the front identity in its registered lineage')

        owners = entry.get('ownerIds')
        if (not isinstance(owners, list) or not owners
                or any(type(owner) is not int or owner <= 0 for owner in owners)
                or len(set(owners)) != len(owners)):
            raise ValueError('Back material ownerIds must identify distinct positive semantic parts')
        bounds = np.asarray(entry.get('bounds'), dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
            raise ValueError('Back material needs ordered finite XYZ bounds in reconstruction units')
        camera = entry.get('camera')
        if not isinstance(camera, dict):
            raise ValueError('Back material needs an orthographic camera')
        basis = np.asarray([camera.get(key) for key in ('right', 'down', 'toward')], dtype=float)
        center = np.asarray(camera.get('center'), dtype=float)
        principal = np.asarray(camera.get('principalPoint'), dtype=float)
        scale = camera.get('pixelsPerUnit')
        parity = camera.get('horizontalParity', 1)
        if (basis.shape != (3, 3) or not np.isfinite(basis).all()
                or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-7)
                or center.shape != (3,) or not np.isfinite(center).all()
                or principal.shape != (2,) or not np.isfinite(principal).all()
                or type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0
                or type(parity) is not int or parity not in (-1, 1) or not np.isclose(np.linalg.det(basis), parity)):
            raise ValueError('Back material needs an explicit orthonormal orthographic camera')

        source_override = entry.get('sourcePath')
        owner_file = entry.get('ownersPath')
        if (not isinstance(owner_file, str) or not owner_file
                or source_override is not None and (not isinstance(source_override, str) or not source_override)):
            raise ValueError('Back material needs explicit source and ownership paths')
        source_path = resolve(spec_root / source_override if source_override else root / source['path'], strict=True)
        owner_path = resolve(spec_root / owner_file, strict=True)
        if sha256(source_path) != source['sha256'] or sha256(owner_path) != entry.get('ownersSha256'):
            raise ValueError('Back material source or ownership mask no longer matches its registered hash')
        with Image.open(native(source_path)) as image:
            paint = np.asarray(image.convert('RGBA'))
        labels = np.load(native(owner_path), allow_pickle=False)
        if (labels.shape != paint.shape[:2] or labels.dtype.kind not in 'iu'
                or set(np.unique(labels)) - {0, *owners}
                or any(not np.any(labels == owner) for owner in owners)):
            raise ValueError('Back material ownership mask must match the source image and declared targets')
        material = dict(paint=paint, labels=labels, owners=owners, bounds=bounds,
                        basis=basis, center=center, principal=principal, scale=scale,
                        provenance=dict(referenceId=reference_id, sourceSha256=source['sha256'],
                                        ownersSha256=entry['ownersSha256'], origin=origin,
                                        materialKind=material_kind, ownerIds=owners,
                                        camera=camera, bounds=entry['bounds']))
        if 'targetFrontLayer' in entry:
            layer = entry['targetFrontLayer']
            if (not isinstance(layer, dict) or front_view is None
                    or layer.get('referenceId') != front_source['id']
                    or layer.get('sourceSha256') != front_source['sha256']
                    or not isinstance(layer.get('maskPath'), str) or not layer['maskPath']
                    or type(layer.get('label')) is not int or layer['label'] <= 0):
                raise ValueError('Back material targetFrontLayer needs a positive label and the canonical front identity')
            layer_path = resolve(spec_root / layer['maskPath'], strict=True)
            if sha256(layer_path) != layer.get('maskSha256'):
                raise ValueError('Back material targetFrontLayer mask no longer matches its registered hash')
            layers = np.load(native(layer_path), allow_pickle=False)
            front_rgba = front_view['rgba']
            if layers.shape != front_rgba.shape[:2] or layers.dtype.kind not in 'iu' or (layers < 0).any():
                raise ValueError('Back material targetFrontLayer needs a matching nonnegative integer mask')
            target = layers == layer['label']
            if (not target.any() or not np.isin(front_view['owner_mask'][target], owners).all()
                    or not (front_rgba[target, 3] > 0).all()):
                raise ValueError('Back material targetFrontLayer must lie within its visible front owner parts')
            material.update(front_layer=target, front_camera=front_view['camera'],
                            front_owners=front_view['owner_mask'])
            material['allow_swatch_reuse'] = (material_kind == 'generated' and source.get('review') == 'passed'
                                             and origin in ('generated', 'derived'))
            material['provenance']['targetFrontLayer'] = {
                key: layer[key] for key in ('referenceId', 'sourceSha256', 'maskSha256', 'label')
            }
        loaded.append(material)
    return loaded


def _visible_front_layer(corners, normals, candidates, mask, camera):
    """Witness layer ownership on the same geometric face in the original front view."""
    basis = np.asarray([camera[key] for key in ('right', 'down', 'toward')])
    projected = (corners - camera['center']) @ basis.T
    projected[..., :2] = projected[..., :2] * camera['pixelsPerUnit'] + camera['principalPoint']
    pixels = projected[candidates, :, :2]
    low, high = pixels.min(axis=1), pixels.max(axis=1)
    height, width = mask.shape
    in_frame = ((low >= 0) & (high <= [width - 1, height - 1])).all(axis=1)
    facing = normals[candidates] @ basis[2] > 1e-6
    candidates = candidates[in_frame & facing]
    footprints = _owned_chart_footprints(projected[candidates, :, :2], mask)
    candidates = candidates[footprints]
    probes = np.array([[1/3, 1/3, 1/3], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8],
                       [.49, .49, .02], [.49, .02, .49], [.02, .49, .49]])
    samples = probes @ projected[candidates]
    depth = _frontmost_triangle_depth(projected, samples[..., :2].reshape(-1, 2))
    visible = (samples[..., 2] >= depth.reshape(samples.shape[:2]) - 1e-6).all(axis=1)
    return candidates[visible]


def _connected_to_registered_lining(triangles, candidates, seeds):
    faces = np.flatnonzero(candidates | seeds)
    edges = np.sort(triangles[faces][:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2)
    _, edge_ids, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(edge_ids.ravel(), kind='stable')
    shared = (np.cumsum(counts) - counts)[counts == 2]
    left, right = order[shared] // 3, order[shared + 1] // 3
    adjacency = csr_matrix((np.ones(len(shared)), (left, right)), shape=(len(faces), len(faces)))
    _, components = connected_components(adjacency, directed=False)
    matched = np.isin(components, components[seeds[faces]])
    return faces[matched & candidates[faces]]


def _swatch_views(basis):
    for axis in (0, 1):
        for angle in (15, -15, 30, -30, 45, -45):
            radians = np.deg2rad(angle)
            sine, cosine = np.sin(radians), np.cos(radians)
            camera = basis.copy()
            camera[axis] = cosine * basis[axis] + sine * basis[2]
            camera[2] = cosine * basis[2] - sine * basis[axis]
            yield camera


def _reuse_registered_swatch(triangles, corners, normals, owners, material, owner, seeds, occupied):
    valid = material['labels'] == owner
    paint = material['paint'][valid]
    # Allow one code value of near-opaque raster variation. Preserve RGBA and
    # leave perforated or patterned swatches at the registered projection.
    alpha = paint[:, 3]
    if (alpha.min() < 253 or np.ptp(alpha) > 1
            or np.ptp(paint[:, :3], axis=0).max() > 32
            or np.any(binary_fill_holes(valid) & ~valid)):
        return None
    y, x = np.nonzero(valid)
    origin = np.array([x.min(), y.min()])
    low, high = origin + 1, np.array([x.max(), y.max()]) - 1
    if (high <= low).any():
        return None
    lo, hi = material['bounds']
    bounded = ((corners >= lo) & (corners <= hi)).all(axis=(1, 2))
    scoped = np.flatnonzero(bounded & (owners == owner))
    unknown = scoped[~occupied[scoped]]
    if not len(unknown):
        return None
    mask = material['front_layer'] & (material['front_owners'] == owner)
    witnessed = _visible_front_layer(corners, normals, unknown, mask, material['front_camera'])
    if not len(witnessed):
        return None
    candidates = np.zeros(len(corners), dtype=bool)
    candidates[witnessed] = True
    face_ids = _connected_to_registered_lining(triangles, candidates, seeds)
    if not len(face_ids):
        return None

    center = material['center']
    scope_corners = corners[scoped] - center
    bounds_corners = np.stack(np.meshgrid(*zip(lo, hi)), axis=-1).reshape(-1, 3) - center
    local_faces = np.searchsorted(scoped, face_ids)
    probes = np.array([[1/3, 1/3, 1/3], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8],
                       [.49, .49, .02], [.02, .49, .49], [.49, .02, .49]])
    scores = np.zeros(len(face_ids))
    uv = np.zeros((len(face_ids), 3, 2))
    for basis in _swatch_views(material['basis']):
        projected_bounds = (bounds_corners @ basis.T)[:, :2]
        scale = min(material['scale'], ((high - low) / np.ptp(projected_bounds, axis=0)).min())
        principal = (low + high - (projected_bounds.min(axis=0) + projected_bounds.max(axis=0)) * scale) / 2
        projected = scope_corners @ basis.T
        projected[..., :2] = projected[..., :2] * scale + principal
        targets = projected[local_faces]
        facing = -normals[face_ids] @ basis[2]
        in_chart = ((targets[..., :2] >= low) & (targets[..., :2] <= high)).all(axis=(1, 2))
        search = np.flatnonzero(in_chart & (facing > np.maximum(.16, scores)))
        search = search[_owned_chart_footprints(targets[search, :, :2], valid)]
        if not len(search):
            continue
        samples = probes @ targets[search]
        depth = _frontmost_triangle_depth(projected, samples[..., :2].reshape(-1, 2))
        visible = (samples[..., 2] >= depth.reshape(samples.shape[:2]) - 1e-6).all(axis=1)
        confirmed = search[visible]
        uv[confirmed] = targets[confirmed, :, :2] - origin
        scores[confirmed] = facing[confirmed]
    matched = scores > 0
    return face_ids[matched], uv[matched]


def bind_back_materials(hull, atlas, front_uv, materials):
    """Project reverse-facing, owner-scoped charts without scaling source RGBA."""
    if not materials:
        return atlas, front_uv, {}, []
    corners = hull['positions'][hull['triangles']]
    normals = hull['face_normals']
    owners = hull['face_owners']
    scores = np.zeros(len(corners))
    assigned = np.full(len(corners), -1, dtype=np.intp)
    pixels = np.zeros(front_uv.shape)
    charts = []
    report = []
    probes = np.array([[1/3, 1/3, 1/3], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
    for material in materials:
        paint, labels = material['paint'], material['labels']
        lo, hi = material['bounds']
        basis = material['basis']
        facing = -normals @ basis[2]
        bounded = ((corners >= lo) & (corners <= hi)).all(axis=(1, 2))
        report.append(dict(material['provenance'], facesByOwner={}, visibility='isolated-reverse-part'))
        if 'front_layer' in material:
            report[-1]['frontLayerWitnessFaces'] = 0
        for owner in material['owners']:
            scoped = np.flatnonzero(bounded & (owners == owner))
            if not len(scoped):
                continue
            projected = (corners[scoped] - material['center']) @ basis.T
            projected[..., :2] = projected[..., :2] * material['scale'] + material['principal']
            valid = labels == owner
            y, x = np.nonzero(valid)
            xmin, ymin, xmax, ymax = x.min(), y.min(), x.max(), y.max()
            low = projected[..., :2].min(axis=1)
            high = projected[..., :2].max(axis=1)
            eligible = np.flatnonzero((facing[scoped] > 1e-6) & (scores[scoped] < facing[scoped])
                                      & (low >= [xmin, ymin]).all(axis=1)
                                      & (high <= [xmax, ymax]).all(axis=1))
            if 'front_layer' in material:
                target = material['front_layer'] & (material['front_owners'] == owner)
                validated = _visible_front_layer(corners, normals, scoped[eligible],
                                                 target, material['front_camera'])
                report[-1]['frontLayerWitnessFaces'] += int(len(validated))
                eligible = np.searchsorted(scoped, validated)
            footprint = _owned_chart_footprints(projected[eligible, :, :2], valid)
            eligible = eligible[footprint]
            if not len(eligible):
                continue
            samples = probes @ projected[eligible]
            # A front-facing fold in the same isolated part still blocks the donor ray.
            depth = _frontmost_triangle_depth(projected, samples[..., :2].reshape(-1, 2))
            visible = (samples[..., 2] >= depth.reshape(samples.shape[:2]) - 1e-6).all(axis=1)
            mapped = eligible[visible]
            if not len(mapped):
                continue
            rows, cols = slice(ymin, ymax + 1), slice(xmin, xmax + 1)
            chart = np.where(valid[rows, cols, None], paint[rows, cols], 0).astype(np.uint8)
            face_ids = scoped[mapped]
            pixels[face_ids] = projected[mapped, :, :2] - [xmin, ymin]
            scores[face_ids] = facing[face_ids]
            assigned[face_ids] = len(charts)
            charts.append((chart, owner, len(report) - 1))

    for entry in report:
        entry['boundFaces'] = 0
    if not charts:
        return atlas, front_uv, {}, report
    used = [(index, chart, owner, source) for index, (chart, owner, source) in enumerate(charts)
            if np.any(assigned == index)]
    width = max(chart.shape[1] for _, chart, _, _ in used)
    placements = []
    top = 0
    for index, chart, owner, source in used:
        bound = assigned == index
        count = int(bound.sum())
        placements.append((chart, top))
        pixels[bound] += [.5, top + .5]
        report[source]['facesByOwner'][str(owner)] = count
        report[source]['boundFaces'] += count
        top += chart.shape[0]
    back_size = np.array([width, top])
    back_atlas = np.zeros((top, width, 4), np.uint8)
    for chart, y in placements:
        h, w = chart.shape[:2]
        back_atlas[y:y+h, :w] = chart

    back_evidence = np.zeros_like(back_atlas)
    back_evidence[..., 3] = 255
    back_evidence[..., 1] = np.where(back_atlas[..., 3] > 0, 255, 0)
    back = front_uv.copy()
    observed = np.zeros(len(corners), dtype=bool)
    generated = np.zeros(len(corners), dtype=bool)
    for index, _, _, source in used:
        bound = assigned == index
        back[bound] = pixels[bound] / back_size
        flags = observed if report[source]['materialKind'] == 'observed' else generated
        flags[bound] = True
    if any(material.get('allow_swatch_reuse') for material in materials):
        occupied = assigned >= 0
        proposed = np.full(len(corners), -1, dtype=np.intp)
        contested = np.zeros(len(corners), dtype=bool)
        for (index, _, owner, source), (_, chart_top) in zip(used, placements, strict=True):
            material = materials[source]
            if not material.get('allow_swatch_reuse'):
                continue
            result = _reuse_registered_swatch(hull['triangles'], corners, normals, owners, material, owner,
                                               assigned == index, occupied)
            if result is None:
                continue
            face_ids, chart_uv = result
            contested[face_ids] |= proposed[face_ids] >= 0
            proposed[face_ids] = index
            pixels[face_ids] = chart_uv + [.5, chart_top + .5]

        accepted = (proposed >= 0) & ~contested
        back[accepted] = pixels[accepted] / back_size
        generated[accepted] = True
        for index, _, owner, source in used:
            faces = np.flatnonzero(accepted & (proposed == index))
            if not len(faces):
                continue
            entry = report[source]
            entry['facesByOwner'][str(owner)] += len(faces)
            entry['boundFaces'] += len(faces)
            entry.setdefault('inferredSwatchReuse', {})[str(owner)] = faces.tolist()
            donor_alpha = materials[source]['paint'][materials[source]['labels'] == owner, 3]
            entry['swatchAlpha'] = 'opaque' if (donor_alpha == 255).all() else 'near-opaque'
    return atlas, front_uv, dict(back_face_uv=back, back_known_faces=observed,
                                   inferred_back_material_available=generated,
                                   back_material_atlas=back_atlas, back_material_evidence=back_evidence), report
