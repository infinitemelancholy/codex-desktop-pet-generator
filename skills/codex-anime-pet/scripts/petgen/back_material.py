"""Register isolated reverse-surface paint against an existing rest mesh."""

import numpy as np
from PIL import Image

from .project import sha256
from .surfaces import _frontmost_triangle_depth, _owned_chart_footprints
from .windows_paths import native, resolve


def load_back_materials(root, records, entries, spec_root, front_source, exterior_ids):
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
        loaded.append(dict(paint=paint, labels=labels, owners=owners, bounds=bounds,
                           basis=basis, center=center, principal=principal, scale=scale,
                           provenance=dict(referenceId=reference_id, sourceSha256=source['sha256'],
                                           ownersSha256=entry['ownersSha256'], origin=origin,
                                           materialKind=material_kind, ownerIds=owners,
                                           camera=camera, bounds=entry['bounds'])))
    return loaded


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
    return atlas, front_uv, dict(back_face_uv=back, back_known_faces=observed,
                                   inferred_back_material_available=generated,
                                   back_material_atlas=back_atlas, back_material_evidence=back_evidence), report
