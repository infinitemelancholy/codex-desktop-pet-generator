"""Source-owned material samples for a frozen rest mesh and UV layout.

This module registers declared masks/face sides; it does not infer segmentation
or certify visual identity. UV samples are source pixel coordinates (x, y).
References are source IDs, including rejected ancestors in the same registry.
Synthesized directional samples can be stabilized before atlas registration.
"""
import hashlib
from numbers import Integral
from pathlib import Path

import numpy as np
from PIL import Image


def apply_directional_patches(atlas, patches, descriptor_dir):
    """Copy reviewed RGBA pixels into the final atlas in declaration order."""
    if not isinstance(patches, list) or not patches:
        raise ValueError('Directional reviewedPatches must be a nonempty list')
    size = (atlas.shape[1], atlas.shape[0])
    for patch in patches:
        if not isinstance(patch, dict):
            raise ValueError('A directional patch needs textureURL and maskURL')
        paths = [patch.get(key) for key in ('textureURL', 'maskURL')]
        if any(not isinstance(path, str) or not path or Path(path).is_absolute() for path in paths):
            raise ValueError('Directional patch URLs must be descriptor-relative paths')
        with Image.open(descriptor_dir / paths[0]) as paint, Image.open(descriptor_dir / paths[1]) as mask:
            if paint.mode != 'RGBA' or mask.mode != 'L' or paint.size != size or mask.size != size:
                raise ValueError('Directional patch needs an atlas-sized RGBA texture and grayscale mask')
            coverage = np.asarray(mask)
            if np.any((coverage != 0) & (coverage != 255)):
                raise ValueError('Directional patch mask must contain only 0 and 255')
            np.copyto(atlas, np.asarray(paint), where=(coverage == 255)[..., None])


def stabilize_directional_paint(atlas, tile_size, columns, sample_count, source_samples,
                                *, editable_coverage=None):
    """Filter synthesized views using bidirectional flow in a circular atlas.

    The RGBA byte array starts with a row-major neutral view grid. Authored
    source tiles, unused tiles, and any appended expression rows retain their
    bytes. Optional tile-sized editable coverage ranges from zero to one.
    This is offline authoring and requires OpenCV and SciPy.
    """
    import cv2
    from scipy.ndimage import distance_transform_edt

    width, height = tile_size
    source_samples = tuple(source_samples)
    if (not source_samples
            or any(isinstance(index, bool) or not isinstance(index, Integral)
                   or not 0 <= index < sample_count for index in source_samples)
            or len(set(source_samples)) != len(source_samples)):
        raise ValueError('Directional paint needs unique integer source sample indices within the atlas')
    if min(width, height) < 8 or max(width, height) < 12:
        raise ValueError('Directional paint flow needs a short side of at least 8 pixels and a long side of at least 12')
    if sample_count < 5 or not 1 <= columns <= sample_count:
        raise ValueError('Directional paint flow needs at least five samples and a valid column count')
    rows = (sample_count + columns - 1) // columns
    if (atlas.dtype != np.uint8
            or atlas.ndim != 3 or atlas.shape[2] != 4
            or atlas.shape[0] < height * rows or atlas.shape[1] < width * columns):
        raise ValueError('Directional paint needs an RGBA atlas that covers the declared view grid')
    if editable_coverage is not None:
        editable_coverage = np.asarray(editable_coverage, dtype=np.float32)
        if (editable_coverage.shape != (height, width) or not np.isfinite(editable_coverage).all()
                or editable_coverage.min() < 0 or editable_coverage.max() > 1):
            raise ValueError('Editable coverage must be tile-sized with values from zero to one')
    else:
        editable_coverage = 1

    def smooth(values):
        u = np.clip(values, 0, 1)
        return u * u * (3 - 2 * u)

    def tile(texture, index):
        row, column = divmod(index, columns)
        return texture[height * row:height * (row + 1), width * column:width * (column + 1)]

    def blur(values, sigma):
        return cv2.GaussianBlur(values, (0, 0), sigma)

    def warp(values, flow):
        return cv2.remap(values, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)

    output = atlas.copy()
    fields = np.stack([tile(atlas, index) for index in range(sample_count)]).astype(np.float32) / 255
    premul = fields.copy()
    premul[..., :3] *= fields[..., 3:]
    grays = []
    for frame in premul:
        over_gray = frame[..., :3] + 0.79 * (1 - frame[..., 3:])
        grays.append(cv2.cvtColor(np.rint(over_gray * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY))
    y, x = np.mgrid[:height, :width].astype(np.float32)
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    engine.setVariationalRefinementIterations(5)
    offsets = (-2, -1, 1, 2)
    # Keep only the flow pairs needed for the active view and the next two.
    flow = {}
    for index, frame in enumerate(fields):
        distance = min(min((index - anchor) % sample_count, (anchor - index) % sample_count)
                       for anchor in source_samples)
        if distance == 0:
            continue
        samples = []
        for offset in offsets:
            neighbor = (index + offset) % sample_count
            initial = flow.pop((index, neighbor), None)
            if initial is None:
                initial = engine.calc(grays[index], grays[neighbor], None)
            reciprocal = engine.calc(grays[neighbor], grays[index], None)
            if neighbor > index and neighbor not in source_samples:
                flow[neighbor, index] = reciprocal
            # Retain part of the angular movement. Full compensation can also
            # warp the coverage jumps that this filter is intended to reduce.
            projected = warp(premul[neighbor], 0.66 * blur(initial, 2.0))
            agreement = np.linalg.norm(initial + warp(reciprocal, initial), axis=2)
            weight = np.exp(-0.16 * blur(agreement, 1.1)) * (1 if abs(offset) == 1 else 0.7)
            samples.append((projected, weight))
        rgb_sum = sum(values[..., :3] * weight[..., None] for values, weight in samples)
        opacity_sum = sum(values[..., 3] * weight for values, weight in samples)
        weight_sum = sum(weight for _, weight in samples)
        reference = rgb_sum / np.maximum(opacity_sum[..., None], 0.01)
        reference_alpha = opacity_sum / np.maximum(weight_sum, 0.01)
        ramp = smooth(distance / 2) * editable_coverage
        alpha = frame[..., 3]
        edge = (1 - smooth((alpha - 0.68) / 0.23)) * (1 - smooth((reference_alpha - 0.72) / 0.24))
        alpha = alpha + 0.67 * ramp * edge * (reference_alpha - alpha)
        # Keep large, consistent angular appearance changes. Attenuate short
        # color impulses where flow and the local low-frequency color agree.
        unusual = np.max(np.abs(reference - frame[..., :3]), axis=2)
        brightness = np.max(np.abs(blur(reference, 2.4) - blur(frame[..., :3], 2.4)), axis=2)
        balance = smooth((weight_sum - 0.8) / 2.1)
        mix = 0.68 * ramp * balance * smooth((reference_alpha - 0.65) / 0.30)
        mix *= (1 - smooth((brightness - 0.13) / 0.22)) * smooth((unusual - 0.055) / 0.21)
        color = frame[..., :3] + (reference - frame[..., :3]) * mix[..., None]
        nearest = distance_transform_edt(alpha < 0.61, return_distances=False, return_indices=True)
        empty = (alpha < 1 / 255) & (ramp > 0)
        color[empty] = color[nearest[0, empty], nearest[1, empty]]
        tile(output, index)[:] = np.rint(np.clip(np.dstack((color, alpha)), 0, 1) * 255).astype(np.uint8)
    return output


def copy_hidden_eye_paint(atlas, paint, hidden_samples):
    """Copy neutral RGB into the eye strips for registered views with no visible eye."""
    count = paint['sampleCount']
    if (not isinstance(hidden_samples, list)
            or any(type(index) is not int or not 0 <= index < count for index in hidden_samples)):
        raise ValueError('hiddenEyeSamples must list directional tile indices')
    width, height = paint['tileSize']
    columns = paint['columns']
    rows = (count + columns - 1) // columns
    offset = rows * height
    for name in ('eyelidBand', 'gazeBand'):
        band = paint.get(name)
        if band is None:
            continue
        top, strip_height = band['top'], band['height']
        levels = band['steps'] if name == 'eyelidBand' else 4
        for index in hidden_samples:
            row, column = divmod(index, columns)
            x = slice(column * width, (column + 1) * width)
            y = row * height + top
            neutral = atlas[y:y + strip_height, x, :3]
            for level in range(levels):
                y = offset + (level * rows + row) * strip_height
                atlas[y:y + strip_height, x, :3] = neutral
        offset += levels * rows * strip_height


def load_sources(source_root, records, rejected_sha256=()):
    """Load immutable RGBA and validate actual bytes and complete ancestry once.

    Paths must resolve inside source_root. Every record has id/path/sha256,
    origin (uploaded/generated/derived), and references (source IDs).
    """
    root = Path(source_root).resolve(strict=True)
    rejected = {value.lower() for value in rejected_sha256}
    registry = {}
    for record in records:
        source_id = record['id']
        if source_id in registry:
            raise ValueError('Duplicate source ID: ' + source_id)
        path = (root / record['path']).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError('Source escapes source root: ' + source_id)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record['sha256'].lower():
            raise ValueError('Source bytes changed: ' + source_id)
        if digest in rejected:
            raise ValueError('Rejected source content: ' + source_id)
        if record['origin'] not in ('uploaded', 'generated', 'derived'):
            raise ValueError('Invalid source origin: ' + source_id)
        references = list(record['references'])
        if record['origin'] == 'derived' and not references:
            raise ValueError('Derived source needs ancestry: ' + source_id)
        with Image.open(path) as image:
            rgba = np.array(image.convert('RGBA'), dtype=np.uint8)
        rgba.setflags(write=False)
        registry[source_id] = dict(id=source_id, path=str(path), sha256=digest,
                                   origin=record['origin'], references=references,
                                   rgbaSha256=hashlib.sha256(rgba.tobytes()).hexdigest(),
                                   rgba=rgba)
    visiting, completed = set(), set()

    def visit(source_id):
        if source_id not in registry:
            raise ValueError('Unresolved source ancestry: ' + source_id)
        if source_id in visiting:
            raise ValueError('Cyclic source ancestry: ' + source_id)
        if source_id in completed:
            return
        visiting.add(source_id)
        source = registry[source_id]
        generated = source['origin'] == 'generated'
        ancestors = set()
        for reference in source['references']:
            visit(reference)
            parent = registry[reference]
            generated |= parent['hasGeneratedAncestor']
            ancestors.update(parent['ancestorSha256'])
            ancestors.add(parent['sha256'])
        source['hasGeneratedAncestor'] = generated
        source['ancestorSha256'] = sorted(ancestors)
        visiting.remove(source_id)
        completed.add(source_id)

    for source_id in registry:
        visit(source_id)
    return registry


def bind_materials(source_root, records, part_masks, face_owners,
                   rest_fingerprint, uv_fingerprint, rejected_sha256=()):
    """Bind explicit face-side UV samples without repainting source pixels.

    part_masks: [{part, sourceId, side: front|back, mask: 2D bool array}].
    face_owners: [{face: int, side, part, sourceId?: str, uv?: Nx2 array}].
    Missing source/mask or samples outside the declared domain stay unknown.
    Each owner may include sourceRgba; changed supplied samples are rejected.
    A source can supply both sides only with independent side declarations;
    reusing overlapping source texels across opposite sides is rejected.
    """
    sources = load_sources(source_root, records, rejected_sha256)
    if not rest_fingerprint or not uv_fingerprint:
        raise ValueError('Frozen rest and UV fingerprints are required')
    domains, side_domains = {}, {}
    for entry in part_masks:
        source = sources[entry['sourceId']]
        mask = np.asarray(entry['mask'])
        if entry['side'] not in ('front', 'back'):
            raise ValueError('Material side must be front or back')
        if mask.dtype != np.bool_ or mask.shape != source['rgba'].shape[:2]:
            raise ValueError('Part mask must be source-sized boolean data')
        key = (entry['part'], entry['sourceId'], entry['side'])
        if key in domains:
            raise ValueError('Duplicate material domain: ' + str(key))
        content_key = (entry['part'], source['rgbaSha256'], entry['side'])
        opposite = (entry['part'], source['rgbaSha256'],
                    'back' if entry['side'] == 'front' else 'front')
        if opposite in side_domains and np.any(mask & side_domains[opposite]):
            raise ValueError('Front texels cannot be copied onto the back: ' + entry['part'])
        domains[key] = mask
        side_domains[content_key] = side_domains.get(content_key, np.zeros_like(mask)) | mask
    bindings, seen = [], set()
    for owner in face_owners:
        key = (owner['face'], owner['side'])
        if (not isinstance(owner['face'], int) or owner['face'] < 0
                or owner['side'] not in ('front', 'back') or key in seen):
            raise ValueError('Unique nonnegative face and front/back side required')
        seen.add(key)
        row = dict(face=owner['face'], side=owner['side'], part=owner['part'],
                   status='unknown', sourceId=None, samples=[])
        source_id = owner.get('sourceId')
        if source_id is not None:
            source = sources[source_id]
            uv = np.asarray(owner['uv'], dtype=float)
            if uv.ndim != 2 or uv.shape[1] != 2 or not len(uv) or not np.isfinite(uv).all():
                raise ValueError('Finite nonempty Nx2 source pixel UV required')
            xy = np.floor(uv + .5).astype(np.int64)
            height, width = source['rgba'].shape[:2]
            inside = ((xy[:, 0] >= 0) & (xy[:, 0] < width)
                      & (xy[:, 1] >= 0) & (xy[:, 1] < height))
            known = np.zeros(len(uv), dtype=bool)
            domain = domains.get((owner['part'], source_id, owner['side']))
            if domain is not None:
                known[inside] = domain[xy[inside, 1], xy[inside, 0]]
            colors = np.zeros((len(uv), 4), dtype=np.uint8)
            colors[inside] = source['rgba'][xy[inside, 1], xy[inside, 0]]
            if 'sourceRgba' in owner and not np.array_equal(np.asarray(owner['sourceRgba']), colors):
                raise ValueError('Supplied source RGBA changed')
            kind = 'generated' if source['hasGeneratedAncestor'] else 'observed'
            row.update(sourceId=source_id, sourceSha256=source['sha256'],
                       status=kind if np.all(known) else 'unknown',
                       samples=[dict(uv=point.tolist(), status=kind if valid else 'unknown',
                                     rgba=color.tolist() if valid else None)
                                for point, valid, color in zip(uv, known, colors)])
        bindings.append(row)
    return dict(schema='petgen-material-binding-v1', restFingerprint=rest_fingerprint,
                uvFingerprint=uv_fingerprint, bindings=bindings,
                sources=[{key: value for key, value in source.items() if key != 'rgba'}
                         for source in sources.values()],
                complete=all(row['status'] != 'unknown' for row in bindings) and bool(bindings))
