"""Find registered front surfaces that can occlude a depth-overridden limb."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .surfaces import _owned_chart_footprints
from .windows_paths import is_file, makedirs, open_path, read_text


def freeze_contact_layer(descriptor, descriptor_path, owner_path, source, rgba, owners, target):
    """Keep the independent strand segmentation with the recipe that consumed it."""
    entry = descriptor.get('frontContactLayer')
    if entry is None:
        owner_path = Path(owner_path)
        generated = owner_path.with_name(owner_path.stem + '-contact-layers.npz')
        report_path = owner_path.with_suffix('.json')
        if not is_file(generated) or not is_file(report_path):
            return None
        report = json.loads(read_text(report_path))
        if report.get('schema') != 'petgen-owner-proposal-v1' or 'frontContactLayer' not in report:
            return None
        entry = report['frontContactLayer']
        base = report_path.parent
    else:
        base = Path(descriptor_path).parent
    if (not isinstance(entry, dict) or entry.get('sourceSha256') != source['sha256']
            or not isinstance(entry.get('maskPath'), str) or not entry['maskPath']):
        raise ValueError('Contact layer requires the original front image and its strand mask')
    with open_path(base / entry['maskPath'], 'rb') as stream:
        contents = stream.read()
    if hashlib.sha256(contents).hexdigest() != entry.get('maskSha256'):
        raise ValueError('Contact layer mask differs from its registered hash')
    hair = [part['owner'] for part in descriptor['parts'] if part['kind'] == 'hair']
    with np.load(io.BytesIO(contents), allow_pickle=False) as archive:
        labels, masks = archive['owners'], archive['masks']
    if (labels.ndim != 1 or labels.dtype.kind not in 'iu' or not np.isin(labels, hair).all()
            or masks.dtype != np.bool_ or masks.shape != (len(labels), *rgba.shape[:2])
            or owners.shape != rgba.shape[:2]):
        raise ValueError('Contact layers require source-sized strand masks and matching hair owners')
    layers = list(zip(labels.tolist(), masks, strict=True))
    for owner, mask in layers:
        if np.any((owners[mask] != owner) | (rgba[..., 3][mask] == 0)):
            raise ValueError('Contact strands must lie inside their visible front part')
    frozen_name = 'contact-layers.npz'
    makedirs(target / 'recipe', exist_ok=True)
    with open_path(target / 'recipe' / frozen_name, 'wb') as stream:
        stream.write(contents)
    descriptor['frontContactLayer'] = dict(sourceSha256=source['sha256'], maskPath=frozen_name,
                                           maskSha256=entry['maskSha256'])
    return layers


def contact_depth_faces(mesh, parts, owners, source, base_range, *, layers=None):
    """Select opaque source strands whose complete texture footprint is registered."""
    hair_owners = {part['owner'] for part in parts if part['kind'] == 'hair'}
    if not layers or not hair_owners or 'face_source_index' not in mesh or owners.shape != source.shape[:2]:
        return []
    triangles = mesh['triangles']
    start, stop = base_range
    faces = np.arange(start, stop)
    faces = faces[mesh['known_faces'][faces] & mesh['semantic_known_faces'][faces]
                  & (mesh['face_source_index'][faces] >= 0)
                  & np.isin(mesh['face_owners'][faces], list(hair_owners))]
    if not len(faces):
        return []

    atlas = mesh.get('material_atlas', mesh['texture'])
    atlas_size = np.array(atlas.shape[1::-1])
    size = np.array(source.shape[1::-1])
    original = mesh['source_uv'][triangles[faces]]
    actual = mesh['uv'][triangles[faces]] * atlas_size - .5
    offset = np.rint((actual - original).mean(axis=1)).astype(int)
    # A source picture may occupy a later slot in a multiview atlas.
    tolerance = 4 * np.finfo(np.float32).eps * max(atlas_size)
    translated = (np.abs(actual - original - offset[:, None]) <= tolerance).all(axis=(1, 2))
    inside = ((np.floor(original.min(axis=1)) >= 0)
              & (np.ceil(original.max(axis=1)) < size)
              & (offset >= 0) & (offset + size <= atlas_size)).all(axis=1)
    selected = np.flatnonzero(translated & inside)
    accepted = set()
    for xy in np.unique(offset[selected], axis=0):
        x, y = xy
        tile = atlas[y:y + size[1], x:x + size[0]]
        # Atlas padding can add color or alpha outside a chart. Only the
        # texels contributing to this triangle must match the source.
        matches = (tile == source).all(axis=2) & (source[..., 3] >= 252)
        at_offset = selected[(offset[selected] == xy).all(axis=1)]
        for owner, strand in layers:
            rows = at_offset[mesh['face_owners'][faces[at_offset]] == owner]
            if len(rows):
                material = matches & strand & (owners == owner)
                accepted.update(faces[rows[_owned_chart_footprints(original[rows], material)]].tolist())
    return sorted(accepted)
