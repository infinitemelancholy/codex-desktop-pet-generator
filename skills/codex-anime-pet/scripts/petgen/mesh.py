"""Source-faithful front support mesh. Hidden/back surfaces remain unknown."""
import hashlib
import json
from pathlib import Path

import numpy as np


def fingerprint(arrays):
    """Stable identity including names, dtypes, shapes and array bytes."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def compact_surface_vertices(arrays, *, vertex_fields, vertex_index_fields=()):
    """Remove vertices with no incident surface after explicit seam welding.

    This operates on an already validated indexed surface. Triangle order,
    every material face, and every triangle-corner position stay exact.
    Index tables such as a source-part remap retain -1 for removed points.
    """
    used, inverse = np.unique(arrays['triangles'], return_inverse=True)
    remap = np.full(len(arrays['positions']), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    compact = dict(arrays, triangles=inverse.reshape(arrays['triangles'].shape))
    compact.update({key: arrays[key][used] for key in vertex_fields})
    for key in vertex_index_fields:
        ids = arrays[key]
        compact[key] = np.where(ids >= 0, remap[ids], -1)
    return compact, remap


def build_mesh(rgba, owner_mask, *, depth_scale=0.035, observed_material_mask=None):
    """Build shared pixel-edge vertices, split at semantic owner boundaries.

    Positions/source_uv use source pixels, x-right/y-down/z-toward-camera.
    uv is normalized source_uv+0.5 divided by image width/height. Owner zero
    means unresolved semantics. Explicit observed_material_mask independently
    registers supplied front paint; None retains the historical owner>0 rule.
    No face spans a transparent texel, including interior holes.
    Depth is a declared smooth front prior, not recovered anatomy.
    """
    pixels = np.asarray(rgba)
    owners = np.asarray(owner_mask)
    if pixels.ndim != 3 or pixels.shape[2] != 4 or pixels.dtype != np.uint8:
        raise ValueError('RGBA uint8 image required')
    if (owners.shape != pixels.shape[:2] or not np.issubdtype(owners.dtype, np.integer)
            or np.any(owners < 0) or np.any(owners > np.iinfo(np.int32).max)):
        raise ValueError('Source-sized nonnegative integer owner mask required')
    if not np.isfinite(depth_scale) or depth_scale < 0:
        raise ValueError('Finite nonnegative depth_scale required')
    height, width = owners.shape
    material = owners > 0 if observed_material_mask is None else np.asarray(observed_material_mask)
    if material.shape != owners.shape or material.dtype != np.bool_:
        raise ValueError('Source-sized boolean observed material mask required')
    rows, cols = np.where(pixels[:, :, 3] > 0)
    if not len(rows):
        raise ValueError('Source has no visible alpha support')
    corners = np.stack([rows*(width+1)+cols, rows*(width+1)+cols+1,
                        (rows+1)*(width+1)+cols+1, (rows+1)*(width+1)+cols], axis=1)
    keys = np.c_[np.repeat(owners[rows, cols], 4), corners.ravel()]
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    quads = inverse.reshape(-1, 4)
    source_uv = np.c_[unique[:, 1] % (width+1)-0.5,
                      unique[:, 1] // (width+1)-0.5].astype(np.float64)
    x = (source_uv[:, 0]-(width-1)/2)/(width*0.52)
    z = min(width, height)*depth_scale*np.sqrt(np.maximum(0., 1.-x*x))
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(np.int32)
    face_owners = np.tile(owners[rows, cols], 2).astype(np.int32)
    material_known = np.tile(material[rows, cols], 2)
    return dict(positions=np.c_[source_uv, z], triangles=triangles,
                uv=(source_uv+0.5)/[width, height], source_uv=source_uv,
                vertex_owners=unique[:, 0].astype(np.int32), face_owners=face_owners,
                known_faces=material_known, semantic_known_faces=face_owners > 0,
                material_known_faces=material_known.copy(), texture=pixels.copy(),
                shared_grid_ids=unique[:, 1].astype(np.int64))


def save_npz(path, arrays, *, metadata=None):
    """Save numeric arrays and JSON metadata without pickle-dependent objects."""
    payload = {key: np.asarray(value) for key, value in arrays.items()}
    if any(value.dtype.hasobject for value in payload.values()):
        raise ValueError('Object arrays are not supported')
    header = dict(metadata or {})
    header.setdefault('geometryKind', 'owner-split-pixel-support-front')
    if 'compact' in header['geometryKind']:
        header['geometryInterpolationApproximate'] = True
    else:
        header.setdefault('geometryInterpolationApproximate', False)
    header.setdefault('hiddenGeometry', 'unknown-unsupplied')
    header.setdefault('backMaterial', 'unknown-unsupplied')
    header.setdefault('completeModelPassed', False)
    header['fingerprint'] = fingerprint(payload)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **payload, metadata_json=np.array(json.dumps(header, sort_keys=True)))
    return header


def load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata_json']))
        arrays = {key: saved[key].copy() for key in saved.files if key != 'metadata_json'}
    if fingerprint(arrays) != metadata['fingerprint']:
        raise ValueError('Mesh/rig artifact fingerprint mismatch')
    return arrays, metadata
