"""Sparse owner rectangles with conforming half-texel boundaries and fixed UV.

Source alpha/color remain the texture. Front depth interpolation is approximate;
this is a new mesh identity, not an equivalent deformation of the pixel mesh.
"""
from collections import defaultdict

import numpy as np


def build_compact_mesh(rgba, owner_mask, *, depth_scale=0.035, max_cell_size=16,
                       refinement_mask=None, observed_material_mask=None):
    """Merge opaque-support runs into owner-uniform bounded rectangles.

    Every rectangle incorporates all neighboring edge breakpoints before a
    center fan is built. There are no faces over transparent texels and no
    T junctions within an owner. Owner boundaries duplicate the shared grid IDs.
    max_cell_size bounds the geometric interpolation approximation in pixels.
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
    if not isinstance(max_cell_size, int) or max_cell_size < 1:
        raise ValueError('Positive integer max_cell_size required')
    h, w = owners.shape
    material = owners > 0 if observed_material_mask is None else np.asarray(observed_material_mask)
    if material.shape != owners.shape or material.dtype != np.bool_:
        raise ValueError('Source-sized boolean observed material mask required')
    refine = np.zeros((h, w), bool) if refinement_mask is None else np.asarray(refinement_mask, bool)
    if refine.shape != (h, w):
        raise ValueError('Source-sized refinement mask required')
    support = pixels[:, :, 3] > 0
    if not support.any():
        raise ValueError('Source has no visible alpha support')
    rectangles = []
    active = {}
    for y in range(h):
        row = np.where(support[y], owners[y].astype(np.int64), -1)
        cuts = np.r_[0, np.flatnonzero((row[1:] != row[:-1]) | (refine[y, 1:] != refine[y, :-1])
                                       | (material[y, 1:] != material[y, :-1]))+1, w]
        current = {}
        for left, right in zip(cuts[:-1], cuts[1:]):
            owner = int(row[left])
            if owner < 0:
                continue
            cell_size = 1 if refine[y, left] else max_cell_size
            for x0 in range(int(left), int(right), cell_size):
                x1 = min(x0+cell_size, int(right))
                key = (owner, x0, x1, cell_size, bool(material[y, x0]))
                if key in active and y-rectangles[active[key]][2] < cell_size:
                    index = active[key]
                    rectangles[index][4] = y+1
                else:
                    index = len(rectangles)
                    rectangles.append([owner, x0, y, x1, y+1])
                current[key] = index
        active = current
    horizontal, vertical = defaultdict(set), defaultdict(set)
    for _, x0, y0, x1, y1 in rectangles:
        for y in (y0, y1):
            horizontal[y].update((x0, x1))
        for x in (x0, x1):
            vertical[x].update((y0, y1))
    horizontal = {key: np.array(sorted(value)) for key, value in horizontal.items()}
    vertical = {key: np.array(sorted(value)) for key, value in vertical.items()}
    ids, coordinates, vertex_owners, faces, face_owners, face_cells, face_material = {}, [], [], [], [], [], []
    for owner, x0, y0, x1, y1 in rectangles:
        top = horizontal[y0]; bottom = horizontal[y1]
        left = vertical[x0]; right = vertical[x1]
        boundary = ([(int(x), y0) for x in top[(top >= x0) & (top < x1)]]
                    + [(x1, int(y)) for y in right[(right >= y0) & (right < y1)]]
                    + [(int(x), y1) for x in bottom[(bottom > x0) & (bottom <= x1)][::-1]]
                    + [(x0, int(y)) for y in left[(left > y0) & (left <= y1)][::-1]])
        loop = []
        for x, y in boundary:
            key = (owner, x, y)
            if key not in ids:
                ids[key] = len(coordinates)
                coordinates.append((x, y)); vertex_owners.append(owner)
            loop.append(ids[key])
        if x1-x0 == 1 and y1-y0 == 1:
            local_faces = [(loop[0], loop[1], loop[2]), (loop[0], loop[2], loop[3])]
        else:
            center = len(coordinates)
            coordinates.append(((x0+x1)/2, (y0+y1)/2)); vertex_owners.append(owner)
            local_faces = [(center, a, b) for a, b in zip(loop, loop[1:]+loop[:1])]
        faces.extend(local_faces)
        face_owners.extend([owner]*len(local_faces))
        face_material.extend([bool(material[y0, x0])]*len(local_faces))
        face_cells.extend([(x0, y0, x1, y1)]*len(local_faces))
    grid = np.asarray(coordinates, float)
    source_uv = grid-0.5
    x = (source_uv[:, 0]-(w-1)/2)/(w*0.52)
    z = min(w, h)*depth_scale*np.sqrt(np.maximum(0., 1.-x*x))
    return dict(positions=np.c_[source_uv, z], triangles=np.asarray(faces, np.int32),
                uv=grid/[w, h], source_uv=source_uv,
                vertex_owners=np.asarray(vertex_owners, np.int32),
                face_owners=np.asarray(face_owners, np.int32),
                known_faces=np.asarray(face_material, bool),
                semantic_known_faces=np.asarray(face_owners)>0,
                material_known_faces=np.asarray(face_material, bool), texture=pixels.copy(),
                face_cells=np.asarray(face_cells, np.int32))


def refine_compact_mesh(rgba, owner_mask, evaluate_face_errors, *, target_error,
                        max_cell_size=16, depth_scale=0.035, max_passes=4,
                        observed_material_mask=None):
    """Refine high-error cells to pixel topology using caller's actual pose audit.

    evaluate_face_errors(mesh) returns one nonnegative error per triangle,
    aggregated across the real fixed-rig poses being compared with pixel-DQ.
    The caller defines error units/measurement. No smoothing or hidden relaxed
    threshold occurs. Report retains an unmet target after a bounded run.
    """
    if not np.isfinite(target_error) or target_error < 0 or max_passes < 1:
        raise ValueError('Nonnegative finite target_error and positive max_passes required')
    refine = np.zeros(np.asarray(rgba).shape[:2], bool)
    history = []
    for iteration in range(max_passes):
        mesh = build_compact_mesh(rgba, owner_mask, depth_scale=depth_scale,
                                  max_cell_size=max_cell_size, refinement_mask=refine,
                                  observed_material_mask=observed_material_mask)
        errors = np.asarray(evaluate_face_errors(mesh), float)
        if errors.shape != (len(mesh['triangles']),) or not np.isfinite(errors).all() or np.any(errors < 0):
            raise ValueError('Evaluator must return finite nonnegative per-face errors')
        maximum = float(errors.max())
        history.append(dict(passIndex=iteration, vertices=len(mesh['positions']), maximumError=maximum))
        if maximum <= target_error:
            break
        previous = refine.copy()
        for x0, y0, x1, y1 in mesh['face_cells'][errors > target_error]:
            refine[y0:y1, x0:x1] = True
        if np.array_equal(previous, refine):
            break
    return mesh, dict(history=history, targetError=float(target_error),
                      targetMet=maximum <= target_error, measurement='caller-supplied actual pose face errors')
