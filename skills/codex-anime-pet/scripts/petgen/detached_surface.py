"""Reconstruct the body surface left open when registered limbs are detached."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .triangle_topology import audit_triangle_topology
from .mesh import load_npz, save_npz


def save_closed_model(model_path, reference_path, owners, output):
    output = Path(output).resolve()
    if output.suffix.lower() != '.npz' or output.exists():
        raise ValueError('Choose a new .npz output for the restored body')
    model, header = load_npz(model_path)
    reference, _ = load_npz(reference_path)
    required = {'binding_triangles', 'binding_positions', 'binding_vertex_owners', 'shared_grid_ids',
                'skin_joints', 'skin_weights', 'joint_names', 'texture', 'face_owners', 'positions',
                'triangles', 'uv', 'known_faces'}
    if not required.issubset(model) or not {'binding_positions', 'binding_triangles', 'face_owners', 'texture'}.issubset(reference):
        raise ValueError('Closing detached limbs requires registered body geometry and a rig')
    if not np.array_equal(reference['texture'], model['texture']) or not set(owners) <= set(reference['face_owners']):
        raise ValueError('Select removed owners from the matching canonical texture and reference model')
    closed, report = close_detached_surface(model, reference, owners)
    header.update(hiddenGeometry='inferred-from-retained-body-boundary', completeModelPassed=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / 'closed.npz'
        saved = save_npz(staged, closed, metadata=header)
        # An exclusive link exposes the finished archive without replacing an existing output.
        output.hardlink_to(staged)
    return dict(output=str(output), modelFingerprint=saved['fingerprint'], **report)


def _physical_faces(model):
    """Return binding vertex IDs in actual render face and corner order."""
    points = model['binding_positions']
    faces = model['binding_triangles']
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu'
            or faces.shape != (len(model['face_owners']), 3)
            or faces.size and (faces.min() < 0 or faces.max() >= len(points))):
        raise ValueError('Detached body needs valid binding vertices and one owner for each surface face')
    if not {'positions', 'triangles', 'shared_grid_ids'} & model.keys():
        return faces
    if not {'positions', 'triangles', 'shared_grid_ids'} <= model.keys():
        raise ValueError('Detached body needs render positions, triangles and shared vertex IDs together')
    render, shared, positions = (model[key] for key in ('triangles', 'shared_grid_ids', 'positions'))
    if (render.shape != faces.shape or render.dtype.kind not in 'iu'
            or shared.shape != (len(positions),) or shared.dtype.kind not in 'iu'
            or np.any((shared < 0) | (shared >= len(points)))
            or np.any((render < 0) | (render >= len(shared)))):
        raise ValueError('Detached body render corners cannot be mapped to valid binding vertices')
    physical = shared[render]
    if not np.array_equal(positions[render], points[physical]):
        raise ValueError('Detached body render corners disagree with their shared rest positions')

    def inventory(rows):
        keys = np.sort(rows, axis=1)
        return keys[np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))]

    if not np.array_equal(inventory(physical), inventory(faces)):
        raise ValueError('Detached body render and binding topology disagree on which faces exist')
    return physical


def _match_retained_faces(mesh, reference, mesh_faces, retained, cut_faces):
    """Match unchanged surface triangles before using skin values from their corners."""
    def oriented_keys(faces):
        start = np.argmin(faces, axis=1)
        corners = (start[:, None] + np.arange(3)) % 3
        return map(tuple, np.take_along_axis(faces, corners, axis=1))

    by_face = {key: row for row, key in enumerate(oriented_keys(mesh_faces))}
    if len(by_face) != len(mesh_faces):
        raise ValueError('Detached body has ambiguous duplicate render faces')
    rest = reference['binding_positions']
    target = mesh['binding_positions']
    retained_ids = np.unique(retained)
    required = np.unique(np.concatenate((retained, cut_faces)))
    mapping = np.arange(len(rest))
    if required[-1] < len(target) and np.array_equal(rest[retained_ids], target[retained_ids]):
        matched = [by_face.get(key) for key in oriented_keys(retained)]
        if None not in matched:
            return mapping, np.asarray(matched)

    # Reindexed archives can still identify the same physical corner if its
    # 3D rest coordinate occurs exactly once in each relevant vertex space.
    _, ids = np.unique(np.concatenate((rest[required], target)), axis=0, return_inverse=True)
    source_ids, target_ids = ids[:len(required)], ids[len(required):]
    if len(np.unique(source_ids)) != len(required) or np.any(np.bincount(target_ids, minlength=ids.max()+1)[source_ids] != 1):
        raise ValueError('Detached body cannot uniquely match reference vertices at the same rest coordinates')
    lookup = np.full(ids.max()+1, -1, dtype=np.intp)
    lookup[target_ids] = np.arange(len(target))
    mapping[required] = lookup[source_ids]
    matched = [by_face.get(key) for key in oriented_keys(mapping[retained])]
    if None in matched:
        raise ValueError('Detached body retained faces differ from the reference or reverse its winding')
    return mapping, np.asarray(matched)


def close_detached_surface(mesh, reference, detached_owners):
    """Continue retained body material and skin across cuts using the original connectivity."""
    reference_faces = _physical_faces(reference)
    mesh_faces = _physical_faces(mesh)
    cut = np.isin(reference['face_owners'], detached_owners)
    retained, faces = reference_faces[~cut], reference_faces[cut]
    if not len(faces) or not len(retained):
        raise ValueError('The reference must have both retained body faces and detached owners')
    mapping, matched = _match_retained_faces(mesh, reference, mesh_faces, retained, faces)
    reference_ids = np.unique(reference_faces)
    rest = mesh['binding_positions'].copy()
    rest[mapping[reference_ids]] = reference['binding_positions'][reference_ids]
    retained, faces = mapping[retained], mapping[faces]
    retained_ids = np.unique(retained)
    vertices = np.unique(faces)
    boundary = np.intersect1d(vertices, retained_ids)
    if not len(boundary):
        raise ValueError('The selected limb owners have no boundary on the retained body')
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    endpoints = np.searchsorted(vertices, edges)
    lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    weights = 1 / np.maximum(lengths, 1e-8)
    endpoints = np.concatenate((endpoints, endpoints[:, ::-1]))
    graph = coo_matrix((np.tile(weights, 2), endpoints.T), shape=(len(vertices), len(vertices))).tocsr()
    _, components = connected_components(graph, directed=False)
    anchors = np.searchsorted(vertices, boundary)
    attached = np.isin(components, components[anchors])
    faces = faces[attached[np.searchsorted(vertices, faces[:, 0])]]
    inner = np.flatnonzero(attached & ~np.isin(vertices, boundary))
    outside = np.ones(len(mesh_faces), dtype=bool)
    outside[matched] = False
    if np.intersect1d(vertices[inner], mesh_faces[outside]).size:
        raise ValueError('Detached limb shells must have independent interior binding vertices')
    local_faces = np.searchsorted(vertices, faces)

    # Seed each shared boundary vertex from its retained corners. The removed
    # arm or leg no longer contributes any skin weight or semantic ownership.
    retained_corners = mesh_faces[matched].ravel()
    on_edge = np.isin(retained_corners, boundary)
    draw_indices = mesh['triangles'][matched].ravel()[on_edge]
    boundary_ids = np.searchsorted(boundary, retained_corners[on_edge])
    num_joints = len(mesh['joint_names'])
    owners = np.unique(mesh['face_owners'][matched])
    corner_owners = np.repeat(mesh['face_owners'][matched], 3)[on_edge]
    owner_votes = np.zeros((len(boundary), len(owners)))
    np.add.at(owner_votes, (boundary_ids, np.searchsorted(owners, corner_owners)), 1)
    skin = np.zeros((len(boundary), num_joints))
    joint_slots = mesh['skin_joints'].shape[1]
    for slot in range(joint_slots):
        np.add.at(skin, (boundary_ids, mesh['skin_joints'][draw_indices, slot]),
                  mesh['skin_weights'][draw_indices, slot])
    counts = np.bincount(boundary_ids)[:, None]
    values = np.zeros((len(vertices), 3 + num_joints + len(owners)))
    values[anchors] = np.column_stack((rest[boundary], skin / counts, owner_votes / counts))
    if len(inner):
        laplacian = diags(np.asarray(graph.sum(axis=1)).ravel()) - graph
        values[inner] = spsolve(laplacian[inner][:, inner].tocsc(),
                                -laplacian[inner][:, anchors] @ values[anchors])
    positions = values[:, :3]
    points = positions[local_faces]
    areas = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    if not np.all(areas > 1e-10):
        raise ValueError('The body boundary does not support a nondegenerate harmonic patch')
    skin = values[:, 3:3 + num_joints]
    joints = np.argsort(-skin, axis=1, kind='stable')[:, :joint_slots]
    weights = np.take_along_axis(skin, joints, axis=1).clip(0, 1)
    weights[attached] /= weights[attached].sum(axis=1, keepdims=True)
    votes = values[:, 3 + num_joints:]
    face_owners = owners[np.argmax(votes[local_faces].sum(axis=1), axis=1)]

    # Register an inferred colour from the nearest retained same-owner corner.
    # Authored angular paint supplies the design on the reconstructed surface.
    face_uv = np.empty((len(faces), 3, 2))
    for owner in np.unique(face_owners):
        donors = draw_indices[corner_owners == owner]
        belongs = face_owners == owner
        tree = cKDTree(mesh['positions'][donors])
        _, nearest = tree.query(points[belongs].mean(axis=1))
        face_uv[belongs] = mesh['uv'][donors[nearest], None, :]

    draw = local_faces.ravel()
    start = len(mesh['positions'])
    xy = positions[draw, :2]
    height, width = mesh['texture'].shape[:2]
    unknown = np.zeros(len(faces), dtype=bool)
    available = np.ones(len(faces), dtype=bool)
    back_available = unknown if 'back_material_atlas' in mesh else available
    extra = dict(positions=positions[draw], triangles=np.arange(start, start + len(draw)).reshape(-1, 3),
                 source_uv=xy, uv=face_uv.reshape(-1, 2), vertex_owners=np.repeat(face_owners, 3),
                 face_owners=face_owners, known_faces=unknown, semantic_known_faces=unknown,
                 inferred_material_available=available, face_source_index=np.full(len(faces), -1),
                 binding_triangles=faces, shared_grid_ids=faces.ravel(), featureUV=(xy + .5) / [width, height],
                 feature_front_faces=unknown, skin_joints=joints[draw], skin_weights=weights[draw],
                 back_face_uv=face_uv, back_known_faces=unknown, inferred_back_material_available=back_available)
    result = dict(mesh, binding_triangles=mesh_faces.astype(mesh['binding_triangles'].dtype, copy=False))
    for name, data in extra.items():
        if name in mesh:
            result[name] = np.concatenate((result[name], data.astype(mesh[name].dtype)))
    result['binding_positions'] = mesh['binding_positions'].copy()
    result['binding_positions'][vertices[inner]] = positions[inner]
    result['binding_vertex_owners'] = mesh['binding_vertex_owners'].copy()
    result['binding_vertex_owners'][vertices[inner]] = owners[np.argmax(votes[inner], axis=1)]
    topology = audit_triangle_topology(result['binding_triangles'], len(result['binding_positions']))
    if not topology['closed'] or not topology['surfaceManifold'] or not topology['windingConsistent']:
        raise ValueError('Reference connectivity could not close the detached body as an oriented manifold')
    return result, dict(addedFaces=len(faces), boundaryVertices=len(boundary), interiorVertices=len(inner),
                        boundaryEdges=topology['boundaryEdgeCount'], minimumDoubleArea=float(areas.min()))
