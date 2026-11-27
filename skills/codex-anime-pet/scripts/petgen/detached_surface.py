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


def close_detached_surface(mesh, reference, detached_owners):
    """Continue retained body material and skin across cuts using the original connectivity."""
    reference_faces = reference['binding_triangles']
    cut = np.isin(reference['face_owners'], detached_owners)
    retained, faces = reference_faces[~cut], reference_faces[cut]
    if not len(faces) or not np.array_equal(mesh['binding_triangles'][:len(retained)], retained):
        raise ValueError('The retained body must match the face order in the uncut reference')
    rest = reference['binding_positions']
    retained_ids = np.unique(retained)
    if not np.array_equal(mesh['binding_positions'][retained_ids], rest[retained_ids]):
        raise ValueError('The two models must share the retained rest surface')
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
    if np.intersect1d(vertices[inner], mesh['binding_triangles'][len(retained):]).size:
        raise ValueError('Detached limb shells must have independent interior binding vertices')
    local_faces = np.searchsorted(vertices, faces)

    # Seed each shared boundary vertex from its retained corners. The removed
    # arm or leg no longer contributes any skin weight or semantic ownership.
    retained_corners = retained.ravel()
    on_edge = np.isin(retained_corners, boundary)
    draw_indices = mesh['triangles'][:len(retained)].ravel()[on_edge]
    boundary_ids = np.searchsorted(boundary, retained_corners[on_edge])
    num_joints = len(mesh['joint_names'])
    owners = np.unique(mesh['face_owners'][:len(retained)])
    corner_owners = np.repeat(mesh['face_owners'][:len(retained)], 3)[on_edge]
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
    extra = dict(positions=positions[draw], triangles=np.arange(start, start + len(draw)).reshape(-1, 3),
                 source_uv=xy, uv=face_uv.reshape(-1, 2), vertex_owners=np.repeat(face_owners, 3),
                 face_owners=face_owners, known_faces=unknown, semantic_known_faces=unknown,
                 inferred_material_available=available, face_source_index=np.full(len(faces), -1),
                 binding_triangles=faces, shared_grid_ids=faces.ravel(), featureUV=(xy + .5) / [width, height],
                 feature_front_faces=unknown, skin_joints=joints[draw], skin_weights=weights[draw],
                 back_face_uv=face_uv, back_known_faces=unknown, inferred_back_material_available=available)
    result = dict(mesh)
    for name, data in extra.items():
        if name in mesh:
            result[name] = np.concatenate((mesh[name], data.astype(mesh[name].dtype)))
    result['binding_positions'] = mesh['binding_positions'].copy()
    result['binding_positions'][vertices[inner]] = positions[inner]
    result['binding_vertex_owners'] = mesh['binding_vertex_owners'].copy()
    result['binding_vertex_owners'][vertices[inner]] = owners[np.argmax(votes[inner], axis=1)]
    topology = audit_triangle_topology(result['binding_triangles'], len(result['binding_positions']))
    if not topology['closed'] or not topology['surfaceManifold'] or not topology['windingConsistent']:
        raise ValueError('Reference connectivity could not close the detached body as an oriented manifold')
    return result, dict(addedFaces=len(faces), boundaryVertices=len(boundary), interiorVertices=len(inner),
                        boundaryEdges=topology['boundaryEdgeCount'], minimumDoubleArea=float(areas.min()))
