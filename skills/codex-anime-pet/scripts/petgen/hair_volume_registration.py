"""Derive a strand binding from independent, already registered source mattes."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .hair_binding import hair_geometry_fingerprint


def _falloff(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def _nearby_body_capsules(mesh, rig, body_faces, samples, step):
    """Fit small interior proxies to sourced body surfaces within one strand span."""
    ids = np.unique(mesh['triangles'][body_faces])
    weights = rig['skin_weights'][ids]
    strongest = np.argmax(weights, axis=1)
    joints = rig['skin_joints'][ids, strongest]
    confirmed = weights[np.arange(len(ids)), strongest] >= .6
    reach = np.linalg.norm(np.ptp(samples, axis=0))
    near = cKDTree(samples)
    result = []
    for joint in np.unique(joints[confirmed]):
        points = np.unique(mesh['positions'][ids[(joints == joint) & confirmed]], axis=0)
        if len(points) < 8 or near.query(points)[0].min() >= reach:
            continue
        center = np.median(points, axis=0)
        _, extent, axes = np.linalg.svd(points - center, full_matrices=False)
        if extent[2] <= step:
            continue
        direction = axes[0]
        projected = (points - center) @ direction
        lo, hi = np.quantile(projected, [.35, .65])
        nearest = center + np.clip(projected, lo, hi)[:, None] * direction
        radius = float(np.quantile(np.linalg.norm(points - nearest, axis=1), .15))
        hair_depth = (samples - center) @ direction
        nearest_to_hair = center + np.clip(hair_depth, lo, hi)[:, None] * direction
        clearance = np.linalg.norm(samples - nearest_to_hair, axis=1).min()
        radius = min(radius, float(clearance - step))
        if radius <= step:
            continue
        endpoints = center + np.array([lo, hi])[:, None] * direction - rig['joint_rest'][joint]
        result.append(dict(joint=str(rig['joint_names'][joint]), start=endpoints[0].tolist(),
                           end=endpoints[1].tolist(), radius=radius))
    return result


def derive_hair_volume(mesh, rig, name, root_joint, owner, views, *, front_only_from=None, protected_faces=()):
    """Return an ordinary hair registration or None when the observed volume is insufficient.

    Each source view supplies a distinct original source ID, face chart index, two
    affine rows that map model XYZ to source pixel centers, and the same strand's
    source-space bool matte. Put the canonical/front photograph first.
    """
    if len(views) < 2:
        return None
    xyz, triangles = mesh['positions'], mesh['triangles']
    points, copies = np.unique(xyz, axis=0, return_inverse=True)
    corners = copies[triangles]
    original = np.zeros((len(views), len(triangles)), dtype=bool)
    evidence = np.zeros_like(original)
    normals = []
    source_ids = []
    for i, view in enumerate(views):
        mask = np.asarray(view['mask'])
        camera = np.asarray(view['projection'], dtype=float)
        if (mask.ndim != 2 or mask.dtype.kind != 'b' or camera.shape != (2, 4)
                or not np.isfinite(camera).all() or np.linalg.matrix_rank(camera[:, :3]) != 2):
            raise ValueError('Hair views require a matching binary source matte and orthographic projection')
        camera_normal = np.cross(*camera[:, :3])
        normals.append(camera_normal / np.linalg.norm(camera_normal))
        source_ids.append(view['sourceId'])
        uv = np.floor(points @ camera[:, :3].T + camera[:, 3] + .5).astype(int)
        valid = np.all((uv >= 0) & (uv < mask.shape[::-1]), axis=1)
        matches = np.zeros(len(points), dtype=bool)
        matches[valid] = mask[uv[valid, 1], uv[valid, 0]]
        evidence[i] = matches[corners].all(axis=1)
        original[i] = mesh['face_source_index'] == view['chartIndex']

    # The original paint sample and an independent camera must both see the volume.
    normals = np.asarray(normals)
    angle_disagrees = np.abs(normals @ normals.T) < np.cos(np.deg2rad(20))
    distinct = np.asarray(source_ids)[:, None] != np.asarray(source_ids)[None, :]
    independent = angle_disagrees & distinct
    linked = np.any(evidence & original, axis=0) & np.any(evidence & (independent @ evidence), axis=0)
    eligible = linked & evidence[0] & mesh['known_faces'] & (mesh['face_owners'] == owner)
    if front_only_from is not None:
        eligible[front_only_from:] = False
    eligible[list(protected_faces)] = False

    head = rig['joint_names'].tolist().index(root_joint)
    head_weights = np.sum(rig['skin_weights'] * (rig['skin_joints'] == head), axis=1)
    rigid = np.ones(len(points), dtype=bool)
    np.logical_and.at(rigid, copies, np.abs(head_weights - 1.) <= 1e-8)
    eligible &= rigid[corners].all(axis=1)
    all_faces = np.flatnonzero(eligible)
    if not len(all_faces):
        return None

    edges = corners[all_faces][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges[edges[:, 0] != edges[:, 1]].T
    lengths = np.linalg.norm(points[a] - points[b], axis=1)
    if not len(lengths):
        return None
    graph = coo_matrix((np.r_[lengths, lengths], (np.r_[a, b], np.r_[b, a])),
                       shape=(len(points), len(points))).tocsr()
    _, components = connected_components(graph, directed=False)
    face_components = components[corners[all_faces, 0]]
    labels, counts = np.unique(face_components, return_counts=True)
    for label in labels[np.argsort(-counts, kind='stable')]:
        chosen = all_faces[face_components == label]
        selected = np.zeros(len(triangles), dtype=bool)
        selected[chosen] = True
        vertices = np.unique(corners[chosen])
        boundary = np.intersect1d(vertices, corners[~selected])
        if not len(boundary) or len(np.unique(mesh['face_source_index'][chosen])) < 2:
            continue
        component_edges = components[a] == label
        step = float(np.median(lengths[component_edges]))
        weights = dijkstra(graph, indices=boundary, min_only=True, directed=False)[vertices]
        if weights.max() < step:
            continue

        samples = points[vertices]
        parent = rig['joint_parents'][head]
        if parent >= 0:
            down = rig['joint_rest'][parent] - rig['joint_rest'][head]
        else:
            down = np.mean(samples, axis=0) - rig['joint_rest'][head]
        down_length = np.linalg.norm(down)
        if down_length <= 0:
            continue
        direction = down / down_length
        height = samples @ direction
        stations = np.quantile(height, [.10, .40, .72, .95])
        if stations[-1] - stations[0] < 4. * step:
            continue
        guide = np.array([np.median(samples[np.abs(height - level) <= step], axis=0)
                          for level in stations])
        if not np.isfinite(guide).all() or np.any(np.linalg.norm(np.diff(guide, axis=0), axis=1) < step):
            continue

        # Leave the original exterior and its adjoining front/rear paint anchored.
        # The movable interior is fit to the component's measured thickness, not scene pixels.
        depth = samples @ normals[0]
        low, middle, high = np.quantile(depth, [.05, .50, .95])
        half_width = (high - low) / 4.
        depth_steps = np.abs((points[a[component_edges]] - points[b[component_edges]]) @ normals[0])
        depth_steps = depth_steps[depth_steps > step * 1e-8]
        if not len(depth_steps) or half_width <= .5 * np.median(depth_steps):
            continue
        taper = _falloff((half_width - np.abs(depth - middle)) / min(2. * step, half_width))
        weights = _falloff(weights / (2.5 * step)) * taper
        weights *= _falloff((height - stations[0]) / (stations[1] - stations[0]))

        body_faces = mesh['known_faces'] & (mesh['face_source_index'] >= 0) & (mesh['face_owners'] != owner)
        body_vertices = np.unique(corners[body_faces])
        if len(body_vertices):
            clearance = cKDTree(points[body_vertices]).query(samples)[0]
            weights *= _falloff(clearance / (2.5 * step))
        by_physical = np.zeros(len(points))
        by_physical[vertices] = weights
        influence = by_physical[copies]
        indices = np.flatnonzero(influence > 0)
        if not len(indices):
            continue
        capsules = _nearby_body_capsules(mesh, rig, body_faces, samples, step)
        return dict(schema='petgen-hair-strands-v1', geometryFingerprint=hair_geometry_fingerprint(mesh),
                    strands=[dict(name=name, rootJoint=root_joint, owner=owner, guide=guide.tolist(),
                                  sourceFaces=chosen.tolist(),
                                  vertexInfluences=np.column_stack([indices, influence[indices]]).tolist(),
                                  capsules=capsules)])
    return None
