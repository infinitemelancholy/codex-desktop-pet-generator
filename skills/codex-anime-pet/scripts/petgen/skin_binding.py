"""Rebind isolated anchors contradicted by registered canonical ownership."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _distance_to_segments(points, starts, ends):
    nearest = np.full(len(points), np.inf)
    for start, end in zip(starts, ends):
        delta = end - start
        length_squared = delta @ delta
        fraction = (np.clip((points - start) @ delta / length_squared, 0, 1)
                    if length_squared else np.zeros(len(points)))
        nearest = np.minimum(nearest, np.linalg.norm(points - start - fraction[:, None] * delta, axis=1))
    return nearest


def _contradicted_anchors(projected, owners, graph, components, rig, joints, front_owners, support_radius):
    x, y = np.floor(projected + .5).astype(np.intp).T
    height, width = front_owners.shape
    inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
    front_supported = np.zeros(len(owners), dtype=bool)
    front_supported[inside] = (owners[inside] > 0) & (owners[inside] == front_owners[y[inside], x[inside]])
    ends = rig['joint_rest'][:, :2]
    parents = rig['joint_parents']
    starts = ends[np.where(parents >= 0, parents, np.arange(len(parents)))]
    contradicted = np.zeros(len(owners), dtype=bool)
    for owner in np.unique(owners[owners > 0]):
        eligible = np.array([joint.get('owners') is None or owner in joint['owners'] for joint in joints])
        if eligible.all() or not eligible.any():
            continue
        vertices = np.flatnonzero(owners == owner)
        count, islands = connected_components(graph[vertices][:, vertices], directed=False)
        pixels = np.argwhere(front_owners == owner)[:, ::-1]
        if count < 2 or not len(pixels):
            continue
        distance = cKDTree(pixels).query(projected[vertices])[0]
        supported = np.unique(islands[distance <= support_radius])
        if not len(supported) or len(supported) == count:
            continue

        # A real occluded part can project outside its mask. Require its
        # whole island to also lie beyond the bone's observed working radius.
        remote = ~np.isin(islands, supported)
        bound = _distance_to_segments(pixels, starts[eligible], ends[eligible]).max() + support_radius
        within_bound = _distance_to_segments(projected[vertices[remote]], starts[eligible], ends[eligible]) <= bound
        protected = islands[remote][within_bound]
        rejected = vertices[remote & ~np.isin(islands, protected)]

        # An independent object has no evidenced alternative anchor.
        competing = np.unique(components[front_supported & (owners != owner)])
        contradicted[rejected] = np.isin(components[rejected], competing)
    return contradicted


def local_owner_correction(mesh, rig, joints, front_owners):
    """Use source-supported neighboring owners for anatomically separate islands."""
    positions, faces, owners = (mesh[k] for k in ('positions', 'triangles', 'vertex_owners'))
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    first, second = np.unique(edges, axis=0).T
    length = np.linalg.norm(positions[first] - positions[second], axis=1)
    used = length > 0
    if not used.any():
        return owners
    first, second, length = first[used], second[used], length[used]
    graph = coo_matrix((np.tile(length, 2), (np.r_[first, second], np.r_[second, first])),
                       shape=(len(owners), len(owners))).tocsr()
    _, components = connected_components(graph, directed=False)
    contradicted = _contradicted_anchors(positions[:, :2], owners, graph, components,
                                         rig, joints, front_owners, 2 * np.median(length))
    if not contradicted.any():
        return owners

    anchored = np.flatnonzero(contradicted)
    pixels = np.argwhere(front_owners > 0)[:, ::-1]
    distance, nearest = cKDTree(pixels).query(positions[anchored, :2])
    x, y = pixels[nearest].T
    alternatives = front_owners[y, x]
    spacing = np.median(length)
    linked = [
        ((owners[graph[index].indices] == owner) & (graph[index].data <= 2 * spacing)).any()
        for index, owner in zip(anchored, alternatives)
    ]
    supported = (distance <= spacing) & linked & (alternatives != owners[anchored])
    corrected = owners.copy()

    # A close joint or a partially occluded part can share a projected
    # boundary. Continue weights only between disjoint observed regions,
    # and require a single competing owner on the entire isolated island.
    for owner in np.unique(owners[anchored]):
        rows = np.flatnonzero(owners[anchored] == owner)
        vertices = anchored[rows]
        _, islands = connected_components(graph[vertices][:, vertices], directed=False)
        owner_pixels = pixels[front_owners[pixels[:, 1], pixels[:, 0]] == owner]
        owner_low, owner_high = owner_pixels.min(axis=0), owner_pixels.max(axis=0)
        for island in np.unique(islands[supported[rows]]):
            members = rows[islands == island]
            candidates = np.unique(alternatives[members[supported[members]]])
            if len(candidates) != 1:
                continue
            replacement = candidates[0]
            neighbor_pixels = pixels[front_owners[pixels[:, 1], pixels[:, 0]] == replacement]
            low, high = neighbor_pixels.min(axis=0), neighbor_pixels.max(axis=0)
            gap = np.maximum(np.maximum(owner_low - high, low - owner_high), 0)
            extent = max(np.linalg.norm(owner_high - owner_low), np.linalg.norm(high - low))
            if np.linalg.norm(gap) <= extent:
                continue
            vertices = anchored[members]
            # The canonical image can see a different object in front of a
            # shell bridge. Require the proposed owner on a face of the island
            # as well as projected and neighboring-vertex evidence.
            same_owner_faces = faces[mesh['face_owners'] == replacement]
            if np.isin(same_owner_faces, vertices).any():
                corrected[vertices] = replacement
    return corrected
