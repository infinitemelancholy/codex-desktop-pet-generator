"""Combinatorial triangle surface audit; NumPy only, no geometric claims."""
import numpy as np


def audit_triangle_topology(faces, num_vertices):
    """Audit the used simplicial surface, reporting unused vertices separately.

    surfaceManifold: nonempty, no repeated vertex in a face, no duplicate
    unoriented face, each edge has one or two incident faces, and each used
    vertex link is exactly one cycle (interior) or one path with two endpoints
    (boundary). closed additionally requires zero boundary edges. Winding is
    separately checked on two-face interior edges and is not folded into the
    topological manifold definition. Coordinates are deliberately not inputs.
    """
    f = np.asarray(faces)
    if (not isinstance(num_vertices, (int, np.integer)) or isinstance(num_vertices, bool)
            or num_vertices < 0 or f.ndim != 2 or f.shape[1] != 3
            or not np.issubdtype(f.dtype, np.integer)
            or (f.size and (f.min() < 0 or f.max() >= num_vertices))):
        raise ValueError('Integer Fx3 faces indexing num_vertices >= 0 required')
    f = f.astype(np.int64, copy=False)
    used = np.unique(f)
    unused = np.setdiff1d(np.arange(num_vertices, dtype=np.int64), used, assume_unique=True)
    repeated = np.flatnonzero((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0]))
    canonical = np.sort(f, axis=1)
    _, face_inverse, face_counts = np.unique(canonical, axis=0, return_inverse=True, return_counts=True)
    duplicate_rows = np.flatnonzero(face_counts[face_inverse] > 1)
    occurrences = np.stack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]), axis=1).reshape(-1, 2)
    edges, inverse, incidence = np.unique(np.sort(occurrences, axis=1), axis=0, return_inverse=True, return_counts=True)
    signs = np.where(occurrences[:, 0] < occurrences[:, 1], 1, -1)
    winding = np.bincount(inverse, weights=signs, minlength=len(edges)).astype(np.int64)
    boundary = incidence == 1
    nonmanifold = incidence > 2
    conflicts = (incidence == 2) & (winding != 0)

    # A half-edge ID represents one link vertex (center, neighbor). A face
    # adds one link edge between its two neighbors at each of its three centers.
    ids = inverse.reshape(-1, 3)
    sides = (occurrences[:, 0] > occurrences[:, 1]).reshape(-1, 3)
    left = (2*ids + sides).reshape(-1)
    right = (2*np.roll(ids, 1, axis=1) + 1-np.roll(sides, 1, axis=1)).reshape(-1)
    degree = np.bincount(np.concatenate((left, right)), minlength=2*len(edges))
    active = np.flatnonzero(degree)
    center = edges.reshape(-1)

    # Parallel union-find: hook larger roots to smaller roots, then compress.
    # Each update joins actual link edges only; roots remain in their center's
    # link. No valence bound, geometry threshold, or external graph library.
    parent = np.arange(2*len(edges), dtype=np.int64)
    while len(left):
        a, b = parent[left], parent[right]
        different = a != b
        if not different.any():
            break
        np.minimum.at(parent, np.maximum(a[different], b[different]), np.minimum(a[different], b[different]))
        while True:
            compressed = parent[parent]
            if np.array_equal(parent, compressed):
                break
            parent = compressed
    components = np.bincount(center[np.unique(parent[active])], minlength=num_vertices)
    degree_one = np.bincount(center[degree == 1], minlength=num_vertices)
    other_degree = np.bincount(center[(degree != 2) & (degree != 1) & (degree != 0)], minlength=num_vertices)
    boundary_incidence = np.bincount(edges[boundary].reshape(-1), minlength=num_vertices)
    interior_ok = (boundary_incidence == 0) & (degree_one == 0)
    boundary_ok = (boundary_incidence == 2) & (degree_one == 2)
    link_ok = (components == 1) & (other_degree == 0) & (interior_ok | boundary_ok)
    bad_vertices = used[~link_ok[used]]
    links = [dict(vertex=int(v), components=int(components[v]), degreeOneNodes=int(degree_one[v]),
                  otherDegreeNodes=int(other_degree[v]), boundaryIncidentEdges=int(boundary_incidence[v])) for v in bad_vertices]
    manifold = bool(len(f) and not len(repeated) and not len(duplicate_rows) and not nonmanifold.any() and not len(bad_vertices))
    return dict(numVertices=int(num_vertices), faces=len(f), usedVertices=len(used), edges=len(edges),
                boundaryEdgeCount=int(boundary.sum()), boundaryEdges=edges[boundary].tolist(),
                nonManifoldEdgeCount=int(nonmanifold.sum()),
                nonManifoldEdges=[dict(vertices=e.tolist(), incidentFaces=int(n)) for e,n in zip(edges[nonmanifold],incidence[nonmanifold])],
                windingConflictCount=int(conflicts.sum()), windingConflictEdges=edges[conflicts].tolist(),
                repeatedVertexFaceCount=len(repeated), repeatedVertexFaces=repeated.tolist(),
                duplicateFaceGroupCount=int((face_counts > 1).sum()), duplicateFaceRowCount=len(duplicate_rows), duplicateFaceRows=duplicate_rows.tolist(),
                unusedVertexCount=len(unused), unusedVertices=unused.tolist(),
                badVertexLinkCount=len(links), badVertexLinks=links,
                surfaceManifold=manifold, closed=bool(manifold and not boundary.any()),
                windingConsistent=bool(not conflicts.any()))
