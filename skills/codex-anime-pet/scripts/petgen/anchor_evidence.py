"""Disambiguate automatic rig anchors using visible source views of a shared vertex."""
import numpy as np
from .surfaces import _frontmost_triangle_depth


def correct_registered_anchors(hull, views, joints):
    owners = hull['binding_vertex_owners']
    faces = hull['triangles']
    face_owners = hull['face_owners']
    lowest = np.full(owners.shape, np.iinfo(face_owners.dtype).max)
    highest = np.zeros_like(owners)
    for corners in faces.T:
        np.minimum.at(lowest, corners, face_owners)
        np.maximum.at(highest, corners, face_owners)
    disputed = np.flatnonzero((lowest == highest) & (highest > 0) & (owners > 0) & (owners != highest))
    if not len(disputed):
        return 0

    by_name = {joint['name']: i for i, joint in enumerate(joints)}
    adjacent = [{i} for i in range(len(joints))]
    for i, joint in enumerate(joints):
        if joint.get('parent') is not None:
            parent = by_name[joint['parent']]
            adjacent[i].add(parent)
            adjacent[parent].add(i)
    joint_sets = {}
    def compatible(first, second):
        for owner in (first, second):
            if owner not in joint_sets:
                allowed = {i for i, joint in enumerate(joints)
                           if joint.get('owners') is None or owner in joint['owners']}
                neighbors = set().union(*(adjacent[i] for i in allowed))
                joint_sets[owner] = allowed, neighbors
        return bool(joint_sets[first][0] & joint_sets[second][1])

    ids = np.asarray([v for v in disputed if not compatible(owners[v], highest[v])], dtype=np.intp)
    if not len(ids):
        return 0
    target = highest[ids]
    points = hull['positions']
    observed = []
    axes = []
    for view in views:
        camera = view['camera']
        axis = np.asarray(camera['toward'])
        basis = np.asarray([camera['right'], camera['down'], axis])
        projected = (points - camera['center']) @ basis.T
        projected[:, :2] = projected[:, :2] * camera['pixelsPerUnit'] + camera['principalPoint']
        rays = projected[ids]
        depth = _frontmost_triangle_depth(projected[faces], rays[:, :2])
        lo = np.floor(rays[:, :2]).astype(np.intp)
        height, width = view['owner_mask'].shape
        visible = np.isclose(depth, rays[:, 2], atol=1e-6, rtol=0.)
        visible &= ((lo >= 0) & (lo + 1 < [width, height])).all(axis=1)
        witnesses = np.zeros(len(ids), dtype=owners.dtype)
        selected = np.flatnonzero(visible)
        x, y = lo[selected].T
        labels = np.stack([view['owner_mask'][y + dy, x + dx]
                           for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))], axis=1)
        opacity = np.stack([view['rgba'][y + dy, x + dx, 3]
                            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))], axis=1)
        solid = (labels == labels[:, :1]).all(axis=1) & (opacity >= 252).all(axis=1)
        witnesses[selected[solid]] = labels[solid, 0]
        observed.append(witnesses)
        axes.append(axis)

    votes = np.array(observed).T
    distinct = np.abs(np.array(axes) @ np.array(axes).T) < .999
    changed = []
    for v, expected, row in zip(ids, target, votes):
        seen = row > 0
        if (expected in row and owners[v] not in row and distinct[np.ix_(seen, seen)].any()
                and all(compatible(expected, owner) for owner in set(row[seen]))):
            changed.append(v)
    owners[changed] = highest[changed]
    return len(changed)
