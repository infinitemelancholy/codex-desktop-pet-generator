"""Report observed joint motion that cannot reach the drawn mesh."""

import numpy as np


def unskinned_observed_motion_joints(clip, rig, joint_map, triangles):
    """Return mapped joints with varying local rotation and no drawn influence.

    Positive weights on descendants also carry a joint's rotation. A mapped
    endpoint can define a parent's aim while its own local rotation stays fixed.
    """
    drawn_vertices = np.unique(triangles)
    ids = rig['skin_joints'][drawn_vertices]
    weights = rig['skin_weights'][drawn_vertices]
    parents = rig['joint_parents']
    drawn_branch = np.zeros(len(parents), dtype=bool)
    drawn_branch[ids[weights > 0]] = True
    for index in range(len(parents) - 1, -1, -1):
        parent = parents[index]
        if parent >= 0:
            drawn_branch[parent] |= drawn_branch[index]

    candidates = [(index, name) for index, name in enumerate(rig['joint_names'])
                  if name in joint_map and not drawn_branch[index]]
    if not candidates:
        return []
    indices, names = zip(*candidates)
    rotations = np.asarray([frame['localRotations'] for frame in clip['frames']])[:, indices]
    varying = np.any(np.abs(rotations - rotations[0]) > 1e-6, axis=(0, 2, 3))
    return [str(name) for name, varies in zip(names, varying, strict=True) if varies]
