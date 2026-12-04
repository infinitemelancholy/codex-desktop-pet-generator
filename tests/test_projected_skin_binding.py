from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.rig import build_rig


class ProjectedBindingTest(unittest.TestCase):
    def test_rebinds_isolated_mislabeled_vertices_to_registered_neighbor(self):
        columns = [2, 3, 10, 11, 22, 23, 24, 25]
        points = np.array([(x, y, 0) for x in columns for y in (2, 3)], dtype=float)
        faces = np.array([(i, i + 1, i + 2) if k == 0 else (i + 1, i + 2, i + 3)
                          for i in range(0, len(points) - 2, 2) for k in (0, 1)])
        owners = np.repeat([1, 1, 2, 2, 2, 2, 1, 1], 2)
        face_owners = np.repeat([1, 0, 2, 2, 2, 2, 0], 2)
        mesh = {'positions': points, 'triangles': faces, 'vertex_owners': owners,
                'texture': np.zeros((8, 28, 4), np.uint8), 'face_owners': face_owners}
        mask = np.zeros(mesh['texture'].shape[:2], np.uint8)
        mask[2:4, 2:4] = 1
        mask[2:4, 22:26] = 2
        descriptor = {'joints': [
            {'name': 'root', 'position': [.5, .375, 0.], 'owners': [0]},
            {'name': 'first', 'parent': 'root', 'position': [.1, .375, 0.], 'owners': [1]},
            {'name': 'second', 'parent': 'root', 'position': [.85, .375, 0.], 'owners': [2]},
        ]}
        expected_owners = owners.copy()
        baseline = build_rig(mesh, descriptor)
        repaired = build_rig(mesh, descriptor, projected_owners=mask)
        np.testing.assert_array_equal(baseline['skin_joints'][-4:, 0], [1] * 4)
        np.testing.assert_array_equal(repaired['skin_joints'][-4:, 0], [2] * 4)
        np.testing.assert_array_equal(repaired['skin_joints'][:-4], baseline['skin_joints'][:-4])
        np.testing.assert_array_equal(repaired['skin_weights'], baseline['skin_weights'])
        without_witness = {**mesh, 'face_owners': np.where(face_owners == 2, 0, face_owners)}
        unresolved = build_rig(without_witness, descriptor, projected_owners=mask)
        np.testing.assert_array_equal(unresolved['skin_joints'], baseline['skin_joints'])
        np.testing.assert_array_equal(mesh['vertex_owners'], expected_owners)
