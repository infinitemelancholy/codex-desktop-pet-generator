from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.leg_binding import bind_foot_interiors


class FootInteriorBindingTest(unittest.TestCase):
    def test_rest_interface_and_unpainted_surface_keep_legacy_weights(self):
        points = np.array([(x, row * .5, 0.) for row in range(9) for x in range(3)])
        faces = []
        for row in range(8):
            for column in range(2):
                corner = row * 3 + column
                faces.extend(((corner, corner + 1, corner + 3),
                              (corner + 1, corner + 4, corner + 3)))
        faces = np.array(faces)
        known = np.ones(len(faces), bool)
        known[-1] = False
        mesh = dict(positions=points, triangles=faces, known_faces=known,
                    face_owners=np.r_[np.full(4, 2), np.full(28, 5)],
                    vertex_owners=np.r_[np.full(3, 2), np.full(24, 5)])
        rig = dict(joint_names=['root', 'hip', 'knee', 'ankle'], joint_parents=[-1, 0, 1, 2],
                   joint_rest=np.array([[1., -1., 0.], [1., 0., 0.], [1., 1., 0.], [1., 2., 0.]]),
                   skin_joints=np.tile(np.arange(4), (len(points), 1)),
                   skin_weights=np.tile([1., 0., 0., 0.], (len(points), 1)))
        spec = {'5': {'chain': ['hip', 'knee', 'ankle'], 'distalWeight': .35}}
        result = bind_foot_interiors(mesh, rig, spec)

        fixed = np.r_[np.arange(9), faces[-1]]
        for key in ('skin_joints', 'skin_weights'):
            np.testing.assert_array_equal(result[key][fixed], rig[key][fixed])
        np.testing.assert_allclose(result['skin_weights'].sum(axis=1), 1.)
        knee = np.sum(np.where(result['skin_joints'] == 2, result['skin_weights'], 0.), axis=1)
        self.assertGreater(knee[12], 0.)
        self.assertLess(knee[12], knee[15])
        self.assertAlmostEqual(knee[15], .245)


if __name__ == '__main__':
    unittest.main()
