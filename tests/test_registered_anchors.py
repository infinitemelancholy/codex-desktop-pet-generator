from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.anchor_evidence import correct_registered_anchors


class RegisteredAnchorTest(unittest.TestCase):
    def hull(self):
        return dict(positions=np.array([[0., 0., 0.], [-1., -1., 0.], [1., -1., 0.],
                                        [1., 1., 0.], [-1., 1., 0.]]),
                    triangles=np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]),
                    face_owners=np.full(4, 3), binding_vertex_owners=np.array([1, 3, 3, 3, 3]))

    def view(self, yaw, owner=3):
        angle = np.deg2rad(yaw)
        s, c = np.sin(angle), np.cos(angle)
        cam = dict(right=[c, 0., -s], down=[0., 1., 0.], toward=[s, 0., c],
                   pixelsPerUnit=2., center=[0., 0., 0.], principalPoint=[4., 4.])
        return dict(camera=cam, rgba=np.full((9, 9, 4), 255, 'uint8'),
                    owner_mask=np.full((9, 9), owner))

    joints = [dict(name='core', owners=[1]), dict(name='arm', parent='core', owners=[2]),
              dict(name='wrist', parent='arm', owners=[3])]

    def test_only_independently_visible_disputed_vertex_changes(self):
        hull = self.hull()
        n = correct_registered_anchors(hull, [self.view(0), self.view(45)], self.joints)
        self.assertEqual(n, 1)
        np.testing.assert_array_equal(hull['binding_vertex_owners'], [3] * 5)
        for views in ([self.view(0), self.view(0)], [self.view(0), self.view(45, 1)]):
            hull = self.hull()
            self.assertEqual(correct_registered_anchors(hull, views, self.joints), 0)
            self.assertEqual(hull['binding_vertex_owners'][0], 1)
        hull = self.hull()
        hull['face_owners'][0] = 2
        self.assertEqual(correct_registered_anchors(hull, [self.view(0), self.view(45)], self.joints), 0)

    def test_foreground_surface_occludes_registered_rays(self):
        hull = self.hull()
        hull['positions'] = np.concatenate((hull['positions'], [[-3., -3., 1.], [3., -3., 1.], [0., 3., 1.]]))
        hull['binding_vertex_owners'] = np.r_[hull['binding_vertex_owners'], [1, 1, 1]]
        hull['triangles'] = np.vstack((hull['triangles'], [5, 6, 7]))
        hull['face_owners'] = np.r_[hull['face_owners'], 1]
        self.assertEqual(correct_registered_anchors(hull, [self.view(0), self.view(25)], self.joints), 0)
        self.assertEqual(hull['binding_vertex_owners'][0], 1)
