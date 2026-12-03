from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.multiview import _front_chart_visibility, _prefer_opaque_front_charts


class OpaqueFrontChartTests(unittest.TestCase):
    def setUp(self):
        plate = np.array([[2, 2, 0], [14, 2, 0], [2, 14, 0]], dtype=float)
        faces = [plate + [16 * i, 0, 0] for i in range(7)]
        # This occluder lies between the fixed centroid, corner and edge witnesses.
        faces.append(np.array([[38.8, 5.8, 3], [39.6, 5.8, 3], [38.8, 6.6, 3]]))
        source_uv = np.asarray([plate[:, :2]] * 8)
        source_uv[4] += [0, 17]
        source_uv[5] += [0, 34]
        self.hull = dict(positions=np.asarray(faces).reshape(-1, 3),
                         triangles=np.arange(24).reshape(-1, 3),
                         face_normals=np.tile([0, 0, 1], (8, 1)),
                         face_owners=np.array([2, 2, 2, 2, 2, 2, 2, 3]),
                         face_source_index=np.array([1, 1, 1, 0, 1, 1, 1, -1]),
                         source_uv=source_uv)
        self.front = dict(camera=dict(center=[0, 0, 0], pixelsPerUnit=1, principalPoint=[0, 0]),
                          owner_mask=np.full((20, 120), 2, dtype=np.int32),
                          rgba=np.full((20, 120, 4), 255, dtype=np.uint8))
        self.front['owner_mask'][2:15, 18:31] = 3
        self.front['rgba'][6, 100, 3] = 0
        side_rgba = np.full((54, 20, 4), 255, dtype=np.uint8)
        side_rgba[2:15, 2:15, 3] = 180
        side_rgba[5, :6, 3] = 2
        side_rgba[19:32, :15, 3] = 16
        side_rgba[39, 5, 3] = 0
        self.views = [self.front, dict(rgba=side_rgba)]

    def test_reselects_only_same_owner_opaque_visible_front(self):
        original = self.hull['source_uv'].copy()
        self.assertEqual(_prefer_opaque_front_charts(self.hull, self.views, 0), 1)
        np.testing.assert_array_equal(self.hull['face_source_index'], [0, 1, 1, 0, 1, 1, 1, -1])
        np.testing.assert_array_equal(self.hull['source_uv'][1:], original[1:])

    def test_front_texel_center_catches_small_interior_occluder(self):
        triangles = self.hull['positions'][self.hull['triangles']]
        self.assertTrue(_front_chart_visibility(triangles[:-1], np.array([2]))[0])
        self.assertFalse(_front_chart_visibility(triangles, np.array([2]))[0])

    def test_enclosed_lace_eye_survives_even_with_an_opaque_front(self):
        self.views[1]['rgba'][5, :5, 3] = 255
        self.views[1]['rgba'][2:15, 2:15, 3] = 255
        self.views[1]['rgba'][5, 5, 3] = 0
        sources = self.hull['face_source_index'].copy()
        self.assertEqual(_prefer_opaque_front_charts(self.hull, self.views, 0), 0)
        np.testing.assert_array_equal(self.hull['face_source_index'], sources)

    def test_single_front_keeps_authored_chart(self):
        sources = self.hull['face_source_index'].copy()
        original = self.hull['source_uv'].copy()
        self.assertEqual(_prefer_opaque_front_charts(self.hull, [self.front], 0), 0)
        np.testing.assert_array_equal(self.hull['face_source_index'], sources)
        np.testing.assert_array_equal(self.hull['source_uv'], original)
