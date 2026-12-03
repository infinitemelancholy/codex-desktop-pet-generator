from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.surfaces import _frontmost_triangle_depth, _owned_chart_footprints
from petgen.multiview import _extend_neighbor_charts, _visible_source_samples
from petgen.surface_depth import bake_surface_depth


class ProjectedTriangleDepthTest(unittest.TestCase):
    def test_registered_depth_selects_near_material_from_each_direction(self):
        # The center of both rest views sees three overlapping sheets.
        corners = [(0., 0.), (6., 0.), (3., 7.)]
        mesh = dict(positions=np.array([[x, y, z] for z in (2., -4., 9.) for x, y in corners]),
                    triangles=np.arange(9).reshape(3, 3), face_owners=np.array([1, 1, 2]))
        binding = dict(tileSize=[7, 8], columns=2, sampleCount=2, projectionBounds=[0, 0, 7, 8])
        bands, radius = bake_surface_depth(mesh, 7, binding, [dict(owners=[1], top=2, height=3)])
        packed, = bands
        self.assertEqual(packed.shape, (3, 14, 4))
        for x, near in ((3, 2.), (10, 4.)):
            high, low, _, alpha = map(int, packed[0, x])
            self.assertEqual(alpha, 255)
            self.assertAlmostEqual(((256*high + low)/32767.5 - 1.)*radius, near, places=3)
        self.assertEqual(packed[2, 0, 3], 0)

    def test_depth_uses_actual_overlap_at_fractional_pixel_coordinates(self):
        triangles = np.array([
            [[0., 0., 0.], [1., 0., 2.], [0., 1., 4.]],
            [[0., 0., 7.], [0., .25, 8.], [.25, 0., 9.]],
            [[.25, 0., 100.], [.25, .25, 100.], [.25, .5, 100.]],
        ])
        queries = np.array([[.1, .1], [.25, .25], [.3, .1], [.75, .75], [4., 4.]])
        np.testing.assert_allclose(
            _frontmost_triangle_depth(triangles, queries),
            [8.2, 1.5, 1., -np.inf, -np.inf],
        )

    def test_color_extension_follows_shared_edges_and_respects_its_distance(self):
        # The third face sits directly behind the first with its own vertices.
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                              [0, 0, .01], [1, 0, .01], [0, 1, .01]])
        hull = dict(positions=positions, triangles=np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]]),
                    known_faces=np.array([True, False, False]), face_owners=np.array([1, 1, 1]))
        uv = np.full((3, 3, 2), -1.)
        uv[0] = positions[:3, :2]
        partial = np.zeros(3, bool)
        self.assertFalse(_extend_neighbor_charts(hull, uv, partial, .1).any())
        np.testing.assert_array_equal(_extend_neighbor_charts(hull, uv, partial, 1.), [False, True, False])
        np.testing.assert_allclose(uv[1], [[1, 0], [.5, .5], [0, 1]])
        np.testing.assert_array_equal(uv[2], np.full((3, 2), -1.))
        hull['face_owners'][1] = 2
        self.assertFalse(_extend_neighbor_charts(hull, uv, partial, 1.).any())
        hull['face_owners'][1] = 0
        np.testing.assert_array_equal(_extend_neighbor_charts(hull, uv, partial, 1.), [False, True, False])
        self.assertEqual(hull['face_owners'][1], 0)

    def test_partial_chart_blends_coverage_without_mixing_owner_colors(self):
        triangles = np.array([[[0., 0., 1.], [2., 0., 1.], [0., 2., 1.]]])
        image = np.array([[[30, 60, 90, 255], [255, 5, 5, 255]],
                          [[30, 60, 90, 255], [255, 5, 5, 255]]], dtype=np.uint8)
        owners = np.array([[1, 2], [1, 2]])
        points = np.array([[[.75, .2, 1.], [.75, .2, -1.]], [[.75, .2, 1.], [.75, .2, -1.]]])
        rgba, visible = _visible_source_samples(triangles, image, points, owners, np.array([1, 0]))
        np.testing.assert_array_equal(rgba[0, 0], [30, 60, 90, 64])
        np.testing.assert_array_equal(rgba[1, 0], [255, 5, 5, 255])
        np.testing.assert_array_equal(visible, [[True, False], [True, False]])

    def test_chart_rejects_mismatched_bilinear_texels_inside_its_support(self):
        triangles = np.array([[[1.1, 1.1], [4.4, 1.1], [1.1, 4.4]]])
        valid = np.ones((6, 6), bool)
        valid[4, 4] = False
        self.assertTrue(_owned_chart_footprints(triangles, valid)[0])
        valid[2, 3] = False
        self.assertFalse(_owned_chart_footprints(triangles, valid)[0])


if __name__ == "__main__":
    unittest.main()
