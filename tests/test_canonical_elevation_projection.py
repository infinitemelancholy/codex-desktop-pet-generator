from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
scripts = ROOT / 'skills' / 'codex-anime-pet' / 'scripts'
sys.path.insert(0, str(scripts if scripts.is_dir() else ROOT / 'scripts'))
from petgen.multiview import _canonical_elevation_charts, _front_area_unoccluded, _front_chart_visibility


class CanonicalElevationPaintTest(unittest.TestCase):
    def setUp(self):
        plate = np.array([[1, 1, 0], [9, 1, 0], [1, 9, 0]], dtype=float)
        faces = np.array([plate + [12 * n, 0, 0] for n in range(6)])
        faces[3, 1, 2] = 24
        occluder = np.array([[25.17, 2.23, 3], [25.28, 2.23, 3], [25.17, 2.36, 3]])
        faces = np.concatenate((faces, occluder[None]))
        normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        uv = np.asarray([plate[:, :2]] * len(faces))
        uv[4] += [0, 12]
        self.hull = dict(positions=faces.reshape(-1, 3), triangles=np.arange(21).reshape(-1, 3),
                         face_normals=normal, face_owners=np.array([4, 4, 4, 4, 4, 4, 5]),
                         face_source_index=np.array([1, 1, 1, 1, 1, 2, -1]), source_uv=uv)
        front = np.full((32, 80, 4), [58, 71, 188, 255], np.uint8)
        labels = np.full(front.shape[:2], 4, np.uint8)
        labels[3, 14] = 5
        pitch = np.full((32, 80, 4), [210, 123, 36, 255], np.uint8)
        pitch[15, 3, 3] = 0
        self.views = [
            dict(rgba=front, owner_mask=labels,
                 camera=dict(toward=[0, 0, 1], center=[0, 0, 0], principalPoint=[0, 0], pixelsPerUnit=1)),
            dict(rgba=pitch, owner_mask=np.full(pitch.shape[:2], 4, np.uint8), camera=dict(toward=[0, -.6, .8])),
            dict(rgba=pitch, owner_mask=np.full(pitch.shape[:2], 4, np.uint8), camera=dict(toward=[1, 0, 0])),
        ]

    def test_keeps_both_charts_and_only_registers_the_complete_front_witness(self):
        source = self.hull['face_source_index'].copy()
        uv = self.hull['source_uv'].copy()
        selected, front_uv, cutoff = _canonical_elevation_charts(self.hull, self.views, 0)
        np.testing.assert_array_equal(selected, [0])
        np.testing.assert_array_equal(front_uv, self.hull['positions'][:3, :2][None])
        np.testing.assert_allclose(cutoff, np.cos(np.deg2rad([20])))
        np.testing.assert_array_equal(self.hull['face_source_index'], source)
        np.testing.assert_array_equal(self.hull['source_uv'], uv)

    def test_fractional_occluder_inside_one_pixel_is_seen_with_both_windings(self):
        triangles = self.hull['positions'][self.hull['triangles']]
        self.assertTrue(_front_chart_visibility(triangles, np.array([2]))[0])
        self.assertFalse(_front_area_unoccluded(triangles, np.array([2]))[0])
        triangles[-1] = triangles[-1, [0, 2, 1]]
        self.assertFalse(_front_area_unoccluded(triangles, np.array([2]))[0])
        self.assertTrue(_front_area_unoccluded(triangles[:-1], np.array([2]))[0])

    def test_original_horizontal_registration_keeps_its_source_layout(self):
        self.views[1]['camera']['toward'] = [.6, 0, .8]
        selected, uv, cutoff = _canonical_elevation_charts(self.hull, self.views, 0)
        self.assertEqual(len(selected), 0)
        self.assertEqual(uv.shape, (0, 3, 2))

    def test_closes_selection_at_each_registered_donor_direction(self):
        near = np.deg2rad(8)
        self.views[1]['camera']['toward'] = [0, -np.sin(near), np.cos(near)]
        yaw, pitch = np.deg2rad([12, 8])
        second = self.views[2]['camera']
        second['toward'] = [np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch)]
        selected, _, cutoff = _canonical_elevation_charts(self.hull, self.views, 0)
        np.testing.assert_array_equal(selected, [0, 5])
        np.testing.assert_allclose(cutoff, [np.cos(near), second['toward'][2]])

    def test_original_elevated_source_must_also_own_all_contributing_texels(self):
        self.views[1]['owner_mask'][3, 3] = 6
        selected, _, _ = _canonical_elevation_charts(self.hull, self.views, 0)
        self.assertEqual(len(selected), 0)
