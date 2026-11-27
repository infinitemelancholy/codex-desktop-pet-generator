from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.part_binding import bind_surface_parts


def fixture():
    # Faces 0/1 share an edge in the binding topology. Face 2 is coincident
    # with 1 in space but has its own topology. Faces 3/4 share another edge.
    points = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [3, 0, 0], [4, 0, 0], [3, 1, 0],
        [4, 0, 0], [4, 1, 0], [3, 1, 0],
    ], float)
    mesh = dict(positions=points, triangles=np.arange(len(points)).reshape(-1, 3),
                face_owners=np.array([13, 0, 0, 21, 0]),
                semantic_known_faces=np.array([True, False, False, True, False]),
                shared_grid_ids=np.array([0, 1, 2, 1, 3, 2, 4, 5, 6, 7, 8, 9, 8, 10, 9]))
    rig = dict(joint_names=['base', 'hinge', 'tip'], joint_rest=np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]),
               skin_joints=np.tile([2, 1, 0, 0], (len(points), 1)),
               skin_weights=np.tile([.75, .25, 0., 0.], (len(points), 1)))
    return mesh, rig


class SurfacePartBindingTest(unittest.TestCase):
    def test_unknown_inference_respects_edges_and_unconfigured_owners(self):
        mesh, rig = fixture()
        original = {key: value.copy() for key, value in mesh.items()}
        result = bind_surface_parts(mesh, rig, {
            'owners': {'13': {'joint': 'base'}}, 'unknown': 'nearest-connected',
        })
        np.testing.assert_array_equal(result['skin_joints'][:6, 0], 0)
        np.testing.assert_array_equal(result['skin_weights'][:6, 0], 1)
        for key in ('skin_joints', 'skin_weights'):
            np.testing.assert_array_equal(result[key][6:], rig[key][6:])
        for key, value in original.items():
            np.testing.assert_array_equal(mesh[key], value)

    def test_unknown_preserved_by_default_and_at_distance_limit(self):
        mesh, rig = fixture()
        base = {'owners': {'13': {'joint': 'base'}}}
        for spec in (base, {**base, 'unknown': 'nearest-connected', 'unknownMaxDistance': .1}):
            result = bind_surface_parts(mesh, rig, spec)
            np.testing.assert_array_equal(result['skin_weights'][3:], rig['skin_weights'][3:])

    def test_chain_blend_uses_only_drivers_on_all_face_corners(self):
        mesh, rig = fixture()
        result = bind_surface_parts(mesh, rig, {
            'owners': {'13': {'chain': ['base', 'hinge', 'tip']}}, 'unknown': 'nearest-connected',
        })
        selected = slice(0, 6)
        np.testing.assert_allclose(result['skin_weights'][selected].sum(axis=1), 1)
        self.assertNotIn(2, result['skin_joints'][selected][result['skin_weights'][selected] > 0])
        np.testing.assert_array_equal(result['skin_weights'][1], [.5, .5, 0., 0.])
        np.testing.assert_array_equal(result['skin_weights'][1], result['skin_weights'][3])

    def test_shared_material_vertices_are_rejected(self):
        mesh, rig = fixture()
        mesh['triangles'][1, 0] = mesh['triangles'][0, 0]
        with self.assertRaisesRegex(ValueError, 'independent material vertices'):
            bind_surface_parts(mesh, rig, {'owners': {'13': {'joint': 'base'}}})

    def test_planar_axis_produces_same_blend_off_the_chain_plane(self):
        mesh, rig = fixture()
        mesh['positions'][3, 2] = 10.
        rig['joint_rest'][1, 2] = .5
        result = bind_surface_parts(mesh, rig, {
            'owners': {'13': {'chain': ['base', 'hinge', 'tip'], 'projection': 'axis-xy'}},
            'unknown': 'nearest-connected',
        })
        np.testing.assert_array_equal(result['skin_joints'][1], result['skin_joints'][3])
        np.testing.assert_array_equal(result['skin_weights'][3], [.5, .5, 0., 0.])

    def test_planar_axis_accepts_short_projected_segments(self):
        mesh, rig = fixture()
        mesh['positions'][:, :2] *= 1e-8
        rig['joint_rest'][:, :2] *= 1e-8
        result = bind_surface_parts(mesh, rig, {
            'owners': {'13': {'chain': ['base', 'hinge', 'tip'], 'projection': 'axis-xy'}},
        })
        np.testing.assert_allclose(result['skin_weights'][1], [.5, .5, 0., 0.])

    def test_planar_axis_rejects_collapsed_and_reversed_projection(self):
        mesh, rig = fixture()
        spec = {'owners': {'13': {'chain': ['base', 'hinge', 'tip'], 'projection': 'axis-xy'}}}
        rig['joint_rest'][2] = [0., 0., 2.]
        with self.assertRaisesRegex(ValueError, 'distinct chain endpoints'):
            bind_surface_parts(mesh, rig, spec)
        rig['joint_rest'][2] = [.5, 0., 2.]
        with self.assertRaisesRegex(ValueError, 'must advance'):
            bind_surface_parts(mesh, rig, spec)


if __name__ == '__main__':
    unittest.main()
