from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.detached_surface import save_closed_model
from petgen.mesh import load_npz, save_npz


class DetachedSurfaceTest(unittest.TestCase):
    def test_closure_attaches_skin_to_physical_corners_after_face_and_vertex_reordering(self):
        rest = np.array([[0,0,0], [4,0,0], [0,4,0], [0,0,4]], dtype=float)
        faces = np.array([[0,2,1], [0,1,3], [1,2,3], [2,0,3]], dtype=np.int32)

        def model(render, binding, owners, vertex_order):
            draw = render.ravel()
            remap = np.argsort(vertex_order)
            return dict(positions=rest[draw], triangles=np.arange(len(draw)).reshape(-1,3),
                        uv=np.full((len(draw),2), .5), known_faces=np.ones(len(render), dtype=bool),
                        face_owners=np.asarray(owners), texture=np.full((8,8,4), 255, dtype=np.uint8),
                        skin_joints=draw[:,None], skin_weights=np.ones((len(draw),1)),
                        joint_names=np.array(['root','elbow','wrist','chest']),
                        binding_triangles=remap[binding], binding_positions=rest[vertex_order],
                        binding_vertex_owners=np.ones(len(rest), dtype=np.int32),
                        shared_grid_ids=remap[draw], vertex_owners=np.repeat(owners,3))

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / 'reference.npz'
            save_npz(reference, model(faces[[3,0,2,1]], faces, [2,1,1,1], np.arange(4)))
            for name, render, order in (
                ('ordered', faces[:3], np.arange(4)),
                ('corners-rotated', np.roll(faces[[1,2,0]], -1, axis=1), np.arange(4)),
                ('vertices-reindexed', np.roll(faces[[2,0,1]], 1, axis=1), [3,1,0,2]),
            ):
                with self.subTest(name=name):
                    source = root / f'{name}.npz'
                    output = root / f'{name}-closed.npz'
                    save_npz(source, model(render, faces[:3], [1,1,1], order))
                    report = save_closed_model(source, reference, [2], output)
                    closed, _ = load_npz(output)
                    patch = closed['triangles'][-1]
                    self.assertEqual(report['addedFaces'], 1)
                    np.testing.assert_array_equal(closed['positions'][patch], rest[faces[-1]])
                    np.testing.assert_array_equal(closed['skin_joints'][patch,0], faces[-1])
                    np.testing.assert_array_equal(closed['skin_weights'][patch,0], 1)
                    np.testing.assert_array_equal(closed['binding_triangles'],
                                                  closed['shared_grid_ids'][closed['triangles']])

            invalid = model(faces[:3], faces[:3], [1,1,1], np.arange(4))
            invalid['shared_grid_ids'][0] = 3
            source = root / 'invalid.npz'
            output = root / 'invalid-closed.npz'
            save_npz(source, invalid)
            with self.assertRaisesRegex(ValueError, 'shared rest positions'):
                save_closed_model(source, reference, [2], output)
            self.assertFalse(output.exists())

            backed = model(faces[:3], faces[:3], [1,1,1], np.arange(4))
            backed.update(back_material_atlas=np.full((2,2,4), 73, dtype=np.uint8),
                          back_face_uv=np.full((3,3,2), .25), back_known_faces=np.zeros(3, dtype=bool),
                          inferred_back_material_available=np.array([True,False,False]))
            source = root / 'backed.npz'
            output = root / 'backed-closed.npz'
            save_npz(source, backed)
            save_closed_model(source, reference, [2], output)
            closed, _ = load_npz(output)
            np.testing.assert_array_equal(closed['back_material_atlas'], backed['back_material_atlas'])
            np.testing.assert_array_equal(closed['back_face_uv'][:3], backed['back_face_uv'])
            np.testing.assert_array_equal(closed['inferred_back_material_available'], [True,False,False,False])
            self.assertFalse(closed['back_known_faces'][-1])
