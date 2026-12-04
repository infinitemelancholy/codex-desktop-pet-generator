from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.hair_binding import bake_hair_actions, hair_geometry_fingerprint, prepare_hair_strands


def registered_surface():
    positions = np.array([[0., 0., 0.], [1., 2., 0.], [2., 2., 0.], [1., 2., 0.], [0., 3., 0.]])
    mesh = dict(positions=positions, triangles=np.array([[0, 1, 2], [0, 2, 3], [0, 2, 4]]),
                face_owners=np.array([1, 1, 2]), face_source_index=np.array([0, 1, 0]),
                known_faces=np.ones(3, dtype=bool))
    rig = dict(joint_names=np.array(['head']), joint_parents=np.array([-1]),
               joint_rest=np.zeros((1, 3)), joint_offsets=np.zeros((1, 3)), bone_lengths=np.zeros(1),
               skin_joints=np.zeros((len(positions), 4), dtype=int),
               skin_weights=np.tile([1., 0., 0., 0.], (len(positions), 1)))
    strand = dict(name='curl', rootJoint='head', owner=1, sourceFaces=[0, 1],
                  guide=[[1., 1., 0.], [1., 2., 0.], [1., 3., 0.]], vertexInfluences=[[1, .8], [3, .8]])
    recipe = dict(schema='petgen-hair-strands-v1', geometryFingerprint=hair_geometry_fingerprint(mesh),
                  strands=[strand])
    return mesh, rig, recipe


class HairSecondaryTest(unittest.TestCase):
    def test_face_boundary_and_shared_positions_are_preserved(self):
        mesh, rig, recipe = registered_surface()
        result, _ = prepare_hair_strands(mesh, rig, recipe)
        np.testing.assert_array_equal(result['skin_joints'][1], result['skin_joints'][3])
        np.testing.assert_array_equal(result['skin_weights'][1], result['skin_weights'][3])
        pinned = [0, 2, 4]
        np.testing.assert_array_equal(result['skin_weights'][pinned], rig['skin_weights'][pinned])
        with self.assertRaisesRegex(ValueError, 'observed faces'):
            prepare_hair_strands(mesh, rig, recipe, front_only_from=1)
        with self.assertRaisesRegex(ValueError, 'observed faces'):
            prepare_hair_strands(mesh, rig, recipe, protected_faces=[0])
        strand = recipe['strands'][0]
        strand['vertexInfluences'] = [[1, .8]]
        with self.assertRaisesRegex(ValueError, 'shared vertices'):
            prepare_hair_strands(mesh, rig, recipe)
        strand['vertexInfluences'] = [[2, .8]]
        with self.assertRaisesRegex(ValueError, 'boundary pinned'):
            prepare_hair_strands(mesh, rig, recipe)

    def test_motion_local_rotations_rebuild_the_same_fixed_length_guide(self):
        mesh, rig, recipe = registered_surface()
        result, tracks = prepare_hair_strands(mesh, rig, recipe)
        frames = []
        for i in range(6):
            root = np.eye(4)
            root[0, 3] = .5 * (i % 3)
            frames.append(dict(timeMs=20 * i, jointMatrices=[root.T.reshape(-1).tolist()],
                               localRotations=[np.eye(3).tolist()], localPositionDeltas=[[0., 0., 0.]],
                               interpolationBreakBefore=i == 4))
        actions = {'measured': dict(loop=False, sampleMode='source-continuous', frames=frames),
                   'idle': dict(loop=True, frames=frames)}
        bake_hair_actions(actions, tracks)
        guide_rest = result['joint_rest'][1:]
        moving = actions['measured']['frames']
        idle = actions['idle']['frames']
        self.assertNotEqual(moving[2]['jointMatrices'], idle[2]['jointMatrices'])
        for i, frame in enumerate(moving):
            mats = np.array(frame['jointMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
            self.assertEqual(frame['jointMatrices'][:1], frames[i]['jointMatrices'])
            self.assertEqual(frame['localRotations'][:1], frames[i]['localRotations'])
            self.assertEqual(len(frame['localPositionDeltas']), len(mats))
            np.testing.assert_allclose(mats[1, :3, 3] - mats[0, :3, 3], guide_rest[0], atol=1e-12)
            for j, parent in enumerate(result['joint_parents'][1:], start=1):
                np.testing.assert_allclose(mats[j, :3, 3], mats[parent, :3, 3]
                                           + mats[parent, :3, :3] @ result['joint_offsets'][j], atol=1e-12)
                np.testing.assert_allclose(mats[j, :3, :3], mats[parent, :3, :3]
                                           @ frame['localRotations'][j], atol=1e-12)
        np.testing.assert_allclose(moving[4]['jointMatrices'], idle[4]['jointMatrices'], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
