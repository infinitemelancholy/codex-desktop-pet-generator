from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.motion_influence import unskinned_observed_motion_joints


class MotionInfluenceTest(unittest.TestCase):
    def test_varying_observed_rotation_requires_positive_weight_on_drawn_branch(self):
        names = ['root', 'leftKnee', 'leftAnkle', 'rightKnee', 'rightAnkle', 'unmapped']
        rig = dict(
            joint_names=np.array(names),
            joint_parents=np.array([-1, 0, 1, 0, 3, 0]),
            skin_joints=np.array([[0, 1], [0, 1], [4, 1], [1, 0]]),
            skin_weights=np.array([[1., 0.], [1., 0.], [1., 0.], [1., 0.]]),
        )
        initial = np.broadcast_to(np.eye(3), (len(names), 3, 3))
        posed = initial.copy()
        posed[[1, 3, 5]] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        clip = dict(frames=[dict(localRotations=rotations.tolist())
                            for rotations in (initial, posed, posed)])
        joint_map = {name: name for name in names if name != 'unmapped'}
        triangles = np.array([[0, 1, 2]])

        self.assertEqual(unskinned_observed_motion_joints(clip, rig, joint_map, triangles),
                         ['leftKnee'])
