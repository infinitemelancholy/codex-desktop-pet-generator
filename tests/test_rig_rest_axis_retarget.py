import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))

from petgen.rig_motion import compile_rig_motion_clip, retarget_rig_motion_document


class RigRestAxisRetargetTests(unittest.TestCase):
    def test_reflected_y_basis_uses_relative_root_and_registered_bone_length(self):
        source = {
            'joint_names': np.array(['pelvis', 'spine']),
            'joint_parents': np.array([-1, 0], dtype=np.int32),
            'joint_rest': np.array([[7., 8., 9.], [7., 9., 9.]]),
            'joint_offsets': np.array([[0., 0., 0.], [0., 1., 0.]]),
        }
        target = {
            'joint_names': np.array(['root', 'chest']),
            'joint_parents': np.array([-1, 0], dtype=np.int32),
            'joint_rest': np.array([[20., 30., 40.], [22., 30., 40.]]),
            'joint_offsets': np.array([[0., 0., 0.], [2., 0., 0.]]),
        }
        turn = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        clip = {
            'schema': 'petgen-rig-motion-clip-v1',
            'targetRig': {
                **{key: value.tolist() for key, value in source.items()},
                'storageDtypes': {key: value.dtype.str for key, value in source.items()},
            },
            'timeSeconds': [0., .125],
            'jointPositions': [[[7., 8., 9.], [7., 9., 9.]], [[8., 10., 12.], [7., 10., 12.]]],
            'jointRotations': [[np.eye(3).tolist()] * 2, [turn, turn]],
            'sourceProvenance': dict(repository='fixture', commit='a'*40, license='CC0',
                                     assetSHA256='b'*64, assetPath='fixture', clipName='fixture'),
        }
        specification = dict(jointMap={'root': 'pelvis', 'chest': 'spine'},
                             restAxisCalibration=dict(
                                 sourceToTargetBasis=np.diag([1., -1., 1.]).tolist(),
                                 primaryChildren={'root': 'chest'}, rootScaleJoints=['root']))
        document = retarget_rig_motion_document(clip, target, specification)
        result = compile_rig_motion_clip(document, target)
        np.testing.assert_allclose(document['jointPositions'],
                                   [[[20., 30., 40.], [20., 28., 40.]],
                                    [[22., 26., 46.], [20., 26., 46.]]])
        self.assertEqual([frame['timeMs'] for frame in result['frames']], [0., 125.])
        self.assertEqual(result['frames'][1]['sourceFrameId'], 'b'*64+':1')
        self.assertEqual(document['retargetEvidence']['resolvedRootScale'], 2.)
        with self.assertRaisesRegex(ValueError, 'target rest origin'):
            retarget_rig_motion_document(clip, target, {**specification, 'rootOffset': [7., 8., 9.]})
