import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.motion_reference import compile_observed_motion


class LowerLimbReacquisitionTest(unittest.TestCase):
    def test_weak_shin_does_not_follow_the_reacquiring_thigh(self):
        rig = dict(joint_names=['hip', 'knee', 'ankle'], joint_parents=[-1, 0, 1],
                   joint_offsets=[[0., 0., 0.], [0., 10., 0.], [0., 10., 0.]],
                   joint_rest=[[0., 0., 0.], [0., 10., 0.], [0., 20., 0.]])
        mapping = dict(hip='right_hip', knee='right_knee', ankle='right_ankle')
        frames = []
        for index, (time, knee, score, degrees) in enumerate([
            (0, [30, 40], .10, 45), (33, [30, 40], .10, 45),
            (66, [30, 40], .39, 45), (99, [27, 39], .40, 42),
            (132, [27, 39], .50, 43), (165, [27, 39], .80, 50),
        ]):
            shin = 18 * np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees))])
            joints = [dict(name=name, x=x, y=y, score=confidence) for name, (x, y), confidence in
                      zip(mapping.values(), [[30, 30], knee, knee + shin], [1., 1., score])]
            actor = dict(actorTrackId='actor', inferenceKind='detected-person', joints=joints)
            frames.append(dict(ptsMs=time, durationMs=33, shotId=0, sourceFrameId=f'frame:{index}',
                               detectionState='detected', observations=[actor]))

        def compile_clip(mode='source-continuous'):
            return compile_observed_motion(frames, rig, mapping, actor_track_id='actor', sample_mode=mode)

        def angles(clip):
            positions = np.asarray([frame['jointMatrices'] for frame in clip['frames']])[:, :, 12:15]
            shin = positions[:, 2] - positions[:, 1]
            np.testing.assert_allclose(np.linalg.norm(shin, axis=1), 10.)
            return np.degrees(np.arctan2(shin[:, 1], shin[:, 0]))

        baseline = compile_clip('hold')
        continuous = compile_clip()
        np.testing.assert_allclose(angles(continuous)[[0, 1, 4, 5, 6]], angles(baseline)[[0, 1, 4, 5, 6]])
        self.assertTrue(np.all(np.diff(angles(continuous)[1:5]) < 0))
        self.assertLess(np.max(np.abs(np.diff(angles(continuous)[1:5]))), 22.)
        self.assertGreater(np.max(np.abs(np.diff(angles(baseline)[1:5]))), 50.)
        proof = continuous['observationEvidence'][3]['sourceLimbConfidenceSupport'][0]
        self.assertEqual(proof, dict(joint='knee', childJoint='ankle', originalScore=.40,
                                     anchorTimeMs=132., nextAnchorTimeMs=165.))
        self.assertEqual([key['timeMs'] for key in continuous['frames']], [0, 33, 66, 99, 132, 165, 198])

        frames[4]['interpolationBreakBefore'] = True
        cut = compile_clip()
        self.assertTrue(cut['frames'][4]['interpolationBreakBefore'])
        self.assertTrue(all('sourceLimbConfidenceSupport' not in evidence for evidence in cut['observationEvidence']))


if __name__ == '__main__':
    unittest.main()
