from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.source_pose_diagnostics import (
    SOURCE_POSE_PIXELS, inspect_source_pose_pixels, review_retargeted_pose, review_source_pose,
)


_NAMES = ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')


def frame(index, points, score=.9):
    actor = dict(actorTrackId='actor-1', inferenceKind='detected-person', joints=[
        dict(name=name, x=x, y=y, score=score)
        for name, (x, y) in zip(_NAMES, points, strict=True)
    ])
    return dict(index=index, sourceFrameId=f'pose:{index}', ptsMs=1000 + 33 * index,
                durationMs=33, shotId=0, detectionState='detected', observations=[actor])


class SourcePoseDiagnosticsTest(unittest.TestCase):
    def test_reversed_torso_endpoints_are_separated_from_a_real_rotation(self):
        texture = np.random.default_rng(99).integers(0, 255, (128, 128, 3), dtype=np.uint8)
        points = [(50, 25), (70, 25), (52, 90), (68, 90)]
        before = frame(0, points)
        after = frame(1, points[2:] + points[:2], score=.31)
        after[SOURCE_POSE_PIXELS] = inspect_source_pose_pixels(before, after, texture, texture)
        evidence = after[SOURCE_POSE_PIXELS]
        self.assertLess(evidence['reversedTorsoFraction'], .01)
        self.assertGreater(evidence['directTorsoFraction'], .98)
        snapshot = deepcopy([before, after])
        review = review_source_pose([before, after])
        self.assertEqual([before, after], snapshot)
        self.assertEqual(review['events'][0]['reason'], 'possible-shoulder-hip-endpoint-reversal')
        self.assertEqual(review['events'][0]['current']['sourcePtsMs'], 1033)
        # A direct match should win over a reversal hypothesis even at the same speed.
        after[SOURCE_POSE_PIXELS] = {**evidence, 'directTorsoFraction': .05, 'reversedTorsoFraction': 1.}
        self.assertEqual(review_source_pose([before, after])['counts'], {'corroborated': 1})
        after['shotId'] = 1
        self.assertEqual(review_source_pose([before, after])['events'], [])

    def test_retargeted_axis_is_checked_against_current_source_clock(self):
        points = [(50, 25), (70, 25), (52, 90), (68, 90)]
        frames = [frame(0, points), frame(1, points)]
        actors = [row['observations'][0] for row in frames]
        identity = np.eye(4).reshape(16).tolist()

        def pose(chest_y):
            chest = identity[:]
            chest[13] = chest_y
            return dict(jointMatrices=[identity, chest])

        clip = dict(frames=[pose(-30), pose(30)], sourceStartPtsMs=1000,
                    observationEvidence=[{}, {}], scoreThreshold=.45)
        rig = dict(joint_names=['root', 'chest'])
        coverage = dict(status='assessed', hipJoint='root', shoulderJoint='chest', intervals=[])
        source = review_source_pose(frames, actors)
        out = review_retargeted_pose(frames, actors, clip, rig, coverage, source)
        self.assertEqual(out['status'], 'review')
        row, = out['unsupportedRapidSteps']
        self.assertEqual(row['actionTimeMs'], 33)
        self.assertAlmostEqual(abs(row['signedRetargetedStepDeg']), 180.)
        self.assertEqual(row['signedSourceStepDeg'], 0.)

        # A high-confidence source direction that matches the target is distinguishable
        # from an unsupported change even when the old observation has no pixel evidence.
        frames[1] = frame(1, points[2:] + points[:2])
        actors[1] = frames[1]['observations'][0]
        source = review_source_pose(frames, actors)
        hot = review_retargeted_pose(frames, actors, clip, rig, coverage, source)
        self.assertEqual(source['counts'], {'unconfirmed': 1})
        self.assertEqual(hot['unsupportedRapidSteps'], [])


if __name__ == '__main__':
    unittest.main()
