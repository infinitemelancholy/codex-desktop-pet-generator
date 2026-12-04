from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.motion_reference import compile_observed_motion
from petgen.torso_direction import summarize_torso_direction
from petgen.torso_pair_2d import LANDMARKS, TORSO_FLOW_KEY, check_torso_flow


class SourceTorsoFlowTest(unittest.TestCase):
    def test_uses_native_pixels_and_keeps_inferred_direction_separate(self):
        texture = np.random.default_rng(81).integers(0, 255, (128, 128, 3), dtype=np.uint8)
        moved = np.roll(texture, 3, axis=1)
        points = [(57, 32), (75, 32), (48, 74), (66, 74)]
        frames = []
        for index, scores in enumerate(([.58, .35, .65, .65], [.9, .91, .9, .9])):
            joints = [dict(name=name, x=x + 3 * index, y=y, score=score)
                      for name, (x, y), score in zip(LANDMARKS, points, scores, strict=True)]
            actor = dict(actorTrackId='actor', inferenceKind='detected-person', joints=joints)
            frames.append(dict(index=index, sourceFrameId=f'source:{index}', ptsMs=10 + 33 * index,
                               durationMs=33, shotId=0, width=128, height=128,
                               detectionState='detected', observations=[actor]))
        first, second = frames
        support = check_torso_flow(first, second, texture, moved)
        self.assertIsNotNone(support)
        self.assertLess(support['centerErrorTorsoFraction'], .01)
        self.assertIsNone(check_torso_flow(first, second, texture, np.zeros_like(moved)))

        disputed = deepcopy(first)
        joints = disputed['observations'][0]['joints']
        # A unilateral left/right label error gives the source sides incompatible directions.
        joints[0]['x'], joints[1]['x'] = joints[1]['x'], joints[0]['x']
        self.assertIsNone(check_torso_flow(disputed, second, texture, moved))
        joints[2]['x'], joints[3]['x'] = joints[3]['x'], joints[2]['x']
        # Swapping both pairs preserves the midpoints and the projected direction.
        self.assertEqual(check_torso_flow(disputed, second, texture, moved), support)
        first[TORSO_FLOW_KEY] = support
        frozen = deepcopy(frames)
        joint_map = dict(root=['left_hip', 'right_hip'], chest=['left_shoulder', 'right_shoulder'])
        rig = dict(joint_names=['root', 'chest'], joint_parents=[-1, 0],
                   joint_offsets=[[0., 0., 0.], [0., -1., 0.]],
                   joint_rest=[[0., 0., 0.], [0., -1., 0.]])
        aim = {'root': 'chest'}
        options = dict(sample_mode='source-continuous', aim_children=aim)
        clip = compile_observed_motion(frames, rig, joint_map, **options)
        self.assertEqual(frames, frozen)
        row = clip['observationEvidence'][0]
        self.assertEqual(row['sourceTorsoDirectionSupport']['anchorFrameIds'], ['source:1'])
        self.assertEqual(row['jointObservations'][1]['state'], 'low-confidence')
        self.assertEqual(clip['frames'][0]['jointMatrices'], clip['frames'][1]['jointMatrices'])
        summary = summarize_torso_direction(clip, frames, rig, joint_map, aim_children=aim)
        self.assertEqual(summary['intervals'][0]['reason'], 'pixel-tracked-source-torso-direction')
        second['interpolationBreakBefore'] = True
        cut = compile_observed_motion(frames, rig, joint_map, **options)
        self.assertNotIn('sourceTorsoDirectionSupport', cut['observationEvidence'][0])
        self.assertTrue(cut['frames'][1]['interpolationBreakBefore'])


if __name__ == '__main__':
    unittest.main()
