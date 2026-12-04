from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.motion_reference import compile_observed_motion
from petgen.torso_direction import summarize_torso_direction
from petgen.torso_pair_2d import LANDMARKS, TORSO_FLOW_KEY, check_torso_flow, collect_torso_flow_support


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


    def test_earlier_anchor_support_is_bounded_and_stops_at_actor_break(self):
        texture = np.random.default_rng(13).integers(0, 255, (128, 128, 3), dtype=np.uint8)
        points = [(57, 32), (75, 32), (48, 74), (66, 74)]
        frames = []
        for index in range(4):
            joints = [dict(name=name, x=x + 2 * index, y=y,
                           score=.35 if index and name == 'right_shoulder' else .9)
                      for name, (x, y) in zip(LANDMARKS, points, strict=True)]
            frames.append(dict(index=index, sourceFrameId=f'source:{index}', ptsMs=60 * index,
                               durationMs=60, shotId=0, width=128, height=128,
                               detectionState='detected',
                               observations=[dict(actorTrackId='actor', inferenceKind='detected-person', joints=joints)]))
        for i, (before, after) in enumerate(zip(frames[:-1], frames[1:], strict=True)):
            link = check_torso_flow(before, after, np.roll(texture, 2 * i, axis=1),
                                    np.roll(texture, 2 * (i + 1), axis=1))
            self.assertIsNotNone(link)
            before[TORSO_FLOW_KEY] = link

        supported = collect_torso_flow_support(frames)
        self.assertEqual(set(supported), {1, 2})
        self.assertEqual(supported[2]['anchorFrameIds'], ['source:0'])
        self.assertEqual(supported[2]['previousSourceFrameId'], 'source:1')
        self.assertEqual(supported[1]['sourceScore'], .35)
        frames[1]['observations'][0]['actorTrackId'] = 'new-actor'
        self.assertEqual(collect_torso_flow_support(frames), {})


if __name__ == '__main__':
    unittest.main()
