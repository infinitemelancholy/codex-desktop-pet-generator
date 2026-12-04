from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.leg_pair_tracking import SourceLegPairTracking


def observe(feet, *, split=False):
    rgb = np.random.default_rng(49).integers(0, 256, size=(128, 144, 3), dtype=np.uint8)
    frames = []
    for index in range(17):
        joints = [dict(name=f'{side}_{part}', x=float(x + offset), y=float(y), score=.85)
                  for side, x in zip(('left', 'right'), feet, strict=True)
                  for part, offset, y in (
                      ('knee', 0, 46), ('ankle', 0, 76), ('big_toe', -5, 86),
                      ('small_toe', 2, 86), ('heel', 3, 79))]
        frames.append(dict(sourceFrameId=f'frame:{index}', ptsMs=33. * index, durationMs=33.,
                           shotId=1 if split and index >= 8 else 0, detectionState='detected',
                           observations=[dict(joints=joints, inferenceKind='detected-person',
                                              actorTrackId='performer')]))
    return frames, rgb


def analyze(frames, rgb):
    tracker = SourceLegPairTracking()
    for frame in frames:
        tracker.observe(rgb, frame)
    return tracker.finish(frames)


class SourceLegPairTest(unittest.TestCase):
    def test_two_pixel_anchored_legs_recover_one_duplicate_and_its_toes(self):
        frames, rgb = observe((38, 98))
        actor = frames[8]['observations'][0]
        for joint in actor['joints']:
            if joint['name'].startswith('left_'):
                joint['x'] += 60.

        result = analyze(frames, rgb)

        self.assertEqual(result['changedFrames'], 1)
        self.assertEqual(result['events'][0]['kind'], 'two-legs-on-one-image-track')
        joints = {joint['name']: joint for joint in actor['joints']}
        self.assertEqual(joints['right_ankle']['x'], 98.)
        self.assertAlmostEqual(joints['left_ankle']['x'], 38., places=2)
        self.assertAlmostEqual(joints['left_big_toe']['x'], 33., places=2)
        self.assertAlmostEqual(joints['left_small_toe']['x'], 40., places=2)

    def test_existing_toe_points_follow_bilateral_label_swap(self):
        frames, rgb = observe((38, 98))
        actor = frames[8]['observations'][0]
        for joint in actor['joints']:
            joint['x'] += 60. if joint['name'].startswith('left_') else -60.
            if joint['name'] == 'right_big_toe':
                joint['score'] = .28

        result = analyze(frames, rgb)

        self.assertEqual(result['changedFrames'], 1)
        self.assertEqual(result['events'][0]['kind'], 'bilateral-label-permutation')
        self.assertEqual(actor['joints'], frames[7]['observations'][0]['joints'])
        corroborated_toe = next(joint for joint in result['events'][0]['joints']
                               if joint['name'] == 'left_big_toe')
        self.assertEqual(corroborated_toe['observedScore'], .28)
        self.assertEqual(corroborated_toe['neighborScores'], [.85, .85])

    def test_close_feet_and_a_cut_remain_unchanged(self):
        frames, rgb = observe((61, 67))
        original = deepcopy(frames)
        self.assertEqual(analyze(frames, rgb)['changedFrames'], 0)
        self.assertEqual(frames, original)

        frames, rgb = observe((38, 98), split=True)
        for joint in frames[8]['observations'][0]['joints']:
            if joint['name'].startswith('left_'):
                joint['x'] += 60.
        original = deepcopy(frames)
        self.assertEqual(analyze(frames, rgb)['changedFrames'], 0)
        self.assertEqual(frames, original)


if __name__ == '__main__':
    unittest.main()
