from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.source_depth import BODY_LANDMARKS, MODEL_FILENAME, PoseDepth


class PoseDepthTest(unittest.TestCase):
    def setUp(self):
        self.opened = []
        self.image = np.zeros((400, 300, 3), np.uint8)
        screen = [SimpleNamespace(x=0., y=0., z=0., visibility=.96, presence=.99) for _ in range(33)]
        world = deepcopy(screen)
        pixels = {
            'left_shoulder': (180, 75), 'right_shoulder': (120, 75),
            'left_elbow': (215, 110), 'right_elbow': (101, 115),
            'left_wrist': (220, 150), 'right_wrist': (91, 139),
            'left_hip': (169, 188), 'right_hip': (135, 186),
            'left_knee': (182, 251), 'right_knee': (122, 280),
            'left_ankle': (211, 346), 'right_ankle': (118, 335),
        }
        joints = []
        for name, (x, y) in pixels.items():
            index = BODY_LANDMARKS[name]
            screen[index].x, screen[index].y = x/300, y/400
            world[index].x, world[index].y, world[index].z = (x-150)/300, (y-190)/400, -.2
            joints.append(dict(name=name, x=x, y=y, score=.9))
        joints.append(dict(name='left_hand_0', x=200, y=125, score=.9))
        self.observations = [dict(detectionId=0, actorTrackId='actor-4', bbox=[80, 40, 260, 370], joints=joints)]
        self.result = SimpleNamespace(pose_landmarks=[screen], pose_world_landmarks=[world])

        def detector_from_options(options):
            instance = SimpleNamespace(calls=[], closed=False)
            def detect(frame, timestamp):
                instance.calls.append(timestamp)
                return self.result
            instance.detect_for_video = detect
            instance.close = lambda: setattr(instance, 'closed', True)
            self.opened.append(instance)
            return instance

        self.depth = PoseDepth(SimpleNamespace(
            Image=lambda **kwargs: kwargs, ImageFormat=SimpleNamespace(SRGB=1),
            tasks=SimpleNamespace(BaseOptions=lambda **kwargs: kwargs, vision=SimpleNamespace(
                RunningMode=SimpleNamespace(VIDEO=2), PoseLandmarkerOptions=lambda **kwargs: kwargs,
                PoseLandmarker=SimpleNamespace(create_from_options=detector_from_options),
            ))), Path('fixture.task'))
        self.addCleanup(self.depth.close)

    def test_attaches_supported_body_world_depth_without_replacing_pixels_or_hands(self):
        before = deepcopy(self.observations)
        result = self.depth.attach(self.image, 17, self.observations, shot_id=0)
        self.assertEqual(result['state'], 'estimated')
        self.assertFalse(result['measuredDepth'])
        updated = self.observations[0]
        self.assertEqual(updated.pop('worldDepthEvidence'), result)
        for joint in updated['joints'][:-1]:
            self.assertEqual(joint.pop('worldXYZ')[2], -.2)
            self.assertEqual(joint.pop('worldScore'), .9)
        self.assertEqual(self.observations, before)

    def test_skips_absent_or_ambiguous_subjects_without_guessing(self):
        before = deepcopy(self.observations)
        self.assertEqual(self.depth.attach(self.image, -5, deepcopy(self.observations))['state'], 'timestamp-negative')
        self.assertEqual(self.depth.attach(self.image, 0, [])['state'], 'no-observations')
        self.assertEqual(self.depth.attach(self.image, 0, self.observations*2)['state'], 'ambiguous-observations')
        self.assertFalse(self.opened)
        self.result.pose_landmarks *= 2
        self.result.pose_world_landmarks *= 2
        self.assertEqual(self.depth.attach(self.image, 0, self.observations)['state'], 'ambiguous-landmark-poses')
        self.assertEqual(self.observations, before)

    def test_cut_restarts_tracker_and_same_shot_preserves_original_clock(self):
        self.depth.attach(self.image, 900, deepcopy(self.observations), shot_id=7)
        repeated = self.depth.attach(self.image, 900, deepcopy(self.observations), shot_id=7)
        self.assertEqual(repeated['state'], 'timestamp-not-increasing')
        skipped = self.depth.attach(self.image, 10, deepcopy(self.observations), shot_id=9)
        self.assertEqual(skipped['state'], 'estimated')
        self.assertTrue(self.opened[0].closed)
        self.assertEqual([d.calls for d in self.opened], [[900], [10]])

    def test_refuses_misaligned_world_pose(self):
        for joint in self.observations[0]['joints']:
            joint['x'] += 130
        before = deepcopy(self.observations)
        self.assertEqual(self.depth.attach(self.image, 17, self.observations)['state'], 'body-alignment-failed')
        self.assertEqual(before, self.observations)

    def test_optional_cache_disables_missing_models_and_rejects_changed_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(PoseDepth.from_cache(root=root))
            with self.assertRaisesRegex(RuntimeError, '--pose-depth'):
                PoseDepth.from_cache(required=True, root=root)
            file = root/'models'/'pose-depth'/MODEL_FILENAME
            file.parent.mkdir(parents=True)
            file.write_bytes(b'truncated')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                PoseDepth.from_cache(root=root)


if __name__ == '__main__':
    unittest.main()
