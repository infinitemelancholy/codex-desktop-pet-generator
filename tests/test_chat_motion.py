import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.chat import _foreground_track
from petgen.vrm_dance import _support_track
from petgen.vrm_export import frame_count
from petgen.vrm_reference_motion import _steady_directions


class ChatMotionTest(unittest.TestCase):
    def test_edge_visitors_do_not_override_a_continuous_dancer(self):
        def person(track, x):
            names = ['left_hip', 'right_hip', 'left_shoulder', 'left_knee', 'left_ankle']
            return dict(actorTrackId=track, inferenceKind='detected-person', bbox=[x-10, 10, x+10, 90],
                        joints=[dict(name=k, x=x, y=40, score=.8) for k in names])

        rows = [dict(sourceFrameId=str(i), shotId=0, width=100, height=100,
                     observations=[person('lead', 45+i%2), person('visitor', 6)][::(-1)**i])
                for i in range(12)]
        self.assertEqual(_foreground_track(rows), ('lead', {str(i): i%2 for i in range(12)}))
        rows[5]['observations'][0] = person('visitor', 44)
        self.assertIsNone(_foreground_track(rows))
        for i, row in enumerate(rows):
            row['observations'][1-i%2] = person('other', 70)
        self.assertIsNone(_foreground_track(rows))

    def test_float32_source_end_does_not_add_a_frame(self):
        self.assertEqual(frame_count(float(np.float32(149 / 30)), 60), 298)
        self.assertEqual(frame_count(30., 60), 1800)
        self.assertEqual(frame_count(4.968, 60), 299)

    def test_weight_transfer_follows_only_the_supporting_foot(self):
        feet = np.column_stack((np.linspace(0, .1, 31), np.linspace(.2, 0, 31)))
        contacts = np.column_stack((np.ones(31), np.zeros(31)))
        travel = _support_track(np.zeros(31), feet, contacts, np.full(30, 1/30))
        self.assertLess(np.ptp(travel + feet[:, 0]), np.ptp(feet[:, 0]))
        feet[:, 1] = 0
        same_support = _support_track(np.zeros(31), feet, contacts, np.full(30, 1/30))
        np.testing.assert_allclose(same_support, travel)
        no_contact = _support_track(np.zeros(31), feet, contacts * 0, np.full(30, 1/30))
        np.testing.assert_allclose(no_contact, 0)

    def test_projected_elbow_does_not_wind_around_shoulder(self):
        rig = dict(joint_parents=np.array([-1]), joint_names=['leftUpperArm'])
        angle = np.r_[np.zeros(4), np.linspace(0, 360, 6), np.full(4, 360.)]
        poses = Rotation.from_euler('z', angle, degrees=True).as_matrix()[:, None]
        result = _steady_directions(poses, np.arange(len(angle))*1000/30, rig)
        excursion = np.arctan2(result[:, 0, 1, 0], result[:, 0, 0, 0])
        self.assertLess(np.max(np.abs(excursion)), np.pi / 2)
