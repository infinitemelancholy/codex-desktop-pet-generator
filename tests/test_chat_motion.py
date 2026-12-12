import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.chat import _foreground_track
from petgen.vrm_dance import _space_steps, _support_track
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

    def test_joined_feet_and_crossed_feet_use_different_axes(self):
        rig = dict(joint_names=['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot',
                               'rightUpperLeg', 'rightLowerLeg', 'rightFoot'],
                   joint_rest=np.array([[0, 0, 0], [.1, 0, 0], [.1, .35, 0], [.1, .7, 0],
                                        [-.1, 0, 0], [-.1, .35, 0], [-.1, .7, 0]]),
                   foot_boxes=np.array([[[0, 0, 0], [.085, .08, .12]]]*2))
        count = 33
        worlds = np.tile(np.eye(3), (count, 7, 1, 1))
        worlds[:, 1:3] = Rotation.from_euler('z', .18).as_matrix()
        worlds[:, 4:6] = Rotation.from_euler('z', -.18).as_matrix()
        ankles = np.tile([[2., 100.], [-2., 98.]], (count, 1, 1))
        ankles[12:21, 0, 0] = -20.
        _space_steps(worlds, rig, ankles, 100., np.zeros((count, 2)), 1/30)
        left, right = worlds[:, 1] @ [0, .7, 0], worlds[:, 4] @ [0, .7, 0]
        gap = left-right+[.2, 0, 0]
        self.assertGreater(gap[0, 0], .17)
        self.assertLess(gap[16, 0], 0)
        self.assertGreater(gap[16, 2], .2)
        np.testing.assert_allclose(np.linalg.norm(left, axis=1), .7)
        np.testing.assert_allclose(np.linalg.norm(right, axis=1), .7)

    def test_turned_shoe_corners_clear_during_a_short_approach(self):
        names = ['hips'] + [s+b for s in ('left','right') for b in ('UpperLeg','LowerLeg','Foot')]
        rig = dict(joint_names=names,
                   joint_rest=np.array([[0,0,0]] + [[x,y,0] for x in (.08,-.08) for y in (0.,.3,.6)]),
                   foot_boxes=np.array([[[0.,0.,0.],[.04,.05,.10]]]*2))
        count = 17
        worlds = np.tile(np.eye(3), (count, len(names), 1, 1))
        turn = Rotation.from_euler('y', np.linspace(-.82, .82, count)).as_matrix()
        worlds[:, [3,6]] = turn[:, None]
        ankles = np.tile([[8., 100.], [-8., 100.]], (count, 1, 1))
        _space_steps(worlds, rig, ankles, 100., np.ones((count,2)), 1/30, toe_out=False)
        separation = .16 + ((worlds[:,1]-worlds[:,4]) @ [0,.6,0])[:,0]
        corners = 2*(np.abs(turn[:,0]) @ [.04,.05,.10])
        self.assertTrue(np.all(separation >= corners))
        np.testing.assert_allclose(worlds[:,3], turn)
        np.testing.assert_allclose(worlds[:,6], turn)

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
