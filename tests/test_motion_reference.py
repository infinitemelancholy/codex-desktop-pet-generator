from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.motion_reference import (_apply_reference_translation, _compile_source_segments,
                                     associate_tracks, compile_observed_motion)
from petgen.hand_targets import apply_hand_targets, apply_pose_corrections
from petgen.rig import rotation_between
from petgen.wrist_clearance import _limit_gesture_offsets, _source_constraints


class MotionReferenceTest(unittest.TestCase):
    def test_wrist_clearance_selects_actor_indices_relative_to_each_source_segment(self):
        frames = [dict(sourceFrameId=str(i)) for i in (48, 49, 50, 51)]
        actor = dict(joints=[], actorTrackId="solo")
        observations = [dict(index=i, sourceFrameId=str(i), observations=[actor],
                             detectionState="detected") for i in (48, 49, 50, 51)]
        spec = dict(arms=[], sourceEyes=["eye"], sourceSegments=[
            dict(firstFrame=48, lastFrame=49, observationIndices=[0, 0]),
            dict(firstFrame=50, lastFrame=51, actorTrackId="solo")])
        _, _, cuts = _source_constraints(frames, observations, spec)
        self.assertEqual(cuts.tolist(), [0, 0, 1, 1])

    def test_additional_wrist_motion_respects_variable_source_clock_and_gesture_boundaries(self):
        times = np.array([0., 12., 48., 91., 120., 134.])
        offsets = np.array([[8, 1, 2], [35, 1, 9], [-33, 8, 3], [18, 3, 1], [9, 4, 3], [38, 5, 1]], float)
        _limit_gesture_offsets(offsets, times, max_speed=80.)
        np.testing.assert_equal(offsets[[0, -1]], 0.)
        self.assertTrue(np.all(np.linalg.norm(np.diff(offsets, axis=0), axis=1) <= .08*np.diff(times) + 1e-9))
        self.assertGreater(np.linalg.norm(offsets[2]), 0.)

    def test_painted_palm_keeps_its_width_and_follows_the_held_contact(self):
        names = ['root','head','shoulder','elbow','wrist','palm']
        rest = np.array([[0,0,0],[0,-1,0],[-2,0,0],[-3,2,0],[-4,4,0],[-4,5,0]], dtype=float)
        parents = np.array([-1,0,0,2,3,4])
        offsets = rest.copy()
        offsets[1:] -= rest[parents[1:]]
        rig = dict(joint_names=names, joint_parents=parents, joint_rest=rest, joint_offsets=offsets)
        matrices = np.tile(np.eye(4), (len(names),1,1))
        matrices[:, :3, 3] = rest
        # The old wrist normal points sideways. A hand registered upward on
        # screen must turn its painted palm and its fingertips together.
        matrices[4:, :3, :3] = rotation_between([0,0,1],[1,0,0])
        poses = [dict(sourceFrameId=key, jointMatrices=matrices.transpose(0,2,1).reshape(-1,16).tolist())
                 for key in ('visible','tail','tail')]
        clip = dict(frames=poses, observationEvidence=[
            dict(sourceFrameId='visible', inferenceKind='detected-person'),
            dict(sourceFrameId='tail', inferenceKind='held-last-pose', heldFromSourceFrameId='visible')])
        apply_hand_targets(clip, rig, dict(head='head',chains={'left':names[2:]},frames=[
            dict(sourceFrameId='visible',hands={'left':dict(point=[-2,-1], direction=[0,-1],strength=1.,inFront=True)})]))
        for frame in poses:
            world = np.array(frame['jointMatrices']).reshape(-1,4,4).transpose(0,2,1)
            np.testing.assert_allclose(world[4,:3,:3], world[5,:3,:3], atol=1e-9)
            np.testing.assert_allclose(world[5,:3,2], [0,0,1], atol=1e-9)
            np.testing.assert_allclose(world[5,:3,3], [-2,-1,0], atol=1e-9)
            self.assertEqual(frame['expression']['foregroundLeftHand'], 1.)
        apply_pose_corrections(clip, rig, [dict(sourceFrameId='visible',localRotations={},
                                               expression={'foregroundLeftSleeve': 1.})])
        self.assertEqual([x['expression']['foregroundLeftSleeve'] for x in poses], [1.,1.,1.])
        self.assertEqual([x['sourceFrameId'] for x in poses], ['visible','tail','tail'])

    def test_long_exposure_preserves_actor_but_long_detection_gap_does_not(self):
        person = dict(bbox=[0, 0, 20, 30])
        frames = [
            dict(shotId=0, ptsMs=1080, durationMs=800, observations=[person]),
            dict(shotId=0, ptsMs=1880, durationMs=120, observations=[person]),
            dict(shotId=0, ptsMs=2000, durationMs=600, observations=[]),
            dict(shotId=0, ptsMs=2600, durationMs=120, observations=[person]),
        ]
        observations = [row["observations"] for row in associate_tracks(frames)]
        self.assertEqual(observations[0][0]["actorTrackId"], observations[1][0]["actorTrackId"])
        self.assertNotEqual(observations[1][0]["actorTrackId"], observations[3][0]["actorTrackId"])

    def test_explicit_observation_index_resolves_track_ambiguity(self):
        rig = {
            "joint_names": np.array(["root", "tip"]),
            "joint_parents": np.array([-1, 0]),
            "joint_rest": np.array([[0., 0., 0.], [1., 0., 0.]]),
            "joint_offsets": np.array([[0., 0., 0.], [1., 0., 0.]]),
        }
        pose = dict(actorTrackId="actor-0", inferenceKind="detected-person", identityAmbiguous=True,
                    joints=[dict(name="shoulder", x=20, y=20, score=1),
                            dict(name="wrist", x=20, y=30, score=1)])
        frame = dict(shotId=0, ptsMs=1080, durationMs=800, sourceFrameId="source:1",
                     detectionState="detected", observations=[pose])
        mapping = dict(root="shoulder", tip="wrist")
        with self.assertRaisesRegex(ValueError, "explicit per-frame observation indices"):
            compile_observed_motion([frame], rig, mapping, actor_track_id="actor-0")
        clip = compile_observed_motion([frame], rig, mapping, observation_indices=[0])
        self.assertTrue(clip["observationEvidence"][0]["identityAmbiguous"])
        self.assertEqual([row["timeMs"] for row in clip["frames"]], [0, 800])
        self.assertEqual([row["clockMs"] for row in clip["frames"]], [1080, 1880])
        np.testing.assert_allclose(clip["frames"][0]["jointMatrices"][1][12:15], [0, 1, 0], atol=1e-9)

    def test_short_joint_observation_gap_uses_source_timing(self):
        rig = {
            "joint_names": np.array(["root", "tip"]),
            "joint_parents": np.array([-1, 0]),
            "joint_rest": np.array([[0., 0., 0.], [1., 0., 0.]]),
            "joint_offsets": np.array([[0., 0., 0.], [1., 0., 0.]]),
        }
        frames = []
        for index, (time, duration, tip, score) in enumerate([
            (0, 20, (30, 20), 1), (20, 60, (20, 20), 0), (80, 40, (20, 30), 1),
            (120, 120, (20, 20), 0), (240, 40, (10, 20), 1),
        ]):
            pose = dict(actorTrackId="actor-0", inferenceKind="detected-person",
                        joints=[dict(name="shoulder", x=20, y=20, score=1),
                                dict(name="wrist", x=tip[0], y=tip[1], score=score)])
            frames.append(dict(shotId=0, ptsMs=time, durationMs=duration, sourceFrameId=f"source:{index}",
                               detectionState="detected", observations=[pose]))
        clip = compile_observed_motion(frames, rig, dict(root="shoulder", tip="wrist"),
                                       actor_track_id="actor-0")
        self.assertEqual(clip["sampleMode"], "hold")
        self.assertEqual([row["timeMs"] for row in clip["frames"]], [0, 20, 80, 120, 240, 280])
        self.assertEqual(clip["observationEvidence"][1]["interpolatedParentRotations"], ["root"])
        self.assertNotIn("interpolatedParentRotations", clip["observationEvidence"][3])
        np.testing.assert_allclose(clip["frames"][1]["jointMatrices"][1][12:15],
                                   [np.cos(np.pi / 8), np.sin(np.pi / 8), 0], atol=1e-9)
        np.testing.assert_allclose(clip["frames"][3]["jointMatrices"][1][12:15], [0, 1, 0], atol=1e-9)

        # Switch to a second shot and retain its last exposure through an empty tail.
        for i, row in enumerate(frames):
            row.update(index=10+i, shotId=int(i>=2))
        frames[-1].update(shotId=2, observations=[], detectionState='none')
        segments = [dict(firstFrame=10,lastFrame=11,actorTrackId='actor-0'),
                    dict(firstFrame=12,lastFrame=13,actorTrackId='actor-0',observationIndices=[0,0]),
                    dict(firstFrame=14,lastFrame=14,mode='hold-last')]
        multi = _compile_source_segments(frames, segments, rig, dict(root="shoulder",tip="wrist"),
                                         sample_mode='source-continuous')
        self.assertEqual([row['timeMs'] for row in multi['frames']], [0,20,80,120,240,280])
        self.assertTrue(multi['frames'][2]['interpolationBreakBefore'])
        self.assertEqual(multi['frames'][-2]['jointMatrices'], multi['frames'][-3]['jointMatrices'])
        self.assertEqual(multi['observationEvidence'][-1]['heldFromSourceFrameId'], 'source:3')
        _apply_reference_translation(multi, [dict(sourceFrameId='source:3', xy=[3.25, -2.5])])
        root_positions = [row['jointMatrices'][0][12:15] for row in multi['frames']]
        self.assertEqual(root_positions[-3:], [[3.25, -2.5, 0.]] * 3)
        self.assertEqual(root_positions[0], [0., 0., 0.])
        # A dancer enters after two empty source exposures, then leaves at the end.
        for row in frames[:2]:
            row.update(observations=[], detectionState='none')
        segments[0] = dict(firstFrame=10, lastFrame=11, mode='hold-last')
        entered = _compile_source_segments(frames, segments, rig, dict(root="shoulder", tip="wrist"),
                                           sample_mode='source-continuous')
        self.assertEqual([row['timeMs'] for row in entered['frames']], [0,20,80,120,240,280])
        self.assertEqual([row['heldFromSourceFrameId'] for row in entered['observationEvidence'][:2]],
                         ['source:2'] * 2)
        self.assertEqual([row['inferenceKind'] for row in entered['observationEvidence'][:2]], ['held-first-pose'] * 2)
        _apply_reference_translation(entered, [dict(sourceFrameId='source:2', xy=[4., 2.])])
        self.assertEqual([row['jointMatrices'] for row in entered['frames'][:3]], [entered['frames'][2]['jointMatrices']] * 3)
        with self.assertRaisesRegex(ValueError, 'cover the final'):
            _compile_source_segments(frames, segments[:-1], rig, dict(root="shoulder",tip="wrist"))

    def test_observed_shoulder_span_overrides_branch_aim_and_preserves_arm_direction(self):
        names = ['chest', 'neck', 'clavicle', 'leftShoulder', 'rightShoulder', 'rightElbow']
        rest = np.array([[0, 0, 0], [0, -2, 0], [-1, 0, 0], [-2, 0, 0],
                         [2, 0, 0], [4, 0, 0]], dtype=float)
        parents = np.array([-1, 0, 0, 2, 0, 4])
        offsets = rest.copy()
        offsets[1:] -= rest[parents[1:]]
        rig = dict(joint_names=names, joint_parents=parents, joint_rest=rest, joint_offsets=offsets)
        points = dict(chest=(5, 5), neck=(5, 3), leftShoulder=(3, 3),
                      rightShoulder=(7, 7), rightElbow=(7, 9))
        frames = []
        for index in range(2):
            joints = [dict(name=name, x=x, y=y, score=0 if index and name == 'leftShoulder' else 1)
                      for name, (x, y) in points.items()]
            person = dict(actorTrackId='solo', inferenceKind='detected-person', joints=joints)
            frames.append(dict(shotId=0, detectionState='detected', sourceFrameId=str(index),
                               ptsMs=index * 40, durationMs=40, observations=[person]))
        options = dict(actor_track_id='solo', aim_children={'chest': 'neck'})
        mapping = {name: name for name in points}
        baseline = compile_observed_motion(frames, rig, mapping, **options)
        candidate = compile_observed_motion(frames, rig, mapping,
                                            aim_spans={'chest': ['leftShoulder', 'rightShoulder']}, **options)
        original, updated = [np.asarray(clip['frames'][0]['jointMatrices']) for clip in (baseline, candidate)]
        np.testing.assert_allclose(updated[4, 12:14] - updated[3, 12:14], np.sqrt(8), atol=1e-9)
        np.testing.assert_allclose(updated[4, :12], original[4, :12], atol=1e-9)
        np.testing.assert_allclose(updated[5, 12:14] - updated[4, 12:14], [0, 2], atol=1e-9)
        np.testing.assert_allclose(candidate['frames'][1]['jointMatrices'],
                                   baseline['frames'][1]['jointMatrices'], atol=1e-9)

    def test_forward_foreshortening_preserves_bone_length_and_clock(self):
        rig = dict(joint_names=['shoulder','wrist'], joint_parents=np.array([-1,0]),
                   joint_rest=np.array([[0.,0.,0.],[10.,0.,0.]]),
                   joint_offsets=np.array([[0.,0.,0.],[10.,0.,0.]]))
        frames = []
        for i in range(21):
            dx = 10 if i < 10 else 6
            person = dict(actorTrackId='solo', inferenceKind='detected-person',
                          joints=[dict(name='a',x=30,y=20,score=1),dict(name='b',x=30+dx,y=20,score=1)])
            frames.append(dict(width=80,height=80,shotId=0,detectionState='detected',
                               sourceFrameId=str(i),ptsMs=i*40,durationMs=40,observations=[person]))
        clip = compile_observed_motion(frames, rig, dict(shoulder='a',wrist='b'), actor_track_id='solo',
                                       forward_limb_chains=[['shoulder','wrist']])
        at = clip['frames'][-2]
        self.assertEqual(at['sourcePtsMs'], 800)
        self.assertEqual(clip['durationMs'],840)
        np.testing.assert_allclose(at['jointMatrices'][1][12:15], [6.,0.,8.], atol=1e-9)
        self.assertEqual(clip['observationEvidence'][-1]['depthState'], 'inferred-forward-weak-perspective')

    def test_confidence_dip_keeps_wrist_aim_within_each_source_shot(self):
        names = ['shoulder', 'elbow', 'wrist']
        rig = dict(joint_names=names, joint_parents=np.array([-1, 0, 1]),
                   joint_rest=np.array([[0., 0., 0.], [10., 0., 0.], [20., 0., 0.]]),
                   joint_offsets=np.array([[0., 0., 0.], [10., 0., 0.], [10., 0., 0.]]))
        frames = []
        for index in range(40):
            shot = int(index >= 20)
            sign = -1 if shot else 1
            elbow = 40 + sign * 10
            confidence = 1.
            if index in (9, 10):
                elbow = 40 - sign * 10
                confidence = .42 if index == 9 else .49
            scene = dict(actorTrackId='solo', inferenceKind='detected-person', joints=[
                dict(name='shoulder', x=40, y=20, score=1.),
                dict(name='elbow', x=elbow, y=20, score=confidence),
                dict(name='wrist', x=40 + sign * 20, y=21, score=1.)])
            frames.append(dict(index=index, sourceFrameId=str(index), ptsMs=index * 40,
                               durationMs=40, width=80, height=80, shotId=shot,
                               detectionState='detected', observations=[scene]))
        segments = [dict(firstFrame=0, lastFrame=19, actorTrackId='solo'),
                    dict(firstFrame=20, lastFrame=39, actorTrackId='solo')]
        clip = _compile_source_segments(frames, segments, rig, {name: name for name in names},
                                        sample_mode='source-continuous', forward_limb_chains=[names])
        matrices = np.asarray([row['jointMatrices'] for row in clip['frames']])
        wrist = matrices[:, 2, 12:15]
        self.assertTrue(np.all(wrist[8:12, 0] > 19.))
        self.assertTrue(np.all(matrices[8:12, 2, 0] > .9))
        self.assertLess(wrist[20, 0], -19.)
        self.assertTrue(clip['frames'][20]['interpolationBreakBefore'])
