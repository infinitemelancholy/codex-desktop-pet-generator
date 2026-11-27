import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.motion_reference import compile_observed_motion, compile_project_motion_overrides


class OverheadRetargetTest(unittest.TestCase):
    def setUp(self):
        self.mapping = {
            "chest": "shoulder_mid", "head": ["left_eye", "right_eye"],
            "nearShoulder": "left_shoulder", "nearElbow": "left_elbow", "nearWrist": "left_wrist",
            "farShoulder": "right_shoulder", "farElbow": "right_elbow", "farWrist": "right_wrist",
        }

    def target(self, limb_length):
        names = np.array(list(self.mapping))
        parents = np.array([-1, 0, 0, 2, 3, 0, 5, 6])
        rest = np.array([[50, 50, 0], [50, 31, 0],
                         [45, 50, 0], [45, 50 + limb_length, 0], [45, 50 + 2 * limb_length, 0],
                         [55, 50, 0], [55, 50 + limb_length, 0], [55, 50 + 2 * limb_length, 0]], float)
        offsets = rest.copy()
        offsets[1:] -= rest[parents[1:]]
        rig = dict(joint_names=names, joint_parents=parents, joint_rest=rest, joint_offsets=offsets)
        # The face includes a forward-facing head surface and a lower hair lock.
        vertices = np.array([[34, 23, 10], [68, 23, 10], [50, 48, 10],
                             [39, 34, 8], [47, 34, 8], [43, 50, 8]], float)
        model = dict(positions=vertices, skin_joints=np.ones((6, 1), int),
                     skin_weights=np.ones((6, 1)), triangles=np.array([[0, 1, 2], [3, 4, 5]]))
        return rig, model

    def source(self, *, explicit_top=True):
        frames = []
        for i, (wrist_y, wrist_score, ambiguous) in enumerate([
            (19, 1., False), (46, 1., False), (19, .2, False), (19, 1., True),
        ]):
            landmarks = {
                "left_eye": (47, 31), "right_eye": (53, 31),
                "shoulder_mid": (50, 50),
                "left_shoulder": (45, 50), "left_elbow": (45, 36), "left_wrist": (45, wrist_y),
                "right_shoulder": (55, 50), "right_elbow": (55, 62), "right_wrist": (55, 70),
            }
            if explicit_top:
                landmarks["head_top"] = (50, 25)
            person = dict(inferenceKind="detected-person", identityAmbiguous=ambiguous, actorTrackId="hero",
                          joints=[dict(name=name, x=point[0], y=point[1],
                                       score=wrist_score if name == "left_wrist" else 1.)
                                  for name, point in landmarks.items()])
            frames.append(dict(index=i, shotId=0, width=100, height=100, sourceFrameId=f"source:{i}",
                               ptsMs=100 + i * 33, durationMs=33, detectionState="detected",
                               observations=[person]))
        return frames

    def normal_override(self, frames, rig, model, **settings):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "observation.json"
            path.write_text(json.dumps(dict(schema="petgen-motion-reference-v1", frames=frames)))
            reference = dict(id="source", path=path.name, role="motion", characterId="hero", outfitId="coat",
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            output = compile_project_motion_overrides(tmp, dict(references=[reference]), [
                dict(actionId="motion.calibrate", observationReferenceId="source", jointMap=self.mapping,
                     observationIndices=[0] * len(frames), sampleMode="source-continuous", **settings)],
                rig, character_id="hero", outfit_id="coat", model=model)
        clip = output["actions"]["motion.calibrate"]
        report = output["motionOverrideReport"][0]["wristReachPreflight"]
        return clip, report

    def test_normal_preflight_distinguishes_proportions_and_leaves_all_poses_unchanged(self):
        frames = self.source()
        for size, finding in ((6., "fixed-length-reach-shortfall"), (21., "wrist-over-head-geometry")):
            with self.subTest(limb_length=size):
                rig, model = self.target(size)
                clip, report = self.normal_override(frames, rig, model)
                expected = compile_observed_motion(frames, rig, self.mapping,
                    observation_indices=[0] * len(frames), sample_mode="source-continuous")
                self.assertEqual(clip["frames"], expected["frames"])
                self.assertEqual(report["counts"]["elevatedWristSamples"], 1)
                self.assertEqual(report["elevated"][0]["sourceFrameId"], "source:0")
                self.assertEqual(report["elevated"][0]["finding"], finding)
                self.assertEqual(report["elevated"][0]["anchor"], "observed-head-top")
                self.assertFalse(report["automaticPoseChanges"])
                self.assertEqual(report["reviewSourceFrameIds"], ["source:0"] if size == 6 else [])
                self.assertEqual(report["counts"]["headOcclusionRiskSamples"], int(size == 6))

    def test_missing_target_geometry_reports_eye_proxy_without_guessing_clearance(self):
        rig, _ = self.target(10)
        _, report = self.normal_override(self.source(explicit_top=False), rig, None)
        self.assertEqual(report["targetGeometry"], "head-branch-geometry-unavailable")
        self.assertEqual(report["counts"]["targetMeasuredSamples"], 0)
        self.assertEqual(report["elevated"][0]["anchor"], "one-eye-span-above-upper-eye-proxy")
        self.assertNotIn("targetWristClearanceModelUnits", report["elevated"][0])
        self.assertEqual(report["reviewSourceFrameIds"], ["source:0"])


    def test_authored_reach_remains_a_clearance_with_fixed_length_counterfactual(self):
        rig, model = self.target(6.)
        clip, report = self.normal_override(self.source(), rig, model,
            sourcePoseCorrections=[dict(sourceFrameId="source:0", localPositionDeltas={"nearElbow": [0, 40, 0]})],
            sourcePoseStretchChildren={"nearShoulder": "nearElbow"})
        peak = report["elevated"][0]
        self.assertEqual(report["measurementStage"], "compiled-pose-after-authored-corrections")
        self.assertEqual(peak["finding"], "wrist-over-head-geometry")
        self.assertGreater(peak["targetWristClearanceModelUnits"], 0)
        self.assertGreater(peak["fixedLengthBestVerticalShortfallModelUnits"], 0)
        self.assertEqual(peak["targetWristXYZ"], clip["frames"][0]["jointMatrices"][4][12:15])
        self.assertEqual(report["reviewSourceFrameIds"], [])

    def test_no_elevated_wrist_skips_target_geometry(self):
        frames = self.source()[1:2]
        rig, _ = self.target(6.)
        _, report = self.normal_override(frames, rig, {})
        self.assertEqual(report["targetGeometry"], "no-elevated-wrist-samples")
        self.assertEqual(report["counts"]["observedWristSamples"], 2)
        self.assertEqual(report["reviewSourceFrameIds"], [])


if __name__ == "__main__":
    unittest.main()
