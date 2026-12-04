from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.motion_reference import compile_observed_motion, compile_project_motion_overrides
from petgen.source_shots import assign_source_shots


class SourceShotsTest(unittest.TestCase):
    def test_abrupt_pose_edit_starts_new_shot_at_its_exposure(self):
        frames = []
        for index, (pts_ms, duration_ms, x) in enumerate([
            (1040, 33, 8), (1073, 17, 9), (1090, 33, 9),
            (1123, 38, 34), (1161, 17, 34), (1178, 33, 35),
        ]):
            image = np.full((64, 64, 3), 30, dtype=np.uint8)
            image[18:36, x:x + 18] = 230
            frames.append(SimpleNamespace(index=index + 20, pts_ms=pts_ms,
                                          duration_ms=duration_ms, rgb=image))
        clock = [(frame.index, frame.pts_ms, frame.duration_ms) for frame in frames]

        result = list(assign_source_shots(iter(frames)))

        self.assertEqual([frame.shot_id for frame in result], [0, 0, 0, 1, 1, 1])
        self.assertEqual([(frame.index, frame.pts_ms, frame.duration_ms) for frame in result], clock)
        self.assertTrue(all(before is after for before, after in zip(frames, result, strict=True)))

    def test_sustained_fast_motion_stays_in_one_shot(self):
        frames = []
        for x in range(0, 31, 5):
            image = np.full((64, 64, 3), 20, dtype=np.uint8)
            image[12:52, x:x + 30] = 220
            frames.append(SimpleNamespace(rgb=image))

        result = list(assign_source_shots(iter(frames)))

        self.assertEqual([frame.shot_id for frame in result], [0] * len(frames))

    def test_two_exposure_reference_retains_strong_cut(self):
        frames = [SimpleNamespace(rgb=np.full((64, 64, 3), value, dtype=np.uint8))
                  for value in (0, 100)]

        self.assertEqual([frame.shot_id for frame in assign_source_shots(iter(frames))], [0, 1])

    def test_saturated_rolling_flash_stays_in_shot_and_strong_edit_starts_next_shot(self):
        ramp = np.tile(np.arange(64, dtype=np.uint8) + 25, (64, 1))
        image = np.repeat(ramp[:, :, None], 3, axis=2)
        flash = image.copy()
        flash[16:] = np.minimum(image[16:].astype(np.int16) + 185, 255)
        edit = image[:, ::-1] + 140
        frames = [SimpleNamespace(rgb=rgb) for rgb in (image, flash, image, edit, edit)]

        self.assertEqual([frame.shot_id for frame in assign_source_shots(iter(frames))],
                         [0, 0, 0, 1, 1])

    def test_explicit_indices_split_across_source_shots_without_reselecting_actors(self):
        rest = np.array([[50., 50., 0.], [50., 30., 0.]])
        rig = dict(joint_names=["root", "head"], joint_parents=np.array([-1, 0]),
                   joint_rest=rest, joint_offsets=np.array([[50., 50., 0.], [0., -20., 0.]]))
        mapping = {"root": "shoulder_mid", "head": "head_top"}
        frames = []
        chosen = [1, 0, 0, 1]
        for n, (pts, duration) in enumerate(((1000, 17), (1017, 40), (1057, 33), (1090, 24))):
            shot = n // 2
            people = []
            for track, head_x in (("performer", 37 if shot else 60), ("other", 76)):
                people.append(dict(
                    actorTrackId=f"{track}-{shot}", inferenceKind="detected-person",
                    joints=[dict(name="shoulder_mid", x=50, y=50, score=1),
                            dict(name="head_top", x=head_x, y=30, score=1)],
                ))
            if chosen[n] == 1:
                people.reverse()
            frames.append(dict(index=20+n, shotId=shot, width=100, height=100,
                               sourceFrameId=f"source:{20+n}", ptsMs=pts, durationMs=duration,
                               detectionState="detected", observations=people))

        request = dict(actionId="motion.edit", observationReferenceId="reference",
                       jointMap=mapping, observationIndices=chosen, sampleMode="source-continuous")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "observation.json"
            path.write_text(json.dumps(dict(schema="petgen-motion-reference-v1", frames=frames)),
                            encoding="utf8")
            reference = dict(id="reference", role="motion", path=path.name,
                             characterId="hero", outfitId="coat",
                             sha256=sha256(path.read_bytes()).hexdigest())
            result = compile_project_motion_overrides(directory, dict(references=[reference]),
                                                      [request], rig, character_id="hero", outfit_id="coat")
        clip = result["actions"]["motion.edit"]
        self.assertEqual(clip["sourceSegments"], [
            dict(firstFrame=20, lastFrame=21, observationIndices=[1, 0]),
            dict(firstFrame=22, lastFrame=23, observationIndices=[0, 1]),
        ])
        self.assertEqual([row["clockMs"] for row in clip["frames"]], [1000, 1017, 1057, 1090, 1114])
        self.assertEqual([row["timeMs"] for row in clip["frames"]], [0, 17, 57, 90, 114])
        self.assertEqual([row["sourceFrameId"] for row in clip["frames"]],
                         ["source:20", "source:21", "source:22", "source:23", "source:23"])
        self.assertEqual(clip["observationEvidence"][2]["interpolationBreakBefore"], "source-shot-boundary")
        self.assertTrue(clip["frames"][2]["interpolationBreakBefore"])
        for shot in (0, 1):
            start = 2 * shot
            expected = compile_observed_motion(frames[start:start+2], rig, mapping,
                                               actor_track_id=f"performer-{shot}",
                                               sample_mode="source-continuous")
            self.assertEqual([row["jointMatrices"] for row in clip["frames"][start:start+2]],
                             [row["jointMatrices"] for row in expected["frames"][:-1]])
