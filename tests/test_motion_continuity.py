from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from test_auto_wrist_binding import _fixture
from petgen.motion_continuity import guard_motion_continuity
from petgen.rig import forward_kinematics


def _test_motion():
    model, rig, mapping, descriptor = _fixture(False)
    rig["joint_rest"] = rig["joint_rest"].astype(float)
    offsets = rig["joint_rest"].copy()
    offsets[1:] -= offsets[rig["joint_parents"][1:]].copy()
    rig["joint_offsets"] = offsets
    rig["bone_lengths"] = np.linalg.norm(offsets, axis=1)
    frames, selected = [], []
    controls, observations = [], []
    for index in range(14):
        source_id = f"source:{index}"
        time = 1000 * index / 30
        frames.append({"sourceFrameId": source_id, "detectionState": "detected"})
        joints = [{"name": name, "x": x, "y": y, "score": score} for name, x, y, score in (
            ("left_shoulder", 30, 12, .95), ("right_shoulder", 10, 12, .95),
            ("left_wrist", 32 + index, 19, .95),
            ("right_wrist", 7 - index, 18, .30 if index == 10 else .95),
        )]
        selected.append({"actorTrackId": "performer", "joints": joints, "worldDepthEvidence": True})
        for rows, depth in ((controls, False), (observations, True)):
            local = np.repeat(np.eye(3)[None], len(rig["joint_names"]), axis=0)
            angle = -.02 * index
            if depth:
                angle += .70 if index == 5 else -.35
            local[3] = Rotation.from_rotvec([0., 0., angle]).as_matrix()
            positions, rotation = forward_kinematics(rig, local)
            matrix = np.repeat(np.eye(4)[None], len(rig["joint_names"]), axis=0)
            matrix[:, :3, :3] = rotation
            matrix[:, :3, 3] = positions
            rows.append({"sourceFrameId": source_id, "sourcePtsMs": time, "timeMs": time,
                         "localRotations": local.tolist(),
                         "jointMatrices": matrix.transpose(0, 2, 1).reshape(-1, 16).tolist()})
    for rows in (controls, observations):
        rows.append({**rows[-1], "timeMs": 1000 * len(frames) / 30})
    evidence = [{"sourceFrameId": frame["sourceFrameId"], "inferenceKind": "detected-person"} for frame in frames]
    return ({"frames": controls, "observationEvidence": evidence},
            {"frames": observations, "observationEvidence": [dict(row, worldEstimatedDepthJoints=["C"]) for row in evidence]},
            frames, selected, rig, model, mapping, descriptor)


def test_guard_reduces_new_reversal_and_keeps_source_clock_and_unobserved_pose():
    args = _test_motion()
    baseline, fitted = args[:2]
    result, report = guard_motion_continuity(*args)
    assert report["strongReversalsByPass"][0] > 0
    assert report["strongReversalsByPass"][-1] == 0
    assert report["checkedYawCount"] == 48
    assert report["changedSourceFrames"] > 0
    assert report["attemptedSourceFrames"] == report["revertedToBaselineSourceFrames"] + report["changedSourceFrames"]
    assert report["estimatedDepthJointSamples"] == report["changedSourceFrames"]
    assert report["weakSourceObservationsBySide"] == {"left": 0, "right": 1}
    assert result["frames"][10]["jointMatrices"] == baseline["frames"][10]["jointMatrices"]
    assert result["observationEvidence"][10] == baseline["observationEvidence"][10]
    assert result["frames"][-1]["jointMatrices"] == result["frames"][-2]["jointMatrices"]
    assert [row["timeMs"] for row in result["frames"]] == [row["timeMs"] for row in fitted["frames"]]
    assert [row["sourceFrameId"] for row in result["frames"]] == [row["sourceFrameId"] for row in fitted["frames"]]


def test_guard_uses_2d_when_the_registered_palm_surface_is_transparent():
    baseline, fitted, frames, selected, rig, model, mapping, descriptor = _test_motion()
    model = deepcopy(model)
    model["texture"][38:, 30:, 3] = 0
    result, report = guard_motion_continuity(baseline, fitted, frames, selected, rig, model, mapping, descriptor)
    assert result == baseline
    assert report["reason"] == "opaque-distal-hand-surface-required"
