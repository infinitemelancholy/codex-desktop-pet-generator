from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.wrist_binding import derive_wrist_binding


def _fixture(with_palms):
    # Mirrored source names and arbitrary target names are intentional.
    names = ["origin", "cranium", "A", "B", "C", "D", "E", "F"]
    parents = [-1, 0, 0, 2, 3, 0, 5, 6]
    rest = [[24, 40, 0], [24, 15, 0], [15, 24, 0], [12, 32, 0], [9, 40, 0],
            [34, 24, 0], [36, 32, 0], [39, 40, 0]]
    mapping = dict(cranium=["left_eye", "right_eye"],
                   A="right_shoulder", B="right_elbow", C="right_wrist",
                   D="left_shoulder", E="left_elbow", F="left_wrist")
    supports = [4, 7]
    if with_palms:
        names += ["G", "H"]
        parents += [4, 7]
        rest += [[8, 42, 0], [40, 42, 0]]
        mapping.update(G="right_hand_9", H="left_hand_9")
        supports = [8, 9]
    positions = np.array([[19, 13, 2], [29, 13, 2], [24, 19, 2], [6, 42, 0], [9, 42, 0], [7, 44, 0],
                          [38, 42, 0], [42, 42, 0], [41, 44, 0], [20, 3, 2], [30, 3, 2], [25, 5, 2]])
    texture = np.full((48, 48, 4), 255, dtype=np.uint8)
    texture[:8, :, 3] = 0
    model = dict(positions=positions, source_uv=positions[:, :2], texture=texture,
                 triangles=np.arange(12).reshape(4, 3), face_owners=np.array([4, 1, 2, 5]),
                 semantic_known_faces=np.ones(4, dtype=bool),
                 skin_joints=np.repeat([1, *supports, 1], 3)[:, None],
                 skin_weights=np.ones((12, 1)))
    rig = dict(joint_names=names, joint_rest=np.array(rest), joint_parents=np.array(parents))
    descriptor = dict(imageSize=[48, 48], parts=[
        {"kind": "face", "owner": 4}, {"kind": "sleeve", "owner": 1},
        {"kind": "arm", "owner": 2}, {"kind": "hair", "owner": 5},
    ], gazeFeatures=[dict(irisCenter=[20.5 / 48, 15.5 / 48], ownerId=4),
                     dict(irisCenter=[28.5 / 48, 15.5 / 48], ownerId=4)])
    return model, rig, mapping, descriptor


@pytest.mark.parametrize("with_palms", [False, True])
def test_bind_registered_wrist_or_palm_without_target_joint_names(with_palms):
    bound, report = derive_wrist_binding(*_fixture(with_palms))
    assert report["status"] == "derived"
    assert report["targetHeadJoint"] == "cranium"
    assert report["targetEyeCenter"] == [24, 15]
    assert [arm["chain"] for arm in report["arms"]] == [["D", "E", "F"], ["A", "B", "C"]]
    assert [arm["sampledJoint"] for arm in report["arms"]] == (["H", "G"] if with_palms else ["F", "C"])
    assert [arm["outwardSign"] for arm in bound["arms"]] == [1, -1]
    assert all(len(arm["handOffsets"]) == 3 for arm in bound["arms"])
    assert bound["headFaceMask"].tolist() == [True, False, False, False]


def test_transparent_arm_and_unregistered_head_remain_unavailable():
    model, rig, mapping, descriptor = _fixture(False)
    model["texture"][38:, 30:, 3] = 0
    bound, report = derive_wrist_binding(model, rig, mapping, descriptor)
    assert bound is None and report["reason"] == "opaque-distal-hand-surface-required"
    model["semantic_known_faces"][0] = False
    bound, report = derive_wrist_binding(model, rig, mapping, descriptor)
    assert bound is None and report["reason"] == "opaque-owned-head-faces-required"


def test_indirect_arm_chain_and_missing_registered_eyes_remain_unavailable():
    model, rig, mapping, descriptor = _fixture(False)
    rig["joint_parents"][4] = 2
    bound, report = derive_wrist_binding(model, rig, mapping, descriptor)
    assert bound is None and report["reason"] == "two-mapped-direct-arm-chains-required"
    rig["joint_parents"][4] = 3
    descriptor["gazeFeatures"] = []
    bound, report = derive_wrist_binding(model, rig, mapping, descriptor)
    assert bound is None and report["reason"] == "two-registered-face-eyes-required"
