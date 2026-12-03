"""Gate optional arm depth on the final motion's wrist and skinned palm."""

import numpy as np
from scipy.spatial.transform import Rotation

from .rig_motion import observed_wrist_bindings
from .wrist_binding import _spread_samples

_YAW_DEGREES = np.arange(48) * 7.5
_YAW_RADIANS = np.deg2rad(_YAW_DEGREES)
_YAW_BASES = np.zeros((len(_YAW_DEGREES), 3, 2))
_YAW_BASES[:, 0, 0] = np.cos(_YAW_RADIANS)
_YAW_BASES[:, 2, 0] = np.sin(_YAW_RADIANS)
_YAW_BASES[:, 1, 1] = 1.


def _palm_probe(model, visible_vertices, rig, wrist, elbow, palm_joint):
    positions = model["positions"][visible_vertices]
    skin = model["skin_joints"][visible_vertices]
    weights = model["skin_weights"][visible_vertices]
    rest = rig["joint_rest"]
    axis = rest[wrist] - rest[elbow]
    offsets = positions - rest[wrist]
    majority = ((skin == palm_joint) * weights).sum(axis=1) >= .5
    distal = majority & (offsets @ axis > 0) & (np.linalg.norm(offsets, axis=1) <= .75 * np.linalg.norm(axis))
    points, ids = np.unique(positions[distal], axis=0, return_index=True)
    if len(points) < 3:
        return None
    sampled = _spread_samples(points, 42)
    indices = np.flatnonzero(distal)[ids[np.flatnonzero((points[:, None] == sampled).all(axis=2).any(axis=1))]]
    return skin[indices], weights[indices], positions[indices, None] - rest[skin[indices]]


def _source_wrist(source_frames, selected, side, elapsed):
    landmarks = ("left_shoulder", "right_shoulder", side + "_wrist")
    points = np.full((len(selected), len(landmarks), 2), np.nan)
    trusted = np.zeros(len(selected), dtype=bool)
    matched = trusted.copy()
    for index, (frame, actor) in enumerate(zip(source_frames, selected, strict=True)):
        if not actor or actor.get("identityAmbiguous") or frame["detectionState"] != "detected":
            continue
        joints = {joint["name"]: joint for joint in actor["joints"]}
        if all(joints.get(name, {}).get("score", 0.) >= .55 for name in landmarks):
            points[index] = [[joints[name]["x"], joints[name]["y"]] for name in landmarks]
            trusted[index] = True
            matched[index] = bool(actor.get("worldDepthEvidence"))
    span = np.linalg.norm(points[:, 0] - points[:, 1], axis=1)
    relative = points[:, 2] - points[:, 0 if side == "left" else 1]
    velocity = np.diff(relative, axis=0) / elapsed[:, None] / np.maximum((span[:-1] + span[1:])[:, None] * .5, 8.)
    cosine, speed = _turns(velocity)
    stable = trusted[:-2] & trusted[1:-1] & trusted[2:] & (cosine > .50) & (speed > .15)
    return stable, matched


def _turns(velocity):
    incoming, outgoing = velocity[..., :-1, :], velocity[..., 1:, :]
    before = np.linalg.norm(incoming, axis=-1)
    after = np.linalg.norm(outgoing, axis=-1)
    cosine = (incoming * outgoing).sum(axis=-1) / np.maximum(before * after, 1e-12)
    return cosine, np.minimum(before, after)


def _projected_turns(poses, arm, elapsed):
    shoulder, _, wrist = arm["chain"]
    skin, weights, offsets = arm["palm"]
    affine = poses[:, skin]
    points = np.einsum("fvijk,vik->fvij", affine[..., :3, :3], offsets) + affine[..., :3, 3]
    palm = (points * weights[None, ..., None]).sum(axis=2).mean(axis=1)
    reference = poses[:, shoulder, :3, 3]
    scale = elapsed[:, None] * arm["forearm"]
    return tuple(_turns(np.einsum("td,vdk->vtk", np.diff(point - reference, axis=0) / scale, _YAW_BASES))
                 for point in (poses[:, wrist, :3, 3], palm))


def _find_reversals(poses, arms, elapsed, continuity):
    hits = set()
    for side, arm in arms.items():
        (old_wrist, _), (old_palm, _) = arm["referenceTurns"]
        (new_wrist, wrist_speed), (new_palm, palm_speed) = _projected_turns(poses, arm, elapsed)
        bad = (arm["stable"] & continuity & (old_wrist > 0.) & (old_palm > 0.)
               & (new_wrist < -.50) & (new_palm < -.50)
               & (np.minimum(wrist_speed, palm_speed) > 1.5))
        hits.update((int(index) + 1, side) for index in np.flatnonzero(bad.any(axis=0)))
    return hits


def _attenuate(weights, times, index, arm, baseline, fitted, labels):
    wrist = arm["chain"][-1]
    first, last = max(0, index - 1), min(len(times) - 1, index + 1)
    extra = fitted[first:last + 1, wrist, :3, 3] - baseline[first:last + 1, wrist, :3, 3]
    # Ramp back at the same source-clock scale used for wrist clearance.
    radius = max(.10, .045 + np.linalg.norm(extra, axis=1).max() / (4. * arm["forearm"]))
    distance = np.maximum(0., np.maximum(times[first] - times, times - times[last]))
    u = np.clip(distance / radius, 0., 1.)
    same_span = labels == labels[index]
    weights[same_span] *= .5 - .5 * np.cos(np.pi * u[same_span])


def _compose(baseline, local, difference, rig, arms, weights):
    correction = difference.copy()
    for side, arm in arms.items():
        correction[:, arm["descendants"]] *= weights[side][:, None, None]
    rotations = local @ Rotation.from_rotvec(correction.reshape(-1, 3)).as_matrix().reshape(local.shape)
    poses = baseline.copy()
    # The frozen rig's parents precede their children. Evaluate FK in batch
    # with fixed offsets and retain the unaltered root translations.
    for joint, parent in enumerate(rig["joint_parents"]):
        if parent < 0:
            poses[:, joint, :3, :3] = rotations[:, joint]
        else:
            orientation = poses[:, parent, :3, :3]
            poses[:, joint, :3, :3] = orientation @ rotations[:, joint]
            poses[:, joint, :3, 3] = poses[:, parent, :3, 3] + orientation @ rig["joint_offsets"][joint]
    return poses, rotations


def guard_motion_continuity(baseline, fitted, source_frames, selected_observations, rig, model, joint_map, descriptor):
    """Choose final arm depth against an already-compiled 2D control.

    Both clips already include ordinary wrist clearance. The caller supplies
    the same selected actors used to compile the clips, with None for a hold.
    A continuous ramp can change only arm rigids. Rejected spans return to the
    2D clip at existing source discontinuities, retaining the original time.
    """
    required = {"positions", "triangles", "face_owners", "semantic_known_faces",
                "source_uv", "texture", "skin_joints", "skin_weights"}
    chains = observed_wrist_bindings(rig, joint_map)
    attempted = sum(old["jointMatrices"] != new["jointMatrices"]
                    for old, new in zip(baseline["frames"][:-1], fitted["frames"][:-1], strict=True))
    unavailable = dict(status="unavailable", attemptedSourceFrames=attempted, changedSourceFrames=0)
    if (not chains or descriptor is None or model is None or not required <= model.keys()
            or model["texture"].shape[-1] != 4):
        return baseline, dict(unavailable, reason="registered-arm-surface-required")

    old, new = baseline["frames"], fitted["frames"]
    old_evidence, new_evidence = baseline.get("observationEvidence", ()), fitted.get("observationEvidence", ())
    identity = lambda frame: (frame["sourceFrameId"], frame["sourcePtsMs"], frame["timeMs"],
                              frame.get("interpolationBreakBefore", False))
    if (len(old) != len(source_frames) + 1 or len(source_frames) != len(selected_observations)
            or list(map(identity, old)) != list(map(identity, new))
            or old[-1]["sourceFrameId"] != old[-2]["sourceFrameId"]):
        raise ValueError("Arm continuity needs aligned source frames and a terminal exposure hold")
    times = np.asarray([row["timeMs"] for row in old[:-1]], dtype=float) / 1000
    elapsed = np.diff(times)
    if not np.all(elapsed > 0.):
        raise ValueError("Arm continuity needs strictly increasing source times")
    cut = np.array([False] + [
        old[i].get("interpolationBreakBefore", False)
        or source_frames[i - 1].get("shotId") != source_frames[i].get("shotId")
        or (selected_observations[i - 1] or {}).get("actorTrackId")
        != (selected_observations[i] or {}).get("actorTrackId")
        for i in range(1, len(source_frames))])
    labels = np.cumsum(cut)
    continuity = ~cut[1:-1] & ~cut[2:]
    matrices = [np.asarray([row["jointMatrices"] for row in frames[:-1]])
                .reshape(len(times), -1, 4, 4).transpose(0, 1, 3, 2)
                for frames in (old, new)]
    base, target = matrices
    local, incoming = (np.asarray([row["localRotations"] for row in frames[:-1]]) for frames in (old, new))

    owners = [part["owner"] for part in descriptor["parts"] if part["kind"].lower() in ("arm", "sleeve", "hand", "palm")]
    triangles = model["triangles"]
    texture = model["texture"]
    size = np.asarray(texture.shape[:2][::-1])
    pixel = np.rint(model["source_uv"][triangles].mean(axis=1)).astype(int)
    interior = np.all((pixel >= 0) & (pixel < size), axis=1)
    pixel = pixel.clip(0, size - 1)
    opaque = texture[pixel[:, 1], pixel[:, 0], 3] >= 128
    faces = interior & opaque & model["semantic_known_faces"] & np.isin(model["face_owners"], owners)
    vertices = np.unique(triangles[faces])
    names, parents = list(rig["joint_names"]), rig["joint_parents"]
    arms = {}
    for side, (shoulder, elbow, wrist) in chains.items():
        palms = [index for index, name in enumerate(names)
                 if parents[index] == wrist and isinstance(joint_map.get(name), str)
                 and joint_map[name].startswith(side + "_hand_")]
        if len(palms) > 1 or (not palms and np.any(parents == wrist)):
            return baseline, dict(unavailable, reason="unbound-wrist-descendants", sourceSide=side)
        palm = _palm_probe(model, vertices, rig, wrist, elbow, palms[0] if palms else wrist)
        if palm is None:
            return baseline, dict(unavailable, reason="opaque-distal-hand-surface-required", sourceSide=side)
        descendants = {shoulder}
        for joint, parent in enumerate(parents):
            if parent in descendants:
                descendants.add(joint)
        stable, matched = _source_wrist(source_frames, selected_observations, side, elapsed)
        arm = dict(chain=(shoulder, elbow, wrist), palm=palm, descendants=sorted(descendants),
                   stable=stable, matched=matched, forearm=np.linalg.norm(rig["joint_offsets"][wrist]))
        arm["referenceTurns"] = _projected_turns(base, arm, elapsed)
        arms[side] = arm

    relative = (local.swapaxes(-1, -2) @ incoming).reshape(-1, 3, 3)
    difference = Rotation.from_matrix(relative).as_rotvec().reshape(local.shape[:2] + (3,))
    weights = {side: np.ones(len(times)) for side in arms}
    for side, arm in arms.items():
        for index in np.flatnonzero(~arm["matched"]):
            _attenuate(weights[side], times, index, arm, base, target, labels)
    hits = _find_reversals(target, arms, elapsed, continuity)
    reversal_counts = [len(hits)]
    for _ in range(2):
        for index, side in sorted(hits):
            _attenuate(weights[side], times, index, arms[side], base, target, labels)
        poses, rotations = _compose(base, local, difference, rig, arms, weights)
        hits = _find_reversals(poses, arms, elapsed, continuity)
        reversal_counts.append(len(hits))
        if not hits:
            break

    rejected = np.isin(labels, [labels[index] for index, _ in hits])
    changed = ~rejected & np.any(np.abs(poses - base) > 1e-8, axis=(1, 2, 3))
    rows, evidence = [], []
    name_to_index = {name: index for index, name in enumerate(names)}
    held = []
    for i, (old_row, new_row) in enumerate(zip(old[:-1], new[:-1], strict=True)):
        if old_evidence and "heldFromSourceFrameId" in old_evidence[i]:
            held.append(i)
            rows.append(old_row)
            evidence.append(old_evidence[i])
        elif changed[i]:
            rows.append({**new_row, "localRotations": rotations[i].tolist(),
                         "jointMatrices": poses[i].transpose(0, 2, 1).reshape(-1, 16).tolist()})
            if old_evidence:
                accepted_joints = []
                for name in new_evidence[i].get("worldEstimatedDepthJoints", ()):
                    joint = name_to_index[name]
                    parent = parents[joint]
                    if np.linalg.norm((poses[i, joint, :3, 3] - poses[i, parent, :3, 3])
                                      - (base[i, joint, :3, 3] - base[i, parent, :3, 3])) > 1e-8:
                        accepted_joints.append(name)
                if accepted_joints:
                    evidence.append(dict(old_evidence[i], worldEstimatedDepthJoints=accepted_joints))
                else:
                    evidence.append(old_evidence[i])
        else:
            rows.append(old_row)
            if old_evidence:
                evidence.append(old_evidence[i])
    if held:
        final_poses = {row["sourceFrameId"]: row for row in rows}
        for index in held:
            pose = final_poses[evidence[index]["heldFromSourceFrameId"]]
            rows[index] = {**rows[index], "localRotations": pose["localRotations"], "jointMatrices": pose["jointMatrices"]}
    rows.append({**new[-1], "localRotations": rows[-1]["localRotations"],
                 "jointMatrices": rows[-1]["jointMatrices"]})
    attempted_mask = np.any(np.abs(target - base) > 1e-8, axis=(1, 2, 3))
    report = dict(status="guarded", checkedYawCount=len(_YAW_DEGREES), strongReversalsByPass=reversal_counts,
                  attemptedSourceFrames=int(attempted_mask.sum()),
                  revertedToBaselineSourceFrames=int((attempted_mask & ~changed).sum()),
                  changedSourceFrames=int(changed.sum()), revertedSourceFrames=int(rejected.sum()),
                  heldSourceFrames=len(held),
                  estimatedDepthJointSamples=sum(len(row.get("worldEstimatedDepthJoints", ())) for row in evidence),
                  weakSourceObservationsBySide={side: int((~arm["matched"]).sum()) for side, arm in arms.items()})
    return {**fitted, "frames": rows, **({"observationEvidence": evidence} if old_evidence else {})}, report
