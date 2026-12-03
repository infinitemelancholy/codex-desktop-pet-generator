"""Derive wrist visibility inputs from registered target geometry."""

import numpy as np

from .rig_motion import observed_wrist_bindings


def _spread_samples(points, count):
    """Sample the physical surface, independent of mesh vertex ordering."""
    points = np.unique(points, axis=0)
    if len(points) <= count:
        return points
    center = points.mean(axis=0)
    first = int(np.argmin(np.sum((points - center) ** 2, axis=1)))
    samples = [points[first]]
    distance = np.sum((points - samples[-1]) ** 2, axis=1)
    for _ in range(count - 1):
        samples.append(points[np.argmax(distance)])
        distance = np.minimum(distance, np.sum((points - samples[-1]) ** 2, axis=1))
    return np.asarray(samples)


def derive_wrist_binding(model, rig, joint_map, descriptor):
    """Return the internal solver binding and a JSON-ready diagnostic."""
    chains = observed_wrist_bindings(rig, joint_map)
    if len(chains) != 2:
        return None, dict(status="unavailable", reason="two-mapped-direct-arm-chains-required")
    names = list(rig["joint_names"])
    head_candidates = [i for i, name in enumerate(names)
                       if (mapped := joint_map.get(name)) == "nose"
                       or isinstance(mapped, list) and set(mapped) == {"left_eye", "right_eye"}]
    if len(head_candidates) != 1:
        return None, dict(status="unavailable", reason="unambiguous-mapped-head-joint-required")
    if descriptor is None or model is None or not {
        "positions", "triangles", "face_owners", "semantic_known_faces", "source_uv",
        "texture", "skin_joints", "skin_weights",
    } <= model.keys():
        return None, dict(status="unavailable", reason="registered-owner-skin-and-source-texture-required")
    size = np.asarray(descriptor["imageSize"])
    texture = model["texture"]
    if texture.shape != (size[1], size[0], 4):
        return None, dict(status="unavailable", reason="registered-rgba-source-texture-required")
    parts = {p["owner"]: p["kind"].lower() for p in descriptor["parts"]}
    eyes = descriptor.get("gazeFeatures", [])
    if (len(eyes) != 2 or any(parts.get(eye.get("ownerId")) not in {"face", "head"}
                              or "irisCenter" not in eye for eye in eyes)):
        return None, dict(status="unavailable", reason="two-registered-face-eyes-required")
    eye_uv = np.asarray([eye["irisCenter"] for eye in eyes], dtype=float)
    if eye_uv.shape != (2, 2) or not np.isfinite(eye_uv).all() or np.any((eye_uv <= 0) | (eye_uv >= 1)):
        return None, dict(status="unavailable", reason="registered-eye-outside-source")
    eye_points = eye_uv * size - .5
    eye_pixels = np.rint(eye_points).astype(int)
    if np.any(texture[eye_pixels[:, 1], eye_pixels[:, 0], 3] < 128):
        return None, dict(status="unavailable", reason="registered-eye-on-transparent-source")
    eye_center = eye_points.mean(axis=0)
    eye_span = float(np.linalg.norm(eye_points[0] - eye_points[1]))
    if eye_span < 1 or abs(eye_points[0, 0] - eye_points[1, 0]) <= abs(eye_points[0, 1] - eye_points[1, 1]):
        return None, dict(status="unavailable", reason="separate-frontal-eye-anchors-required")

    triangles = model["triangles"]
    owners = model["face_owners"]
    sampled = np.rint(model["source_uv"][triangles].mean(axis=1)).astype(int)
    in_image = np.all((sampled >= 0) & (sampled < size), axis=1)
    sampled = sampled.clip(0, size - 1)
    opaque = in_image & (texture[sampled[:, 1], sampled[:, 0], 3] >= 128)
    registered = model["semantic_known_faces"] & opaque
    head_owners = sorted(owner for owner, kind in parts.items() if kind in {"head", "face", "hair"})
    head_mask = registered & np.isin(owners, head_owners)
    if not set(eye["ownerId"] for eye in eyes) <= set(owners[head_mask]):
        return None, dict(status="unavailable", reason="opaque-owned-head-faces-required")
    hand_owners = [owner for owner, kind in parts.items() if kind in {"hand", "palm", "arm", "sleeve"}]
    hand_vertices = np.unique(triangles[registered & np.isin(owners, hand_owners)])
    positions = model["positions"][hand_vertices]
    skin = model["skin_joints"][hand_vertices]
    weights = model["skin_weights"][hand_vertices]
    parents = rig["joint_parents"]
    rest = rig["joint_rest"]
    arms, arm_diagnostics = [], []
    for side, (shoulder, elbow, wrist) in chains.items():
        source_prefix = f"{side}_hand_"
        palm_joints = [i for i, name in enumerate(names) if parents[i] == wrist
                       and isinstance(joint_map.get(name), str)
                       and joint_map[name].startswith(source_prefix)]
        if len(palm_joints) > 1:
            return None, dict(status="unavailable", reason="ambiguous-mapped-palm-joint", sourceSide=side)
        if not palm_joints and np.any(parents == wrist):
            return None, dict(status="unavailable", reason="unbound-wrist-descendants", sourceSide=side)
        support = palm_joints[0] if palm_joints else wrist
        majority = ((skin == support) * weights).sum(axis=1) >= .5
        axis = rest[wrist] - rest[elbow]
        length = np.linalg.norm(axis)
        # A hand patch must extend beyond the wrist, with a two-dimensional
        # surface near the wrist. This excludes forearm-only skin influence.
        offsets = positions[majority] - rest[wrist]
        distal = offsets[(offsets @ axis > 0) & (np.linalg.norm(offsets, axis=1) <= .75 * length)]
        samples = _spread_samples(distal, 42)
        if len(samples) < 3 or np.linalg.matrix_rank(samples - samples.mean(axis=0), tol=.01 * length) < 2:
            return None, dict(status="unavailable", reason="opaque-distal-hand-surface-required", sourceSide=side)
        sign = int(np.sign(rest[shoulder, 0] - eye_center[0]))
        if sign == 0 or (rest[wrist, 0] - eye_center[0]) * sign <= 0:
            return None, dict(status="unavailable", reason="unclear-target-arm-side", sourceSide=side)
        chain = [names[joint] for joint in (shoulder, elbow, wrist)]
        arms.append(dict(chain=chain, sourceShoulder=f"{side}_shoulder", sourceWrist=f"{side}_wrist",
                         sourceHandPrefix=source_prefix, outwardSign=sign, handOffsets=samples.tolist(),
                         minimumSideMargin=.8 * eye_span, maximumBelowFace=1.25 * eye_span))
        arm_diagnostics.append(dict(chain=chain, sourceSide=side, sampledJoint=names[support],
                                    sampleCount=len(samples), usesMappedPalm=bool(palm_joints)))
    if arms[0]["outwardSign"] == arms[1]["outwardSign"]:
        return None, dict(status="unavailable", reason="target-arms-not-on-opposite-sides")
    raster = np.maximum(1, np.rint(size * min(1., 256 / size.max())).astype(int)).tolist()
    binding = dict(imageSize=size.tolist(), rasterSize=raster, headOwners=head_owners,
                   headFaceMask=head_mask, targetHeadJoint=names[head_candidates[0]],
                   targetEyeCenter=eye_center.tolist(), sourceEyes=["left_eye", "right_eye"],
                   additionalViewYawDegrees=[-22.5, 22.5], arms=arms, automaticBinding=True)
    diagnostic = dict(status="derived", targetHeadJoint=binding["targetHeadJoint"],
                      targetEyeCenter=binding["targetEyeCenter"], headOwners=head_owners,
                      opaqueHeadFaceCount=int(head_mask.sum()), rasterSize=raster, arms=arm_diagnostics)
    return binding, diagnostic
