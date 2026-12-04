"""Author fixed-length wrist corrections against a projected character silhouette.

Run python -m petgen.wrist_clearance with a frozen rig and its uncorrected
compiled clip. The binding JSON supplies imageSize and rasterSize as [width,
height], targetHeadJoint, targetEyeCenter as rest-image [x, y], headOwners,
sourceEyes as two landmark names, and the reviewed sourceSegments from the
motion override. Each of its two arms supplies chain, sourceShoulder,
sourceWrist, sourceHandPrefix, outwardSign, handOffsets in rest-model XYZ,
minimumSideMargin and maximumBelowFace in rest-model units.

Set the output list as motionOverrides[].sourcePoseCorrections for the
selected action in the usual build recipe. Face-contact protection requires
hand landmarks in the reviewed observations. A custom depth NPZ supplies
sourceFrameIds and [frame, height, width] headDepth in front camera space.
Optional additionalViewYawDegrees evaluates reviewed yaw angles using the
same skinned model head. The zero-degree raster is still the primary view.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from .rig import rotation_between, two_bone_ik
from .surface_depth import rasterize_nearest_depth


def _projected_depth_order(flat, projected, pixel, covered, head_depth, projection_scale):
    """Compare the nearest covered raster cell using its observed local footprint."""
    height, width = head_depth.shape
    ids = np.flatnonzero(covered)
    result = np.zeros(len(flat), dtype=bool)
    if not len(ids):
        return result

    x, y = pixel[ids].T
    depth = head_depth[y, x].astype(float, copy=False)
    center = projected[ids]
    lo = np.floor(center).astype(int)
    local = center - lo
    footprint = lo[:, None] + [[0, 0], [1, 0], [0, 1], [1, 1]]
    sx, sy = footprint.clip([0, 0], [width - 1, height - 1]).transpose(2, 0, 1)
    samples = head_depth[sy, sx]
    can_interpolate = np.isfinite(samples).all(axis=1)
    can_interpolate &= (footprint == np.stack((sx, sy), axis=-1)).all(axis=(1, 2))

    # The renderer maps model Z to window depth with a slope of -1/(8*extent).
    # Convert one representable depth step near zero model Z to model units.
    image_extent = np.max(np.array([width, height]) / np.abs(projection_scale))
    window_range = 8 * image_extent
    precision = np.spacing(np.float32(.5)) * window_range
    inside = np.flatnonzero(can_interpolate)
    a, b, c, d = samples[inside].T
    # A discontinuity may cross surfaces, so keep the nearest observed depth.
    planar = np.abs((d - c) - (b - a)) <= 4 * precision
    smooth = inside[planar]
    fx, fy = local[smooth].T
    depth[smooth] = a[planar] + (b[planar] - a[planar]) * fx + (c[planar] - a[planar]) * fy
    result[ids] = flat[ids, 2] > depth + precision
    return result


def projected_hand_visibility(points, head_depth, projection_scale, projection_offset, *, raster_depth=False):
    """Return the fractions of hand samples outside and unobscured by the head.

    XY projects by componentwise scale plus offset. Larger Z is nearer the
    camera. The depth raster uses negative infinity outside the silhouette.
    Out-of-frame samples count as hidden. Automatic binding may use the
    projected raster footprint and renderer depth precision.
    """
    layout = points.shape[:-1]
    flat = points.reshape(-1, 3)
    height, width = head_depth.shape
    projected = flat[:, :2] * projection_scale + projection_offset
    pixel = np.rint(projected).astype(int)
    clipped = pixel.clip([0, 0], [width - 1, height - 1])
    in_frame = np.all(pixel == clipped, axis=1)
    depth = head_depth[clipped[:, 1], clipped[:, 0]]
    outside = in_frame & np.isneginf(depth)
    if raster_depth:
        visible = outside | _projected_depth_order(
            flat, projected, clipped, in_frame & np.isfinite(depth), head_depth, projection_scale)
    else:
        visible = in_frame & (outside | (flat[:, 2] > depth + 6.))
    return outside.reshape(layout).mean(axis=-1), visible.reshape(layout).mean(axis=-1)


def _yaw_projector(yaw_degrees, image_size):
    """Map pose coordinates to the renderer's yaw camera coordinates."""
    cosine, sine = np.cos(np.deg2rad(yaw_degrees)), np.sin(np.deg2rad(yaw_degrees))
    basis = np.array([[cosine, 0., -sine], [0., 1., 0.], [sine, 0., cosine]])
    center = np.r_[(np.asarray(image_size) - 1.) * .5, 0.]
    shift = center - center @ basis

    def project(points):
        return points @ basis + shift

    return project


def fit_wrist_clearance(shoulder, elbow, wrist, lengths, hand_offsets, head_depth, *,
                        projection_scale, projection_offset, outward_sign, face_xy,
                        minimum_side_margin, maximum_below_face, previous_offset=None,
                        oblique_views=(), raster_depth=False):
    """Find a reachable wrist correction for one source-approved outward gesture.

    Positions and offsets are in the target pose coordinates. hand_offsets
    samples the existing hand in world orientation relative to the wrist.
    lengths are the two rest segment lengths. The caller authorizes changing
    the pose from source gesture evidence and declares the side and vertical
    limits in target units. The posed elbow guides the existing two-bone IK.

    oblique_views supplies additional (project, head raster) pairs in the
    same raster layout. They influence selection while the returned fractions
    continue to describe the front view.

    Return the wrist translation, the original (outside, visible) fractions
    and the candidate fractions. A sufficiently visible hand or an unresolved
    target returns a zero translation and the original fractions.
    """
    shoulder, elbow, wrist, lengths, hand_offsets, face_xy = (
        np.asarray(value, dtype=float) for value in
        (shoulder, elbow, wrist, lengths, hand_offsets, face_xy))
    depth = np.asarray(head_depth, dtype=float)
    projection_scale = np.asarray(projection_scale, dtype=float)
    projection_offset = np.asarray(projection_offset, dtype=float)
    if (any(value.shape != (3,) for value in (shoulder, elbow, wrist))
            or any(value.shape != (2,) for value in (lengths, face_xy, projection_scale, projection_offset))
            or hand_offsets.ndim != 2 or hand_offsets.shape[1:] != (3,) or not len(hand_offsets)
            or not all(np.isfinite(value).all() for value in
                       (shoulder, elbow, wrist, lengths, hand_offsets, face_xy, projection_scale, projection_offset))
            or np.any(lengths <= 0) or np.any(projection_scale == 0)
            or depth.ndim != 2 or not depth.size or np.isnan(depth).any() or np.isposinf(depth).any()
            or outward_sign not in (-1, 1)
            or not np.isfinite([minimum_side_margin, maximum_below_face]).all()
            or minimum_side_margin < 0):
        raise ValueError('Wrist clearance needs finite posed XYZ, positive lengths, hand samples, and a valid projected head')
    if previous_offset is not None:
        previous_offset = np.asarray(previous_offset, float)
        if previous_offset.shape != (3,) or not np.isfinite(previous_offset).all():
            raise ValueError('Previous wrist correction must be finite XYZ')

    def visibility(points):
        return projected_hand_visibility(points, depth, projection_scale, projection_offset, raster_depth=raster_depth)

    original_hand = (wrist + hand_offsets)[None]
    before = tuple(float(fraction[0]) for fraction in visibility(original_hand))
    before_views = np.array([before[1], *(
        projected_hand_visibility(project(original_hand), raster, projection_scale, projection_offset, raster_depth=raster_depth)[1][0]
        for project, raster in oblique_views)])
    clearance = before_views.min()
    if clearance >= .64:
        return np.zeros(3), before, before
    reach = lengths.sum()
    x, y, z = np.meshgrid(np.arange(.20, 1.001, .035), np.arange(-.92, -.22, .035),
                          np.arange(0., .72, .075), indexing='ij')
    candidates = np.column_stack((outward_sign * x.ravel(), y.ravel(), z.ravel())) * reach
    candidates = shoulder + candidates[np.linalg.norm(candidates, axis=1) <= .985 * reach]
    permitted = ((candidates[:, 0] - face_xy[0]) * outward_sign > minimum_side_margin)
    permitted &= candidates[:, 1] < face_xy[1] + maximum_below_face
    candidates = candidates[permitted]
    if not len(candidates):
        return np.zeros(3), before, before

    posed_hands = candidates[:, None] + hand_offsets
    outside, visible = visibility(posed_hands)
    wrist_outside, _ = visibility(candidates[:, None])
    delta = candidates - wrist
    displacement = np.linalg.norm(delta * [1., 1.38, .65], axis=1) / reach
    score = 1.12 * visible + .63 * outside + .60 * wrist_outside - .46 * displacement
    score += .12 * (candidates[:, 1] < face_xy[1] + .133 * reach)
    if previous_offset is not None:
        score -= .44 * np.linalg.norm(delta - previous_offset, axis=1) / reach

    allowed = np.arange(len(candidates))
    if oblique_views:
        visible_views = np.stack([visible, *(
            projected_hand_visibility(project(posed_hands), raster, projection_scale, projection_offset, raster_depth=raster_depth)[1]
            for project, raster in oblique_views)])
        worst_view = visible_views.min(axis=0)
        improved = worst_view >= max(.60, clearance + .15)
        # Keep a clear angle clear and avoid buying visibility by hiding the
        # same hand in another reviewed view. Allow one small sampling loss.
        retained = (visible_views >= np.minimum(before_views, .64)[:, None] - .025).all(axis=0)
        allowed = np.flatnonzero(improved & retained)
        score += .95 * worst_view + .35 * visible_views[1:].mean(axis=0)

    winner = None
    upper = elbow - shoulder
    for index in allowed[np.argsort(-score[allowed])[:20]]:
        target_elbow, _, reachable = two_bone_ik(shoulder, candidates[index], *lengths, elbow)
        aimed = target_elbow - shoulder
        drift = np.arccos(np.clip(upper @ aimed / (np.linalg.norm(upper) * lengths[0]), -1., 1.))
        if not reachable or drift > np.deg2rad(75):
            continue
        preference = score[index] - .19 * drift
        if winner is None or preference > winner[0]:
            winner = preference, index
    if winner is None or (not oblique_views and visible[winner[1]] < max(.60, before[1] + .15)):
        return np.zeros(3), before, before
    index = winner[1]
    return delta[index], before, (float(outside[index]), float(visible[index]))


def _source_constraints(frames, observations, spec):
    """Find outward high wrists and preserve observed hand contact with the face."""
    arms = spec['arms']
    selected = {}
    # An analyzed excerpt retains the original video's frame numbers.
    positions = {row.get('index', i): i for i, row in enumerate(observations)}
    for segment_id, segment in enumerate(spec['sourceSegments']):
        if segment.get('mode') == 'hold-last':
            continue
        first, last = positions[segment['firstFrame']], positions[segment['lastFrame']]
        for offset, observation in enumerate(observations[first:last + 1]):
            source_id = observation.get('sourceFrameId', first + offset)
            if 'observationIndices' in segment:
                actor = observation['observations'][segment['observationIndices'][offset]]
            else:
                actor = next((row for row in observation['observations']
                              if row.get('actorTrackId') == segment['actorTrackId']), None)
            selected[source_id] = (segment_id, observation, actor)
    eligible = np.zeros((len(frames), len(arms)), bool)
    automatic = spec.get('automaticBinding', False)
    protected = np.full_like(eligible, automatic)
    cuts = np.full(len(frames), -1)
    seen = set()
    for index, frame in enumerate(frames):
        frame_id = frame['sourceFrameId']
        if frame_id in seen or frame_id not in selected:
            continue
        seen.add(frame_id)
        segment_id, observation, actor = selected[frame_id]
        cuts[index] = segment_id
        if observation['detectionState'] != 'detected':
            continue
        if actor is None or automatic and (actor.get('identityAmbiguous') or actor.get('inferenceKind') != 'detected-person'):
            continue
        joints = {joint['name']: joint for joint in actor['joints']}
        if automatic:
            joints = {name: joint for name, joint in joints.items()
                      if 0 <= joint['x'] < observation['width'] and 0 <= joint['y'] < observation['height']}
        landmark_names = [arm['sourceShoulder'] for arm in arms] + spec['sourceEyes']
        if any(name not in joints or joints[name]['score'] < .5 for name in landmark_names):
            continue
        points = np.array([[joints[name]['x'], joints[name]['y']] for name in landmark_names])
        shoulders, eyes = points[:len(arms)], points[len(arms):]
        width = np.linalg.norm(shoulders[0] - shoulders[1])
        if width <= 8:
            continue
        face = eyes.mean(axis=0)
        eye_span = np.linalg.norm(eyes[0] - eyes[1])
        face_center = face - [0, .30 * eye_span]
        face_extent = np.maximum([1.35 * eye_span, 2.25 * eye_span], [.22 * width, .40 * width])
        for side, arm in enumerate(arms):
            wrist = joints.get(arm['sourceWrist'])
            if wrist is None or wrist['score'] < .6:
                continue
            if automatic and joints.get(arm['sourceHandPrefix'] + '9', {}).get('score', 0.) < .6:
                continue
            x, y = wrist['x'], wrist['y']
            hand = [wrist] + [joint for name, joint in joints.items()
                              if name.startswith(arm['sourceHandPrefix']) and joint['score'] >= .45]
            hand_xy = np.array([[point['x'], point['y']] for point in hand])
            protected[index, side] = (np.linalg.norm((hand_xy - face_center) / face_extent, axis=1) <= 1.).any()
            eligible[index, side] = (not protected[index, side] and (x - face[0]) * arm['outwardSign'] > .27 * width
                                     and y < shoulders[side, 1] - .25 * width and y < face[1] + .30 * width)
    return eligible, protected, cuts


def _limit_gesture_offsets(offsets, times_ms, max_speed):
    """Ease into and out of a continuous observed gesture on its source clock."""
    offsets[0] = 0.
    for i in range(1, len(offsets)):
        previous = offsets[i-1]
        step = max_speed * (times_ms[i] - times_ms[i-1]) / 1000.
        remaining = max_speed * (times_ms[-1] - times_ms[i]) / 1000.
        target = offsets[i]
        # Keep enough time to return to the unadjusted pose by the last sample.
        target *= min(1., remaining / max(np.linalg.norm(target), 1e-12))
        start = previous * min(1., remaining / max(np.linalg.norm(previous), 1e-12))
        available = max(0., step - np.linalg.norm(start - previous))
        delta = target - start
        offsets[i] = start + delta * min(1., available / max(np.linalg.norm(delta), 1e-12))


def compile_source_pose_corrections(model, clip, observations, spec, *, head_depth_at=None, raster_depth=False):
    """Return retarget recipe pose corrections and per-source-frame fit evidence.

    The spec binds two arm chains and source landmarks, source actor segments,
    the target rest eye XY, and the character's front projection. Each arm
    supplies rest XYZ hand samples relative to its wrist. The default occluder
    uses the model faces owned by headOwners. A custom head_depth_at callback
    receives the source frame ID and posed joint matrices and returns a raster
    in the same projection. A depth of negative infinity denotes empty pixels.
    Configured additional yaw views always use the same frozen skinned head.
    Use raster_depth for a binding derived from registered character art.
    """
    frames, names = clip['frames'], model['joint_names'].tolist()
    arms = spec['arms']
    chains = np.array([[names.index(name) for name in arm['chain']] for arm in arms])
    rest, parents = model['joint_rest'], model['joint_parents']
    if chains.shape != (2, 3) or not np.array_equal(parents[chains[:, 1:]], chains[:, :2]):
        raise ValueError('Wrist clearance needs two shoulder-to-elbow-to-wrist chains')
    lengths = np.linalg.norm(model['joint_offsets'][chains[:, 1:]], axis=2)
    hands = [np.asarray(arm['handOffsets'], dtype=float) for arm in arms]
    head_joint = names.index(spec['targetHeadJoint'])
    eye_offset = np.r_[spec['targetEyeCenter'], 0.] - rest[head_joint]
    width, height = spec['rasterSize']
    scale = np.asarray([width, height]) / spec['imageSize']
    offset = .5 * scale - .5
    yaw_degrees = spec.get('additionalViewYawDegrees', [])
    if (not isinstance(yaw_degrees, list)
            or any(type(yaw) not in (int, float) or (type(yaw) is float and not np.isfinite(yaw))
                   for yaw in yaw_degrees)):
        raise ValueError('additionalViewYawDegrees requires a list of finite yaw angles')
    yaw_degrees = [yaw % 360 for yaw in yaw_degrees]
    yaw_degrees = [yaw - 360 if yaw >= 180 else yaw for yaw in yaw_degrees]
    if 0 in yaw_degrees or len(set(yaw_degrees)) != len(yaw_degrees):
        raise ValueError('Additional wrist clearance views must be distinct and different from the front view')
    project_views = [_yaw_projector(yaw, spec['imageSize']) for yaw in yaw_degrees]
    if head_depth_at is None or project_views:
        head_faces = np.isin(model['face_owners'], spec['headOwners'])
        if 'headFaceMask' in spec:
            head_faces &= spec['headFaceMask']
        triangles = model['triangles'][head_faces]
        if not triangles.size:
            raise ValueError('No frozen rig triangles match the supplied head owners')
        vertices, indices = np.unique(triangles, return_inverse=True)
        triangles = indices.reshape(-1, 3)
        skin = model['skin_joints'][vertices]
        weights = model['skin_weights'][vertices, :, None]
        rest_offset = model['positions'][vertices, None] - rest[skin]

        def posed_head(matrix):
            return ((np.einsum('nijk,nik->nij', matrix[skin, :3, :3], rest_offset)
                     + matrix[skin, :3, 3]) * weights).sum(axis=1)

        def raster_head(posed):
            pixels = posed.copy()
            pixels[:, :2] = pixels[:, :2] * scale + offset
            return rasterize_nearest_depth(pixels, triangles, width, height)

    raster_depth = raster_depth and head_depth_at is None
    eligible, protected, cuts = _source_constraints(frames, observations, spec)
    world = np.asarray([row['jointMatrices'] for row in frames]).reshape(len(frames), len(names), 4, 4)
    world = world.transpose(0, 1, 3, 2)
    def view_audit(before, after, views):
        result = []
        for yaw, (project, depth) in zip(yaw_degrees, views, strict=True):
            fractions = [
                [float(x[0]) for x in projected_hand_visibility(project(points)[None], depth, scale, offset, raster_depth=raster_depth)]
                for points in (before, after)]
            result.append(dict(yawDegrees=yaw, before=fractions[0], after=fractions[1]))
        return result

    changes = np.zeros((*eligible.shape, 3))
    # A smoothed correction may be smaller or point in another direction
    # than the candidate that passed visibility in all requested cameras.
    # Retain those original per-frame constraints for the final IK pass.
    view_constraints = {}
    source_visibility, applied_visibility, depths = [], {}, {}
    for index in np.flatnonzero(eligible.any(axis=1)):
        matrix = world[index]
        posed = posed_head(matrix) if head_depth_at is None or project_views else None
        depth = (raster_head(posed) if head_depth_at is None else
                 head_depth_at(frames[index]['sourceFrameId'], matrix))
        oblique = [(project, raster_head(project(posed))) for project in project_views]
        face = matrix[head_joint, :3, :3] @ eye_offset + matrix[head_joint, :3, 3]
        for side in np.flatnonzero(eligible[index]):
            chain = chains[side]
            arm = arms[side]
            previous = (changes[index - 1, side] if index and cuts[index] == cuts[index - 1]
                        and eligible[index - 1, side] else None)
            hand = hands[side] @ matrix[chain[2], :3, :3].T
            delta, before, after = fit_wrist_clearance(
                *matrix[chain, :3, 3], lengths[side], hand, depth, projection_scale=scale,
                projection_offset=offset, outward_sign=arm['outwardSign'], face_xy=face[:2],
                minimum_side_margin=arm['minimumSideMargin'], maximum_below_face=arm['maximumBelowFace'],
                previous_offset=previous, oblique_views=oblique, raster_depth=raster_depth)
            changes[index, side] = delta
            audit_entry = dict(index=int(index), side=int(side), before=before, after=after, delta=delta.tolist())
            if oblique:
                hand_points = matrix[chain[2], :3, 3] + hand
                audit_entry['additionalViews'] = view_audit(hand_points, hand_points + delta, oblique)
                baseline = np.array([before[1], *(view['before'][1] for view in audit_entry['additionalViews'])])
                view_constraints[index, side] = baseline, depth, oblique
            source_visibility.append(audit_entry)
            if delta.any():
                depths[index] = depth, oblique

    output = changes.copy()
    automatic = spec.get('automaticBinding', False)
    breaks = cuts[:-1] != cuts[1:]
    if automatic:
        breaks |= np.array([bool(frame.get('interpolationBreakBefore')) for frame in frames[1:]], dtype=bool)
    boundaries = np.r_[0, np.flatnonzero(breaks) + 1, len(frames)]
    gesture_spans = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if not automatic:
            output[start:end] = gaussian_filter1d(changes[start:end], 1.65, axis=0, mode='constant')
        for side in range(len(arms)):
            if automatic:
                # Smooth each observed gesture separately. Adjacent unselected poses
                # and detection gaps must retain their original transforms.
                mask = np.r_[False, eligible[start:end, side], False]
                transitions = np.flatnonzero(mask[1:] != mask[:-1]) + start
                for first, stop in transitions.reshape(-1, 2):
                    gesture_spans.append((first, stop, side))
                    output[first:stop, side] = gaussian_filter1d(changes[first:stop, side], 1.65,
                                                                  axis=0, mode='constant')
            contact = protected[start:end, side]
            if contact.any():
                distance = distance_transform_edt(~contact)
                ease = np.clip((distance - 1.) / 4., 0., 1.)
                envelope = (ease ** 2 * (3. - 2. * ease))[:, None]
                output[start:end, side] *= envelope
                changes[start:end, side] *= envelope
    output[np.linalg.norm(output, axis=2) < .35] = 0.

    for (index, side), (baseline, depth, oblique) in view_constraints.items():
        smooth, fitted = output[index, side], changes[index, side]
        if np.array_equal(smooth, fitted):
            continue
        a, b, c = chains[side]
        matrix = world[index]
        shoulder, elbow, wrist = matrix[[a, b, c], :3, 3]
        # Prefer the smoothed target whenever it still passes. Try the
        # smallest restoration of the fitted target, comparing the actual
        # reachable two-bone solution at each step.
        candidates = np.linspace(smooth, fitted, 5)
        points = np.array([two_bone_ik(shoulder, wrist + delta, *lengths[side], elbow)[1]
                           for delta in candidates])
        posed_hands = points[:, None] + hands[side] @ matrix[c, :3, :3].T
        scores = np.stack([projected_hand_visibility(posed_hands, depth, scale, offset, raster_depth=raster_depth)[1], *(
            projected_hand_visibility(project(posed_hands), raster, scale, offset, raster_depth=raster_depth)[1]
            for project, raster in oblique)])
        retained = (scores >= np.minimum(baseline, .64)[:, None] - .025).all(axis=0)
        worst = scores.min(axis=0)
        # Near known contacts the attenuated target can be weaker than the
        # original fit, so preserve that achievable gain without undoing the
        # contact envelope.
        required = min(worst[-1], max(.60, baseline.min() + .15))
        valid = np.flatnonzero(retained & (worst >= required))
        if len(valid):
            output[index, side] = candidates[valid[0]]

    if gesture_spans:
        times_ms = np.array([frame['timeMs'] for frame in frames], dtype=float)
        for first, stop, side in gesture_spans:
            # Bound only the additional displacement, independently of the source arm speed.
            _limit_gesture_offsets(output[first:stop, side], times_ms[first:stop], 4. * lengths[side, 1])

    corrections = []
    for index in np.flatnonzero(output.any(axis=(1, 2))):
        matrix = world[index]
        world_rotation = matrix[:, :3, :3]
        local = {}
        for side in np.flatnonzero(output[index].any(axis=1)):
            a, b, c = chains[side]
            shoulder, elbow, wrist = matrix[[a, b, c], :3, 3]
            elbow_target, wrist_target, _ = two_bone_ik(shoulder, wrist + output[index, side], *lengths[side], elbow)
            shoulder_rotation = rotation_between(elbow - shoulder, elbow_target - shoulder) @ world_rotation[a]
            elbow_rotation = rotation_between(wrist - elbow, wrist_target - elbow_target) @ world_rotation[b]
            local[names[a]] = (world_rotation[parents[a]].T @ shoulder_rotation).tolist()
            local[names[b]] = (shoulder_rotation.T @ elbow_rotation).tolist()
            local[names[c]] = (elbow_rotation.T @ world_rotation[c]).tolist()
            if index in depths:
                hand = hands[side] @ world_rotation[c].T
                depth, oblique = depths[index]
                before = projected_hand_visibility((wrist + hand)[None], depth, scale, offset, raster_depth=raster_depth)
                after = projected_hand_visibility((wrist_target + hand)[None], depth, scale, offset, raster_depth=raster_depth)
                evidence = dict(wrist=wrist_target.tolist(), inferredBefore=[float(value[0]) for value in before],
                                inferredAfter=[float(value[0]) for value in after])
                if oblique:
                    evidence['additionalViews'] = view_audit(wrist + hand, wrist_target + hand, oblique)
                applied_visibility.setdefault(int(index), {})[str(side)] = evidence
        corrections.append(dict(sourceFrameId=frames[index]['sourceFrameId'], localRotations=local))

    audit = dict(observationFrames=len(observations), testedArms=len(source_visibility),
                 changedSourceFrames=len(corrections), sourceVisibility=source_visibility,
                 appliedVisibility=applied_visibility,
                 protectedSourceFrames=[[row['sourceFrameId'] for index, row in enumerate(frames)
                                         if protected[index, side]] for side in range(len(arms))])
    return corrections, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Frozen rig NPZ')
    parser.add_argument('--motions', type=Path, required=True, help='Baseline compiled motions.json')
    parser.add_argument('--action', required=True, help='Action ID in motions.json')
    parser.add_argument('--observations', type=Path, required=True, help='Registered motion observations JSON')
    parser.add_argument('--spec', type=Path, required=True, help='Character and source binding JSON')
    parser.add_argument('--head-depth', type=Path, help='Optional NPZ with sourceFrameIds and headDepth')
    parser.add_argument('--output', type=Path, required=True, help='Output sourcePoseCorrections JSON list')
    parser.add_argument('--audit', type=Path, help='Optional fit and contact evidence JSON')
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))

    head_provider = None
    if args.head_depth:
        with np.load(args.head_depth) as data:
            depths = dict(zip(data['sourceFrameIds'].tolist(), data['headDepth'], strict=True))

        def head_provider(source_id, _matrix):
            return depths[source_id]

    with np.load(args.model) as model:
        corrections, audit = compile_source_pose_corrections(
            model, read(args.motions)['actions'][args.action], read(args.observations)['frames'],
            read(args.spec), head_depth_at=head_provider)
    args.output.write_text(json.dumps(corrections, indent=2) + '\n', encoding='utf-8')
    if args.audit:
        args.audit.write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(f"{len(corrections)} corrected source frames from {audit['observationFrames']} observations")


if __name__ == '__main__':
    main()
