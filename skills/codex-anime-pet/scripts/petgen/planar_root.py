"""Measure stationary background support and retarget a screen-space pelvis path."""

from collections import Counter
import math

import cv2
import numpy as np

MODE = "stationary-screen-plane-v1"
# Acceptance is expressed in fractions of the native frame diagonal.
PAIR_LIMIT = .0015
WINDOW_LIMIT = .004
MIN_WINDOW_MS = 500.
EDGE_EASE_MS = 120.
SCALE_SAMPLE_MS = 100.
SCALE_MIN_SEPARATION_MS = 300.
SCALE_MAX_RATIO = 1.22


def background_pair(first_rgb, second_rgb, person_boxes):
    height, width = first_rgb.shape[:2]
    if second_rgb.shape[:2] != (height, width):
        return dict(state="frame-size-change")
    scale = min(1., 640 / max(width, height))
    size = (round(width * scale), round(height * scale))
    a, b = [cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            for rgb in (first_rgb, second_rgb)]
    mask = np.full(a.shape, 255, np.uint8)
    for x0, y0, x1, y1 in person_boxes:
        padding = max(8., .075 * max(x1 - x0, y1 - y0) * scale)
        a0, b0, a1, b1 = np.array([x0, y0, x1, y1]) * scale + [-padding, -padding, padding, padding]
        cv2.rectangle(mask, (math.floor(a0), math.floor(b0)), (math.ceil(a1), math.ceil(b1)), 0, -1)
    points = cv2.goodFeaturesToTrack(a, 160, .015, 7, mask=mask)
    if points is None or len(points) < 16:
        return dict(state="insufficient-background")
    moved, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    back, good_back, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None)
    xy, dest = points[:, 0], moved[:, 0]
    ij = np.rint(dest).astype(int).clip([0, 0], np.asarray(size) - 1)
    valid = (status[:, 0].astype(bool) & good_back[:, 0].astype(bool)
             & (np.linalg.norm(back[:, 0] - xy, axis=1) < .75) & (mask[ij[:, 1], ij[:, 0]] != 0))
    if valid.sum() < 16:
        return dict(state="background-track-loss")
    matrix, inliers = cv2.estimateAffinePartial2D(xy[valid], dest[valid], method=cv2.RANSAC,
                                                   ransacReprojThreshold=1)
    if matrix is None:
        return dict(state="affine-fit-failed")
    inliers = inliers[:, 0].astype(bool)
    support = xy[valid][inliers] / np.asarray(size)
    occupied = len({tuple(cell) for cell in np.minimum(2, np.floor(support * 3).astype(int))})
    # Similarity has four degrees of freedom. Far-apart background clusters constrain
    # it even when a studio's only texture lies along one side-to-side band.
    diffuse = len(support) >= 16 and inliers.mean() >= .75 and occupied >= 2 and np.ptp(support, axis=0).max() >= .45
    if not diffuse:
        return dict(state="insufficient-spread")
    # Fit the actual resized pixel coordinates and convert back to native units.
    basis = np.diag([size[0] / width, size[1] / height, 1.])
    affine = (np.linalg.inv(basis) @ np.vstack([matrix, [0, 0, 1]]) @ basis)[:2]
    return dict(state="tracked-background", matrix=affine.tolist(), inliers=int(inliers.sum()),
                inlierRatio=float(inliers.mean()), occupiedCells=occupied)


def _source_pelvis(frame, actor):
    if (actor is None or len(frame["observations"]) != 1 or actor.get("identityAmbiguous")
            or actor.get("inferenceKind") != "detected-person" or actor.get("actorTrackId") is None):
        return None
    points = {joint["name"]: [joint["x"], joint["y"]] for joint in actor["joints"]
              if joint["score"] >= .45}
    names = ("left_hip", "right_hip", "left_shoulder", "right_shoulder")
    if not all(name in points for name in names):
        return None
    xy = np.array([points[name] for name in names])
    if (not np.isfinite(xy).all() or (xy < 0).any()
            or (xy >= [frame["width"], frame["height"]]).any()):
        return None
    hips, shoulders = xy.reshape(2, 2, 2)
    return hips, shoulders


def _target_torso(rig, mapping):
    names = list(rig["joint_names"])
    rest = np.asarray(rig["joint_rest"])
    semantic = {"hips": ("left_hip", "right_hip"), "shoulders": ("left_shoulder", "right_shoulder")}
    centers = []
    for pair in semantic.values():
        midpoint = [rest[names.index(name)] for name, source in mapping.items()
                    if isinstance(source, list) and set(source) == set(pair)]
        if midpoint:
            centers.append(np.mean(midpoint, axis=0))
            continue
        endpoints = [[rest[names.index(name)] for name, source in mapping.items() if source == side]
                     for side in pair]
        if not all(len(points) == 1 for points in endpoints):
            return 0.
        centers.append(np.mean(endpoints, axis=(0, 1)))
    return float(np.linalg.norm(centers[1] - centers[0]))


def _shared_scale_ratio(times, lengths):
    """Largest sustained same-direction change in three independent spans."""
    centers = np.arange(times[0] + SCALE_SAMPLE_MS, times[-1] - SCALE_SAMPLE_MS + 1e-6, SCALE_SAMPLE_MS)
    left = np.searchsorted(times, centers - SCALE_SAMPLE_MS)
    right = np.searchsorted(times, centers + SCALE_SAMPLE_MS, side="right")
    logged = np.log([np.median(lengths[a:b], axis=0) for a, b in zip(left, right)])
    previous = np.searchsorted(centers, centers - SCALE_MIN_SEPARATION_MS, side="right")
    strongest = 0.
    for current, end in zip(logged, previous):
        if end:
            change = current - logged[:end]
            strongest = max(strongest, change.min(axis=1).max(), (-change).min(axis=1).max())
    return math.exp(float(strongest))


def fit_planar_root(frames, actors, rig, mapping, breaks):
    """Return observed-key screen offsets; freeze through gaps and restart in place."""
    target = _target_torso(rig, mapping)
    evidence = Counter()
    offsets = np.zeros((len(frames), 2))
    paths, scale_rejections = [], []
    if not target:
        return offsets, dict(mode=MODE, state="no-target-torso", acceptedWindows=[], movedFrames=0)
    camera, rows = np.eye(3), []
    tracked = [_source_pelvis(frame, actor) for frame, actor in zip(frames, actors)]

    def summarize_window(i, j):
        return dict(firstSourceFrame=frames[i]["sourceFrameId"], lastSourceFrame=frames[j]["sourceFrameId"],
                    firstPtsMs=frames[i]["ptsMs"], lastPtsMs=frames[j]["ptsMs"], exposureCount=j-i+1)

    def retain_window():
        if not rows:
            return
        duration = frames[rows[-1][0]]["ptsMs"] - frames[rows[0][0]]["ptsMs"]
        if duration < MIN_WINDOW_MS:
            evidence["short-window"] += len(rows)
            return
        ids, positions, lengths = zip(*rows)
        times = np.array([frames[k]["ptsMs"] for k in ids])
        lengths = np.asarray(lengths)
        scale = float(np.median(lengths[:, 0]))
        ratio = _shared_scale_ratio(times, lengths)
        proof = dict(**summarize_window(ids[0], ids[-1]),
                     sourceTorsoLengthPixels=scale, sharedProjectedScaleRatio=ratio)
        if ratio > SCALE_MAX_RATIO:
            evidence["subject-scale-change"] += len(rows)
            scale_rejections.append(proof)
            return
        paths.append((ids, positions, times, proof))

    for index, (frame, current) in enumerate(zip(frames, tracked)):
        before = frames[index - 1]
        if current is None:
            reason = "subject-unreliable"
        elif (not rows or frame["sourceFrameId"] in breaks or frame["shotId"] != before["shotId"]
              or frame["ptsMs"] - before["ptsMs"] > before["durationMs"] + .0001
              or actors[index].get("actorTrackId") != actors[index - 1].get("actorTrackId")):
            reason = "new-window"
        else:
            pair = frame.get("stationaryBackground", {})
            reason = pair.get("state", "background-evidence-missing")
            if reason == "tracked-background":
                affine = np.vstack([pair["matrix"], [0, 0, 1]])
                width, height = frame["width"], frame["height"]
                corners = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]]).T
                trial = affine @ camera
                diag = math.hypot(width, height)
                if np.linalg.norm((affine - np.eye(3)) @ corners, axis=0).max() > PAIR_LIMIT * diag:
                    reason = "background-motion"
                elif np.linalg.norm((trial - np.eye(3)) @ corners, axis=0).max() > WINDOW_LIMIT * diag:
                    reason = "background-drift"
                else:
                    camera, reason = trial, None
        if reason is not None:
            if reason != "background-drift":
                retain_window()
            else:
                evidence["discarded-drifting-window"] += len(rows)
            camera, rows = np.eye(3), []
            evidence[reason] += 1
        if current is not None:
            xy = np.linalg.solve(camera, np.column_stack([np.vstack(current), np.ones(4)]).T).T[:, :2]
            hips, shoulders = xy.reshape(2, 2, 2)
            pelvis = hips.mean(axis=0)
            spans = np.linalg.norm([shoulders.mean(axis=0) - pelvis, shoulders[0] - shoulders[1], hips[0] - hips[1]], axis=1)
            # A missing projected span supplies no common-scale measurement.
            # Bound it away from zero for the log ratio without affecting the body-scale median.
            rows.append((index, pelvis, np.maximum(spans, 1.)))
    retain_window()

    cursor, stationary = 0, np.zeros(2)
    ranges = []
    for ids, positions, times, proof in paths:
        i, j = ids[0], ids[-1]
        offsets[cursor:i] = stationary
        samples = np.asarray(positions) * target / proof["sourceTorsoLengthPixels"]
        # Timestamp smoothing damps detector jitter without moving the registered clock.
        low = np.searchsorted(times, times - 135.)
        high = np.searchsorted(times, times + 135., side="right")
        smooth = np.empty_like(samples)
        for k, (a, b) in enumerate(zip(low, high)):
            weights = np.exp(-.5 * ((times[a:b] - times[k]) / 45.)**2)
            smooth[k] = np.average(samples[a:b], weights=weights, axis=0)
        steps = np.diff(smooth, axis=0)
        # Ease only internal freezes. A whole-action edge uses the runtime action bridge.
        if i or j < len(frames) - 1:
            middle = (times[1:] + times[:-1]) * .5
            fade = np.ones(len(steps))
            if i:
                fade *= np.clip((middle - times[0]) / EDGE_EASE_MS, 0, 1)
            if j < len(frames) - 1:
                fade *= np.clip((times[-1] - middle) / EDGE_EASE_MS, 0, 1)
            steps *= (fade**2 * (3 - 2 * fade))[:, None]
        offsets[i:j + 1] = stationary + np.vstack([np.zeros(2), steps.cumsum(axis=0)])
        cursor, stationary = j + 1, offsets[j].copy()
        ranges.append(proof)
    offsets[cursor:] = stationary
    return offsets, dict(mode=MODE, state="estimated-screen-plane" if ranges else "no-confirmed-stationary-window",
                         targetTorsoLength=target, acceptedWindows=ranges, rejectedScaleWindows=scale_rejections,
                         boundaryReasons=dict(evidence), movedFrames=int(np.count_nonzero(np.linalg.norm(offsets, axis=1) > 1e-9)))


def apply_planar_root(clip, frames, actors, rig, mapping):
    evidence = clip["observationEvidence"]
    # An uncertain arm fit can break rotation interpolation while actor and background stay valid.
    breaks = {row["sourceFrameId"] for row in evidence
              if row.get("interpolationBreakBefore") not in (None, "uncertain-tracking")}
    offsets, report = fit_planar_root(frames, actors, rig, mapping, breaks)
    clip["planarRoot"] = report
    by_id = dict(zip((row["sourceFrameId"] for row in frames), offsets))
    for row in evidence:
        offset = by_id[row["sourceFrameId"]]
        if np.any(offset):
            row.update(rootMotionState=MODE, rootTranslationXY=offset.tolist())
    for frame in clip["frames"]:
        offset = by_id[frame["sourceFrameId"]]
        if np.any(offset):
            matrices = np.asarray(frame["jointMatrices"])
            matrices[:, 12:14] += offset
            frame["jointMatrices"] = matrices.tolist()
