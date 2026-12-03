"""Find probable bilateral landmark permutations in continuous single-person footage."""
from dataclasses import dataclass

import numpy as np


_PARTS = ('shoulder', 'elbow', 'wrist')
_ARMS = tuple(f'{side}_{part}' for part in _PARTS for side in ('left', 'right'))
_OPPOSITE = (1, 0, 3, 2, 5, 4)
_STENCIL = np.array([[0, 0], [-4, 0], [4, 0], [0, -4], [0, 4]], dtype=np.float32)
_MIN_SCORE = .45


def _single_actor(frame):
    if frame['detectionState'] != 'detected' or len(frame['observations']) != 1:
        return None
    actor = frame['observations'][0]
    return actor if actor.get('inferenceKind') == 'detected-person' and not actor.get('identityAmbiguous') else None


def _landmarks(frame):
    actor = _single_actor(frame)
    if actor is None:
        return None
    joints = {joint['name']: joint for joint in actor['joints']}
    return joints if all(name in joints and joints[name]['score'] >= _MIN_SCORE for name in _ARMS) else None


def _points(joints, names):
    return np.asarray([[joints[name]['x'], joints[name]['y']] for name in names], dtype=np.float32)


def _consecutive(before, after):
    return (before['shotId'] == after['shotId'] and not after.get('interpolationBreakBefore')
            and 0. < after['ptsMs'] - before['ptsMs'] <= before['durationMs'] + 1e-6)


def _local_flow(first, second, landmarks):
    import cv2

    points = (landmarks[:, None, :] + _STENCIL).reshape(-1, 1, 2)
    options = dict(winSize=(15, 15), maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, .03))
    following, found, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None, **options)
    if following is None:
        return np.full_like(landmarks, np.nan)
    recovered, back_found, _ = cv2.calcOpticalFlowPyrLK(second, first, following, None, **options)
    if recovered is None:
        return np.full_like(landmarks, np.nan)
    round_trip = np.abs(recovered - points).reshape(len(landmarks), len(_STENCIL), 2).max(axis=2)
    usable = ((found.reshape(round_trip.shape) == 1) & (back_found.reshape(round_trip.shape) == 1)
              & (round_trip < 1.))
    offsets = (following - points).reshape(len(landmarks), len(_STENCIL), 2)
    locations = np.full_like(landmarks, np.nan)
    for index in np.flatnonzero(usable.sum(axis=1) >= 3):
        locations[index] = landmarks[index] + np.median(offsets[index, usable[index]], axis=0)
    return locations


def _assignment_evidence(direct, swapped, anchors, shoulder_span, permute):
    best, other = (swapped, direct) if permute else (direct, swapped)
    valid = np.isfinite(best) & np.isfinite(other) & (other > 0.)
    shoulders = valid[:, :2]
    distal = valid[:, 2:].reshape(2, 2, 2)
    if (shoulder_span <= 1. or not np.isfinite(anchors).all()
            or np.max(anchors) > shoulder_span / 4.
            or not shoulders.any(axis=0).all() or not shoulders.any(axis=1).all()
            or not distal.any(axis=1).all()):
        return None
    ratios = [float(np.median(a[g] / b[g])) for a, b, g in
              ((best[:, :2], other[:, :2], shoulders), (best[:, 2:], other[:, 2:], valid[:, 2:]))]
    if max(ratios) > .5:
        return None
    return dict(shoulderErrorRatio=ratios[0], distalErrorRatio=ratios[1],
                torsoAlignmentResidualPixels=float(np.max(anchors)),
                verifiedDirectionalArmSamples=int(valid.sum()))


def _match_images(before_rgb, after_rgb, before_joints, after_joints, previous, current, permute):
    import cv2

    # Require an independent face landmark in addition to the shoulder
    # centre. A fast pan, a cut, or an occluding crop can defeat either one.
    if any('nose' not in row or row['nose']['score'] < _MIN_SCORE for row in (before_joints, after_joints)):
        return None
    if before_rgb.shape != after_rgb.shape:
        return None
    scale = min(1., 960. / max(before_rgb.shape[:2]))

    def grayscale(rgb):
        if scale < 1.:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    left = np.vstack((previous, _points(before_joints, ('nose',)), previous[:2].mean(axis=0))) * scale
    right = np.vstack((current, _points(after_joints, ('nose',)), current[:2].mean(axis=0))) * scale
    gray_before, gray_after = grayscale(before_rgb), grayscale(after_rgb)
    forward = _local_flow(gray_before, gray_after, left)
    backward = _local_flow(gray_after, gray_before, right)

    def residual(predicted, actual):
        return np.linalg.norm(predicted - actual, axis=-1)

    direct = np.stack((residual(forward[:6], right[:6]), residual(backward[:6], left[:6])))
    other = np.asarray(_OPPOSITE)
    exchanged = np.stack((residual(forward[:6], right[other]), residual(backward[:6], left[other])))
    anchors = np.concatenate((residual(forward[6:], right[6:]), residual(backward[6:], left[6:])))
    span = (np.linalg.norm(left[0] - left[1]) + np.linalg.norm(right[0] - right[1])) / 2.
    return _assignment_evidence(direct, exchanged, anchors, span, permute)


@dataclass(frozen=True)
class _Edge:
    previous_id: str
    exchange: bool
    evidence: dict | None


class ArmIdentity:
    """Collect source-pixel evidence in one decode pass, then use associated tracks."""

    def __init__(self):
        self._previous = None
        self._pending = False
        self._edges = {}

    def observe(self, rgb, frame):
        """Read one decoded image and its raw observation without mutating either."""
        joints = _landmarks(frame)
        previous = self._previous
        self._previous = (rgb, frame, joints) if joints is not None else None
        if joints is None or previous is None or not _consecutive(previous[1], frame):
            self._pending = False
            return
        before, after = _points(previous[2], _ARMS), _points(joints, _ARMS)
        old = before[::2] - before[1::2]
        new = after[::2] - after[1::2]
        exchange = bool(np.all(np.einsum('ij,ij->i', old, new) < 0.))
        if not self._pending and not exchange:
            return
        evidence = _match_images(previous[0], rgb, previous[2], joints, before, after, exchange)
        self._edges[frame['sourceFrameId']] = _Edge(previous[1]['sourceFrameId'], exchange, evidence)
        if evidence is None:
            self._pending = False
        elif exchange:
            self._pending = not self._pending

    def finish(self, frames):
        """Report relative candidates after the caller has associated actor IDs.

        Keep the observations and their source labels unchanged. A candidate
        is relative to the track's first detected assignment. Its source
        pixels cannot establish the actor's absolute facing or target parity.
        """
        ready, pending, events = [], [], []
        previous = None
        blocked = False
        for frame in frames:
            frame_id = frame['sourceFrameId']
            actor = _single_actor(frame)
            pair = (frame, actor) if actor is not None else None
            old = previous
            previous = pair
            if (old is None or pair is None or not _consecutive(old[0], frame)
                    or old[1].get('actorTrackId') is None
                    or old[1]['actorTrackId'] != actor.get('actorTrackId')):
                if pending:
                    events.append(dict(sourceFrameId=frame_id, state='run-ended-at-identity-or-camera-boundary'))
                    pending.clear()
                blocked = False
                continue
            edge = self._edges.get(frame_id)
            if blocked:
                continue
            if edge is None or edge.previous_id != old[0]['sourceFrameId']:
                if pending:
                    events.append(dict(sourceFrameId=frame_id, state='run-ended-without-continuity-evidence'))
                    pending.clear()
                    blocked = True
                continue
            if edge.evidence is None:
                pending.clear()
                blocked = True
                events.append(dict(sourceFrameId=frame_id, state='ambiguous-order-change' if edge.exchange
                                   else 'occluded-or-unverified-order'))
                continue
            if edge.exchange:
                events.append(dict(sourceFrameId=frame_id, previousSourceFrameId=edge.previous_id,
                                   state='exchange-closed' if pending else 'exchange-opened', **edge.evidence))
                if pending:
                    ready.extend(pending)
                    pending.clear()
                    continue
            if pending or edge.exchange:
                pending.append(frame_id)
        ready.extend(pending)
        self._previous = None
        return dict(method='bilateral-pyramidal-lk-forward-back', mode='review',
                    absoluteSideResolved=False, candidateFrames=len(ready),
                    candidateSourceFrameIds=ready, events=events)
