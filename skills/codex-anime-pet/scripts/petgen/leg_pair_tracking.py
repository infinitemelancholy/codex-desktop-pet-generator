"""Repair source leg folds only when two nearby image tracks support the legs."""
from collections import Counter, deque

import cv2
import numpy as np

from .arm_identity import _consecutive, _points, _single_actor
from .source_arm_flow import _local_flow

_NAMES = tuple(f'{side}_{part}' for side in ('left', 'right') for part in ('knee', 'ankle'))
_FOOT_PARTS = ('big_toe', 'small_toe', 'heel')
_RADIUS = 4
_CONFIRM = 4


def _axis(points):
    return points[1] - points[0]


def _same_order(first, second):
    axes = _axis(first), _axis(second)
    scores = np.sum(axes[0] * axes[1], axis=1)
    lengths = np.linalg.norm(axes[0], axis=1) * np.linalg.norm(axes[1], axis=1)
    return bool(np.all(scores > .5 * lengths))


def _independent_legs(points):
    shanks = np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
    separated = np.linalg.norm(_axis(points), axis=1)
    return bool(np.all(shanks > 8.) and np.all(separated > .35 * shanks.mean()))


class SourceLegPairTracking:
    """Keep a bounded image buffer; report and apply within one actor and shot."""

    def __init__(self):
        self._rows = deque(maxlen=2 * (_RADIUS + _CONFIRM) + 1)
        self._candidates = {}
        self._considered = set()
        self._rejected = Counter()
        self._eligible = 0
        self._unresolved = []

    def observe(self, rgb, frame):
        actor = _single_actor(frame)
        joints = {joint['name']: joint for joint in actor['joints']} if actor is not None else {}
        if self._rows and not _consecutive(self._rows[-1][1], frame):
            self._flush()
            self._rows.clear()
        self._rows.append([rgb, frame, joints, None])
        if len(self._rows) > _RADIUS + _CONFIRM:
            self._review(len(self._rows) - _RADIUS - _CONFIRM - 1)

    def _flush(self):
        for index in range(len(self._rows)):
            self._review(index)

    def _review(self, index):
        rgb, frame, current, _ = self._rows[index]
        frame_id = frame['sourceFrameId']
        if frame_id in self._considered or not all(name in current for name in _NAMES):
            return
        self._considered.add(frame_id)
        current_xy = _points(current, _NAMES).reshape(2, 2, 2)
        scale = min(1., 960. / max(rgb.shape[:2]))
        limit = _RADIUS + _CONFIRM
        lo, hi = max(0, index - limit), min(len(self._rows), index + limit + 1)
        prospects = {}
        for pos in range(lo, hi):
            if pos == index:
                continue
            image, context, row, _ = self._rows[pos]
            if (image.shape != rgb.shape or not all(name in row for name in _NAMES)
                    or min(row[name]['score'] for name in _NAMES) < .37):
                continue
            points = _points(row, _NAMES).reshape(2, 2, 2)
            if _independent_legs(points * scale):
                prospects[pos] = points
        if not prospects:
            return
        ankles_and_knees = np.linalg.norm(_axis(current_xy), axis=1)
        pairs = []
        for left in range(max(lo, index - _RADIUS), index):
            if left not in prospects or not any(
                    pos in prospects and _same_order(prospects[left], prospects[pos])
                    for pos in range(max(lo, left - _CONFIRM), left)):
                continue
            for right in range(index + 1, min(hi, index + _RADIUS + 1)):
                if right not in prospects or not _same_order(prospects[left], prospects[right]) or not any(
                        pos in prospects and _same_order(prospects[right], prospects[pos])
                        for pos in range(right + 1, min(hi, right + _CONFIRM + 1))):
                    continue
                span = frame['ptsMs'] - self._rows[left][1]['ptsMs']
                later = self._rows[right][1]['ptsMs'] - frame['ptsMs']
                if max(span, later) > 200.:
                    continue
                span_sizes = np.minimum(
                    np.linalg.norm(_axis(prospects[left]), axis=1),
                    np.linalg.norm(_axis(prospects[right]), axis=1))
                collapsed = bool(np.all(ankles_and_knees < .35 * span_sizes))
                swapped = _same_order(current_xy[::-1], prospects[left]) and _same_order(
                    current_xy[::-1], prospects[right])
                if collapsed or swapped:
                    pairs.append((max(index - left, right - index), right - left, left, right, collapsed))
        if not pairs:
            return
        self._eligible += 1
        for _, _, left, right, collapsed in sorted(pairs):
            # A bad anchor can disagree with the image tracks. Try the next closest pair.
            proposal = self._compare(index, left, right, current_xy, prospects, scale, collapsed)
            if proposal is not None:
                self._candidates[frame_id] = proposal
                return
        self._rejected['pixel-or-joint-agreement-insufficient'] += 1
        self._unresolved.append(frame_id)

    def _gray(self, index, scale):
        row = self._rows[index]
        if row[3] is None:
            image = row[0]
            if scale < 1.:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            row[3] = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return row[3]

    def _compare(self, index, left, right, observed, prospects, scale, collapsed):
        here = self._gray(index, scale)
        predicted = []
        support = []
        for anchor in (left, right):
            positions, counts = _local_flow(
                self._gray(anchor, scale), here, (prospects[anchor] * scale).reshape(-1, 2),
                minimum_inliers=8)
            predicted.append(positions.reshape(2, 2, 2))
            support.append(counts.reshape(2, 2))
        p, q = predicted
        observations = observed * scale
        separation = np.array([np.linalg.norm(_axis(x) * scale, axis=1)
                               for x in (prospects[left], prospects[right])]).min(axis=0)
        tolerance = np.maximum(3., .13 * separation)
        agree = np.linalg.norm(p - q, axis=2) <= tolerance
        if not agree[:, 1].all() or not agree[:, 0].any():
            return None
        if not np.all(np.linalg.norm(p[:, 1] - q[::-1, 1], axis=1) > 3. * tolerance[1]):
            return None

        positions = np.stack(predicted)
        valid = np.isfinite(positions).all(axis=3)
        if np.any(valid.all(axis=0) & ~agree):
            return None
        consensus = np.divide(np.where(valid[...,None], positions, 0.).sum(axis=0),
                              np.maximum(1, valid.sum(axis=0))[...,None])
        if not collapsed and not valid.any(axis=0)[:, 0].all():
            # An untrackable knee can be relabeled by its visible ankle and
            # consistent adjacent shank directions. Never synthesize it.
            missing_knee = ~valid.any(axis=0)[:, 0]
            shanks = [(prospects[pos][:, 0] - prospects[pos][:, 1]) * scale
                      for pos in (left, right)]
            sizes = np.linalg.norm(shanks, axis=2)
            similarity = np.sum(shanks[0] * shanks[1], axis=1) / (sizes[0] * sizes[1])
            if (np.any(similarity[missing_knee] < .9)
                    or np.any(sizes[:, missing_knee].max(axis=0) > 1.25 * sizes[:, missing_knee].min(axis=0))):
                return None
            consensus[missing_knee, 0] = consensus[missing_knee, 1] + np.mean(shanks, axis=0)[missing_knee]
        distances = np.linalg.norm(consensus[:, None, :, :] - observations[None, :, :, :], axis=3)
        proposal = []
        score_rows = [self._rows[pos][2] for pos in (left, right)]
        if collapsed:
            if not agree.all() or not _independent_legs(consensus):
                return None
            nearest = np.argmin(distances.sum(axis=(1, 2)))
            other = 1 - int(nearest)
            if np.any(distances[nearest].min(axis=0) > 1.2 * tolerance):
                return None
            if np.any(distances[other].min(axis=0) < 3. * tolerance):
                return None
            for joint_index, name in enumerate(_NAMES[2 * other:2 * other + 2]):
                proposal.append(dict(name=name, xy=(consensus[other, joint_index] / scale).tolist(),
                                     score=min(row[name]['score'] for row in score_rows)))
            seen = self._rows[index][2]
            start = 2 * int(nearest)
            for joint_index, name in enumerate(_NAMES[start:start + 2]):
                observed_score = seen[name]['score']
                neighbor_scores = [row[name]['score'] for row in score_rows]
                score = max(observed_score, min(neighbor_scores))
                if score != observed_score and distances[nearest, nearest, joint_index] <= tolerance[joint_index]:
                    proposal.append(dict(name=name, xy=[seen[name][axis] for axis in ('x', 'y')],
                                         score=score, observedAs=name, observedScore=observed_score,
                                         neighborScores=neighbor_scores, role='pixel-corroborated-joint'))
        else:
            preferred = np.array([distances[0, 1], distances[1, 0]])
            direct = np.array([distances[0, 0], distances[1, 1]])
            if (np.any(preferred > 1.3 * tolerance)
                    or np.any(direct < preferred + 2. * tolerance)):
                return None
            seen = self._rows[index][2]
            for i, name in enumerate(_NAMES):
                alternate = _NAMES[(i + 2) % 4]
                observed_score = seen[alternate]['score']
                neighbor_scores = [row[name]['score'] for row in score_rows]
                score = max(observed_score, min(neighbor_scores)) if agree[i // 2, i % 2] else observed_score
                proposal.append(dict(name=name, xy=[seen[alternate][axis] for axis in ('x', 'y')],
                                     score=score, observedAs=alternate, observedScore=observed_score,
                                     neighborScores=neighbor_scores))
        ankle_xy = observed[:, 1].copy()
        for step in proposal:
            if step['name'].endswith('_ankle'):
                ankle_xy[_NAMES.index(step['name']) // 2] = step['xy']
        proposal.extend(self._reassociate_feet(index, left, right, prospects, scale, ankle_xy))
        return dict(kind='two-legs-on-one-image-track' if collapsed else 'bilateral-label-permutation',
                    anchors=[self._rows[pos][1]['sourceFrameId'] for pos in (left, right)],
                    trackingInlierCounts=np.asarray(support).tolist(), joints=proposal)

    def _reassociate_feet(self, index, left, right, prospects, scale, ankles):
        """Keep a toe or heel only if it belongs to the corrected shoe track."""
        seen = self._rows[index][2]
        anchors = [self._rows[pos][2] for pos in (left, right)]
        before, after = (prospects[pos] for pos in (left, right))
        span = np.linalg.norm(ankles[1] - ankles[0])
        feet = []
        for side, limb in enumerate(('left', 'right')):
            for part in _FOOT_PARTS:
                name = f'{limb}_{part}'
                if name not in seen:
                    continue
                from_points = [_points(row, (name,))[0] if name in row else None for row in anchors]
                if all(point is not None for point in from_points):
                    start = np.asarray(from_points)
                    own = np.linalg.norm(start - [before[side, 1], after[side, 1]], axis=1)
                    other = np.linalg.norm(start - [before[1-side, 1], after[1-side, 1]], axis=1)
                    if np.all(own < .7 * other) and own.max() < .48 * np.linalg.norm(before[side, 1] - before[side, 0]):
                        feet.append((side, part, name, start, np.maximum(2., own)))
                        continue
                feet.append((side, part, name, None, None))
        if not feet:
            return []
        tracked = [i for i, item in enumerate(feet) if item[3] is not None]
        readings = {}
        if tracked:
            base = np.asarray([feet[i][3] for i in tracked], dtype=np.float32) * scale
            gray = self._gray(index, scale)
            flows = [_local_flow(self._gray(pos, scale), gray, base[:, d], minimum_inliers=8)
                     for d, pos in enumerate((left, right))]
            readings = {i: (np.asarray([flow[0][offset] for flow in flows]) / scale,
                            min(int(flow[1][offset]) for flow in flows))
                        for offset, i in enumerate(tracked)}
        changes = []
        for i, (side, part, name, _, radii) in enumerate(feet):
            expected, inliers = readings.get(i, (None, 0))
            alternate = f'{"right" if side == 0 else "left"}_{part}'
            if expected is not None and np.isfinite(expected).all():
                middle = expected.mean(axis=0)
                interval = max(3. / scale, .27 * float(radii.max()))
                distances = np.linalg.norm(middle - ankles, axis=1)
                if (np.linalg.norm(expected[1] - expected[0]) <= interval
                        and distances[side] <= max(1.5 * radii.max(), 9. / scale)
                        and distances[side] < .6 * distances[1 - side]):
                    candidates = []
                    for origin in (name, alternate):
                        if origin not in seen:
                            continue
                        point = _points(seen, (origin,))[0]
                        distance = np.linalg.norm(point - middle)
                        if distance <= interval and np.linalg.norm(point - ankles[side]) < .6 * np.linalg.norm(
                                point - ankles[1 - side]):
                            candidates.append((distance, origin))
                    foot_evidence = dict(neighborScores=[row[name]['score'] for row in anchors],
                                         neighborFootPixels=expected.tolist(), minimumFootInlierCount=inliers)
                    if not candidates:
                        changes.append(dict(name=name, xy=middle.tolist(),
                                            score=min(foot_evidence['neighborScores']),
                                            role='tracked-foot-landmark', **foot_evidence))
                        continue
                    _, origin = min(candidates)
                    observed_score = seen[origin]['score']
                    score = max(observed_score, min(foot_evidence['neighborScores']))
                    if origin != name or score != observed_score:
                        changes.append(dict(name=name, xy=[seen[origin][axis] for axis in ('x', 'y')],
                                            score=score, observedAs=origin, observedScore=observed_score,
                                            role='pixel-corroborated-foot-landmark', **foot_evidence))
                    continue
            # Preserve an independently plausible point if its image track is
            # weak. A counterpart lying on the other shoe cannot be used.
            residual = np.linalg.norm(_points(seen, (name,))[0] - ankles, axis=1)
            maximum = min(.45 * span, 1.5 * radii.max()) if radii is not None else .35 * span
            if residual[side] >= maximum or residual[side] >= .6 * residual[1 - side]:
                changes.append(dict(name=name, missing=True))
        return changes

    def finish(self, rows):
        self._flush()
        actor_by_stamp = {row['sourceFrameId']: _single_actor(row) for row in rows}
        events = []
        for stamp, repair in self._candidates.items():
            actor = actor_by_stamp[stamp]
            group = [actor, *(actor_by_stamp[other] for other in repair['anchors'])]
            if (any(person is None for person in group) or actor.get('actorTrackId') is None
                    or any(person.get('actorTrackId') != actor['actorTrackId'] for person in group)):
                self._rejected['actor-track-unverified'] += 1
                continue
            joints = {joint['name']: joint for joint in actor['joints']}
            raw = {name: dict(joint) for name, joint in joints.items()}
            rejected = set()
            for change in repair['joints']:
                target = joints[change['name']]
                change['original'] = raw[change['name']]
                if change.get('missing'):
                    rejected.add(change['name'])
                    continue
                target['x'], target['y'] = change['xy']
                target['score'] = change['score']
                target.pop('worldXYZ', None)
                target.pop('worldScore', None)
            actor['joints'] = [joint for joint in actor['joints'] if joint['name'] not in rejected]
            actor['sourceLegPairSupport'] = repair
            events.append(dict(sourceFrameId=stamp, **repair))
        self._rows.clear()
        return dict(method='two-anchor-image-leg-association', eligibleWindows=self._eligible,
                    changedFrames=len(events), rejected=dict(self._rejected),
                    unresolvedFrameIds=self._unresolved, events=events)
