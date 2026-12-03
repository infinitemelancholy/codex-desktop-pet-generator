from copy import deepcopy
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.arm_identity import ArmIdentity, _assignment_evidence


def _frame(index, translated=0, exchanged=False, shot=0, track='solo'):
    points = dict(nose=(80, 44), left_shoulder=(50, 60), right_shoulder=(110, 60),
                  left_elbow=(37, 75), right_elbow=(124, 75), left_wrist=(24, 88), right_wrist=(136, 88))
    joints = []
    for name in points:
        pair = name
        if exchanged and name != 'nose':
            side, part = name.split('_', 1)
            pair = ('right' if side == 'left' else 'left') + '_' + part
        x, y = points[pair]
        joints.append(dict(name=name, x=x + translated, y=y, score=.95,
                           worldXYZ=[float(x), 0., 0.], worldScore=.9))
    accepted = ['left_elbow']
    evidence = dict(state='estimated', acceptedJoints=accepted)
    actor = dict(inferenceKind='detected-person', actorTrackId=track, joints=joints,
                 worldDepthEvidence=deepcopy(evidence))
    return dict(index=index, sourceFrameId=f'source:{index}', shotId=shot,
                ptsMs=index*40., durationMs=40., detectionState='detected',
                observations=[actor], poseDepth=evidence)


def _source(shift):
    # A deterministic textured pixel scene with known image-space transport.
    rng = np.random.default_rng(21)
    gray = rng.integers(0, 255, (130, 160), dtype=np.uint8)
    if shift:
        gray = cv2.warpAffine(gray, np.float32([[1, 0, shift], [0, 1, 0]]), (160, 130))
    return np.repeat(gray[..., None], 3, axis=2)


def test_two_way_source_tracking_reports_three_exchanges_and_preserves_every_field():
    tracker = ArmIdentity()
    frames = [_frame(i, i*2, exchanged=side) for i, side in
              enumerate((False, True, True, False, False, True, True))]
    original = deepcopy(frames)
    for i, frame in enumerate(frames):
        tracker.observe(_source(i*2), frame)
    review = tracker.finish(frames)
    assert review['candidateSourceFrameIds'] == ['source:1', 'source:2', 'source:5', 'source:6']
    assert [(event['sourceFrameId'], event['state']) for event in review['events']] == [
        ('source:1', 'exchange-opened'), ('source:3', 'exchange-closed'), ('source:5', 'exchange-opened')]
    assert frames == original


def test_source_camera_cut_actor_change_and_multi_observation_do_not_validate_swap():
    for boundary in ('cut', 'actor-change', 'multiple', 'empty'):
        old, new = _frame(0), _frame(1, 2, exchanged=True)
        if boundary == 'cut':
            new['shotId'] = 1
        elif boundary == 'actor-change':
            new['observations'][0]['actorTrackId'] = 'someone-else'
        elif boundary == 'multiple':
            new['observations'].append(dict(inferenceKind='detected-person', actorTrackId='another'))
        else:
            new['observations'] = []
            new['detectionState'] = 'no-detection'
        original = deepcopy([old, new])
        tracker = ArmIdentity()
        tracker.observe(_source(0), old)
        tracker.observe(_source(2), new)
        assert tracker.finish([old, new])['candidateFrames'] == 0
        assert [old, new] == original


def test_unmatched_torso_cannot_support_exchange_even_when_arms_match():
    direct = np.full((2, 6), 8.)
    swapped = np.ones((2, 6))
    assert _assignment_evidence(direct, swapped, np.ones(4), 30., True)
    assert _assignment_evidence(direct, swapped, np.array([1., 1., 8., 1.]), 30., True) is None
