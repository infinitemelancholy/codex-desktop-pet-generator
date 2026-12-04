from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.source_arm_flow import SourceArmFlow


def _source_frames():
    landmarks = dict(left_shoulder=(72, 55), left_elbow=(104, 55), left_wrist=(134, 55),
                     right_shoulder=(50, 56), right_elbow=(33, 74), right_wrist=(18, 90))
    texture = np.random.default_rng(1).integers(0, 256, (132, 178, 1), dtype=np.uint8)
    frames = []
    for index in range(3):
        joints = [dict(name=name, x=x + 2 * index, y=y, score=.8) for name, (x, y) in landmarks.items()]
        if index == 1:
            wrist = next(joint for joint in joints if joint['name'] == 'left_wrist')
            wrist.update(x=106, y=36, score=.24, worldXYZ=[1., 2., 3.], worldScore=.8)
        actor = dict(joints=joints, actorTrackId='tracked', inferenceKind='detected-person')
        frames.append(dict(sourceFrameId=f'source:{index}', ptsMs=40 * index, durationMs=40,
                           shotId=0, detectionState='detected', observations=[actor]))
    rgb = [np.repeat(np.roll(texture, 2 * index, axis=1), 3, axis=2).copy() for index in range(3)]
    return frames, rgb


def test_isolated_wrist_observation_moves_only_with_two_source_pixel_tracks():
    frames, images = _source_frames()
    original = deepcopy(frames)
    flow = SourceArmFlow()
    for image, frame in zip(images, frames, strict=True):
        flow.observe(image, frame)
    assert frames == original

    review = flow.finish(frames)
    assert review['changedFrames'] == 1
    arm = review['events'][0]['arms'][0]
    assert arm['sourceAnchors'] == ['source:0', 'source:2']
    assert [row['name'] for row in arm['joints']] == ['left_wrist']
    assert arm['joints'][0]['xy'] == pytest.approx([136., 55.], abs=.15)
    assert arm['joints'][0]['original']['worldXYZ'] == [1., 2., 3.]
    assert arm['joints'][0]['original']['score'] == .24
    assert arm['joints'][0]['neighborScores'] == [.8, .8]
    assert frames[0] == original[0] and frames[2] == original[2]
    assert [(row['sourceFrameId'], row['ptsMs'], row['durationMs']) for row in frames] == [
        ('source:0', 0, 40), ('source:1', 40, 40), ('source:2', 80, 40)]
    updated = frames[1]['observations'][0]['joints'][2]
    assert (updated['x'], updated['y']) == pytest.approx([136., 55.], abs=.15)
    assert updated['score'] == .8
    assert 'worldXYZ' not in updated and 'worldScore' not in updated


@pytest.mark.parametrize('break_kind', ['cut', 'hidden-pixels', 'actor-change', 'ambiguous-side'])
def test_unverified_wrist_keeps_raw_observation(break_kind):
    frames, images = _source_frames()
    if break_kind == 'cut':
        frames[2]['shotId'] = 1
    if break_kind == 'hidden-pixels':
        images[1][:] = 0
    if break_kind == 'actor-change':
        frames[2]['observations'][0]['actorTrackId'] = 'another-actor'
    excluded = ['source:1'] if break_kind == 'ambiguous-side' else []
    original = deepcopy(frames)
    flow = SourceArmFlow()
    for image, frame in zip(images, frames, strict=True):
        flow.observe(image, frame)
    assert flow.finish(frames, excluded_frame_ids=excluded)['changedFrames'] == 0
    assert frames == original
