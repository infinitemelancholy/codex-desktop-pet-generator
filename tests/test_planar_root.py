from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.planar_root import fit_planar_root


RIG = {'joint_names': ['root', 'chest'], 'joint_rest': [[0, 0, 0], [0, 1, 0]]}
MAPPING = {'root': ['left_hip', 'right_hip'], 'chest': ['left_shoulder', 'right_shoulder']}
LANDMARKS = {
    'left_hip': (.34, .15),
    'right_hip': (.59, .15),
    'left_shoulder': (.26, -.3),
    'right_shoulder': (.67, -.3),
}


def _stationary_clip(scales, shot, displacement):
    frames, actors = [], []
    for index, (scale, shot_id, travel) in enumerate(zip(scales, shot, displacement)):
        actor = dict(
            actorTrackId='person', inferenceKind='detected-person',
            joints=[dict(name=name, x=160 + scale * (xy[0] + travel), y=160 + scale * xy[1], score=1.)
                    for name, xy in LANDMARKS.items()],
        )
        frame = dict(
            width=640, height=360, shotId=shot_id, sourceFrameId=str(index),
            ptsMs=index * 1000. / 30, durationMs=1000. / 30,
            observations=[actor],
            stationaryBackground=dict(state='tracked-background', matrix=[[1, 0, 0], [0, 1, 0]]),
        )
        frames.append(frame)
        actors.append(actor)
    return frames, actors


def test_each_fixed_shot_has_its_own_scale_on_the_same_source_clock():
    n = 60
    travel = .28 * np.sin(np.linspace(0, np.pi * 2, n))
    frames, actors = _stationary_clip([70] * n + [120] * n, [0] * n + [1] * n,
                                      np.tile(travel, 2))
    offsets, report = fit_planar_root(frames, actors, RIG, MAPPING, {str(n)})
    assert np.array_equal(offsets[n - 1], offsets[n])
    windows = report['acceptedWindows']
    assert len(windows) == 2 and windows[0]['lastPtsMs'] < windows[1]['firstPtsMs']
    np.testing.assert_allclose([w['sourceTorsoLengthPixels'] for w in windows], [.45 * 70, .45 * 120])
    far = offsets[5:n - 5]
    near = offsets[n + 5:-5]
    np.testing.assert_allclose(far - far[0], near - near[0], atol=1e-9)


def test_apparently_moving_off_axis_actor_at_fixed_world_xy_is_rejected():
    n = 60
    frames, actors = _stationary_clip(np.linspace(75, 125, n), [0] * n, [0] * n)
    image_pelvis = [f['observations'][0]['joints'][0]['x'] for f in frames]
    assert np.ptp(image_pelvis) > 10
    offsets, report = fit_planar_root(frames, actors, RIG, MAPPING, set())
    assert not np.any(offsets)
    assert report['acceptedWindows'] == []
    assert report['rejectedScaleWindows'][0]['exposureCount'] == n


def test_hold_and_scale_rejection_preserve_the_prior_screen_offset():
    n = 60
    frames, actors = _stationary_clip([75] * n + list(np.linspace(75, 125, n)) + [75] * n,
                                      [0] * n + [1] * n + [2] * n,
                                      np.r_[np.linspace(0, .5, n), np.zeros(n), np.linspace(0, -.5, n)])
    frames[n]['observations'] = []
    actors[n] = None
    offsets, report = fit_planar_root(frames, actors, RIG, MAPPING, {str(n), str(2 * n)})
    assert len(report['acceptedWindows']) == 2 and len(report['rejectedScaleWindows']) == 1
    assert offsets[n, 0] > .9
    assert np.all(offsets[n:2 * n + 1] == offsets[n - 1])
    assert offsets[-1, 0] < .2
