from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.limb_depth import _fit_elevations, _swapped_sides, refine_arm_depth
from petgen.rig import forward_kinematics
from petgen.source_depth import COORDINATES


def _arm_case():
    rest = np.array([[0., 0., 0.], [0., 10., 0.], [0., 20., 0.], [0., 30., 0.]])
    rig = dict(joint_names=['root', 'shoulder', 'elbow', 'wrist'],
               joint_parents=np.array([-1, 0, 1, 2]), joint_rest=rest,
               joint_offsets=np.array([[0., 0., 0.], [0., 10., 0.],
                                       [0., 10., 0.], [0., 10., 0.]]))
    local = np.repeat(np.eye(3)[None], 4, axis=0)
    posed, world = forward_kinematics(rig, local)
    sample = dict(local_rotations=local, joint_positions=posed, joint_rotations=world,
                  root_translation=np.zeros(3), evidence={})
    actor = dict(inferenceKind='detected-person', actorTrackId='single',
                 worldDepthEvidence=dict(coordinateSpace=COORDINATES, state='estimated', measuredDepth=False),
                 joints=[dict(name='right_shoulder', score=.95, worldScore=.95, worldXYZ=[0., 0., 0.]),
                         dict(name='right_elbow', score=.95, worldScore=.95, worldXYZ=[0., 1., 1.]),
                         dict(name='right_wrist', score=.95)])
    frame = dict(detectionState='detected', shotId=0, ptsMs=0., durationMs=1000. / 60.,
                 observations=[actor])
    mapping = dict(shoulder='right_shoulder', elbow='right_elbow', wrist='right_wrist')
    return rig, sample, frame, actor, mapping


def test_matched_world_depth_does_not_invent_an_angle_for_missing_wrist():
    rig, sample, frame, actor, mapping = _arm_case()
    result = refine_arm_depth([frame], [actor], [sample], rig, mapping, .45)
    assert result == dict(estimatedWorldArmDepth=True, observedArmSegments=1,
                          appliedArmSegments=1, poseFrames=1, suspectedSideSwapFrames=0)
    segments = np.diff(sample['joint_positions'][1:], axis=0)
    np.testing.assert_allclose(np.linalg.norm(segments, axis=1), [10., 10.])
    np.testing.assert_allclose(segments[0] / 10., [0., 2. ** -.5, -2. ** -.5], atol=1e-12)
    np.testing.assert_allclose(segments[1], [0., 10., 0.], atol=1e-12)
    assert sample['evidence']['worldEstimatedDepthJoints'] == ['elbow']


def test_legacy_multisubject_and_low_confidence_keep_original_pose():
    for unavailable in ('legacy', 'multi-subject', 'low-confidence', 'ambiguous', 'unlabelled',
                        'wrong-basis', 'missing-world-score', 'low-world-score'):
        rig, sample, frame, actor, mapping = _arm_case()
        old = deepcopy(sample)
        if unavailable == 'legacy':
            for joint in actor['joints']:
                joint.pop('worldXYZ', None)
        elif unavailable == 'multi-subject':
            frame['observations'].append(deepcopy(actor))
        elif unavailable == 'low-confidence':
            actor['joints'][1]['score'] = .44
        elif unavailable == 'ambiguous':
            actor['identityAmbiguous'] = True
        elif unavailable == 'unlabelled':
            actor.pop('worldDepthEvidence')
        elif unavailable == 'wrong-basis':
            actor['worldDepthEvidence']['coordinateSpace'] = 'meters-right-up-near'
        elif unavailable == 'missing-world-score':
            actor['joints'][1].pop('worldScore')
        else:
            actor['joints'][1]['worldScore'] = .44
        result = refine_arm_depth([frame], [actor], [sample], rig, mapping, .45)
        assert result['observedArmSegments'] == result['poseFrames'] == 0
        for key in sample:
            np.testing.assert_array_equal(sample[key], old[key])


def test_depth_does_not_unmask_azimuth_jump_past_existing_angular_budget():
    # The real AIST arm crossed a confidence threshold as its planar azimuth
    # jumped about 40 degrees. At its previous steep elevation, the old 3D
    # step was much smaller. The depth estimate must respect that same step.
    azimuth = np.deg2rad([155., 155., 155., 115., 115., 115.])
    elevation = np.deg2rad([76., 76., 76., 72., 72., 72.])
    axes = np.column_stack((np.cos(elevation) * np.cos(azimuth),
                            np.cos(elevation) * np.sin(azimuth), np.sin(elevation)))
    requested = np.deg2rad([-28., -28., -28., np.nan, -28., -28.])
    clock = np.arange(len(axes)) * 1000. / 60.
    fitted = _fit_elevations(axes, requested, clock)
    baseline_dot = np.einsum('ij,ij->i', axes[:-1], axes[1:])
    fitted_dot = np.einsum('ij,ij->i', fitted[:-1], fitted[1:])
    np.testing.assert_array_equal(fitted[3], axes[3])
    np.testing.assert_allclose(np.arctan2(fitted[:, 1], fitted[:, 0]), azimuth)
    assert np.all(fitted_dot >= np.minimum(baseline_dot, np.cos(.1)) - 1e-12)
    assert np.any(fitted != axes)


def test_explicit_camera_cut_lets_next_shot_resolve_its_own_elevation():
    rig, sample, frame, actor, mapping = _arm_case()
    next_frame = dict(frame, shotId=1, ptsMs=1000. / 60.)
    samples = [sample, deepcopy(sample)]
    next_actor = deepcopy(actor)
    next_actor['joints'][1]['worldXYZ'] = [0., 1., -1.]
    next_frame['observations'] = [next_actor]
    result = refine_arm_depth([frame, next_frame], [actor, next_actor], samples, rig, mapping, .45)
    assert result['poseFrames'] == 2
    slope = [p['joint_positions'][2, 2] - p['joint_positions'][1, 2] for p in samples]
    np.testing.assert_allclose(slope, [-10. * 2. ** -.5, 10. * 2. ** -.5])


def test_op_bilateral_label_swap_does_not_treat_one_crossing_wrist_as_a_side_swap():
    joints = {side + '_' + part: dict(x=sign * width, y=index * 10., score=.8)
              for side, sign in [('left', -1), ('right', 1)]
              for index, (part, width) in enumerate([('shoulder', 12), ('elbow', 27), ('wrist', 40)])}
    wrist_cross = deepcopy(joints)
    for name in ('left_wrist', 'right_wrist'):
        wrist_cross[name]['x'] *= -1
    label_swap = {name: {**point, 'x': -point['x']} for name, point in joints.items()}
    source = [joints, wrist_cross, joints, label_swap, label_swap, joints]
    clock = np.arange(len(source)) * 1000. / 24.
    np.testing.assert_array_equal(_swapped_sides(source, clock, .45),
                                  [False, False, False, True, True, False])


def test_swapped_poses_keep_existing_axes_and_report_the_source_exposure():
    rig, sample, frame, actor, mapping = _arm_case()
    rig['joint_names'].extend(['otherShoulder', 'otherElbow', 'otherWrist'])
    rig['joint_parents'] = np.r_[rig['joint_parents'], 0, 4, 5]
    rig['joint_offsets'] = np.vstack((rig['joint_offsets'], [[-5, 0, 0], [0, 10, 0], [0, 10, 0]]))
    rig['joint_rest'] = np.vstack((rig['joint_rest'], [[-5, 0, 0], [-5, 10, 0], [-5, 20, 0]]))
    local = np.repeat(np.eye(3)[None], 7, axis=0)
    posed, world = forward_kinematics(rig, local)
    sample.update(local_rotations=local, joint_positions=posed, joint_rotations=world)
    mapping.update(otherShoulder='left_shoulder', otherElbow='left_elbow', otherWrist='left_wrist')
    actor['joints'] = [dict(name=side+'_'+part, x=sign*(10.+index), y=10.*index,
                           score=.95, worldScore=.9, worldXYZ=[sign*.1, index*.2, index*.2])
                       for side, sign in [('left', -1), ('right', 1)]
                       for index, part in enumerate(('shoulder', 'elbow', 'wrist'))]
    donor = deepcopy(actor)
    for point in donor['joints']:
        point['x'] *= -1
    actors = [actor, donor, donor, actor]
    frames = [dict(frame, ptsMs=i*1000./60., observations=[value]) for i, value in enumerate(actors)]
    samples = [deepcopy(sample) for _ in actors]
    stats = refine_arm_depth(frames, actors, samples, rig, mapping, .45)
    assert stats['suspectedSideSwapFrames'] == 2
    for index in (1, 2):
        assert samples[index]['evidence']['worldDepthSuppressedReason'] == 'bilateral-label-swap'
        np.testing.assert_array_equal(samples[index]['joint_positions'], posed)
    for index in (0, 3):
        assert 'worldDepthSuppressedReason' not in samples[index]['evidence']
