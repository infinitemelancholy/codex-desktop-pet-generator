"""Periodic hair settling on the original loop key times."""

import numpy as np
from scipy.spatial.transform import Rotation

from .hair_secondary import _constrain_hair, _contact_residual, _prepare_hair, _step_hair


def simulate_hair_cycle(times, head_rotations, head_positions, guide, *, period, hold=None,
                        capsules=None, reset=None, strand_radius=0., stiffness=64., damping=12.,
                        bend_degrees=18., maximum_step=1/120):
    """Return periodic key positions and contact residuals, or None on an open/unstable loop.

    Times are in seconds and include the original key at the period end. A hold
    or reset at index i applies to the interval ending at that key. A reset at
    index zero identifies an authored cut at the wrap.
    """
    (times, rotations, positions, guide, resets, capsules, cosine, sine, axis, lengths,
     quaternions, rigid) = _prepare_hair(times, head_rotations, head_positions, guide, capsules, reset,
                                        strand_radius, stiffness, damping, bend_degrees, maximum_step)
    if len(times) < 2 or times[0] != 0 or times[-1] != period:
        raise ValueError('Periodic hair needs keys at zero and the original loop duration')
    holds = np.zeros(len(times), dtype=bool) if hold is None else np.asarray(hold, dtype=bool)
    if holds.shape != times.shape:
        raise ValueError('Held exposures must align with the actor times')
    total_length = lengths.sum()
    space_tolerance = total_length * 1e-7
    if not resets[0] and (
            not np.allclose(rigid[0], rigid[-1], rtol=0., atol=space_tolerance)
            or not np.allclose(rotations[0], rotations[-1], rtol=0., atol=1e-7)
            or not np.allclose(capsules[0], capsules[-1], rtol=0., atol=space_tolerance)):
        return None

    durations = np.diff(times)
    counts = np.ceil(durations / maximum_step).astype(int)
    steps = durations / counts
    key_axes = np.einsum('tij,nj->tni', rotations, axis)
    intervals = []
    for i, count in enumerate(counts, start=1):
        if resets[i]:
            intervals.append(None)
            continue
        if holds[i]:
            intervals.append((np.broadcast_to(rigid[i-1], (count, *guide.shape)),
                              np.broadcast_to(key_axes[i-1], (count, *axis.shape)),
                              np.broadcast_to(capsules[i-1], (count, *capsules.shape[1:]))))
            continue
        fractions = np.arange(1, count + 1) / count
        start, end = quaternions[i-1], quaternions[i]
        if start @ end < 0:
            end = -end
        mix = fractions[:, None]
        orientation = Rotation.from_quat((1 - mix) * start + mix * end).as_matrix()
        heads = (1 - mix) * positions[i-1] + mix * positions[i]
        targets = np.einsum('tij,nj->tni', orientation, guide) + heads[:, None]
        axes = np.einsum('tij,nj->tni', orientation, axis)
        mix = mix[..., None]
        bodies = (1 - mix) * capsules[i-1] + mix * capsules[i]
        intervals.append((targets, axes, bodies))

    current = rigid[0].copy()
    velocity = np.zeros_like(guide)
    result = rigid.copy()
    for _ in range(12):
        start_velocity = velocity.copy()
        result[0] = current
        for i, interval in enumerate(intervals, start=1):
            if interval is None:
                current = rigid[i].copy()
                velocity.fill(0.)
            else:
                for targets, axes, bodies in zip(*interval, strict=True):
                    current, velocity = _step_hair(current, velocity, targets, axes, lengths, bodies,
                                                   strand_radius, cosine, sine, stiffness, damping, steps[i-1])
                if holds[i]:
                    _constrain_hair(current, rigid[i, 0], key_axes[i], lengths, capsules[i],
                                    strand_radius, cosine, sine)
            result[i] = current
        if resets[0]:
            break
        if (np.max(np.abs(current - result[0])) <= space_tolerance
                and np.max(np.abs(velocity - start_velocity)) <= total_length * 1e-6):
            # The runtime interpolator joins the endpoint jets only at identical keys.
            result[-1] = result[0]
            break
    else:
        return None
    return result, _contact_residual(result, capsules, strand_radius)
