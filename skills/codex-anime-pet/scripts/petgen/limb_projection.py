"""Per-shot weak-perspective inference for visible limb segments."""
import numpy as np

from .rig import rotation_between


def calibrate_segment_lengths(deltas, confidence, shot_ids, *, minimum_score=.6,
                              quantile=.9, minimum_observations=12):
    """Estimate projected lengths at extension, pooled over homologous sides.

    Deltas are shaped [frame, side, segment, XY]. Confidence is the minimum
    usable endpoint score. An uncalibrated shot/segment keeps NaN so its
    original pose is retained when played back.
    """
    lengths = np.linalg.norm(deltas, axis=-1)
    anchors = np.isfinite(lengths) & (lengths > 0) & (confidence >= minimum_score)
    output = {}
    for shot in dict.fromkeys(shot_ids):
        frames = np.asarray(shot_ids) == shot
        reference = np.full(deltas.shape[2], np.nan)
        for segment in range(deltas.shape[2]):
            selected = lengths[frames, :, segment][anchors[frames, :, segment]]
            if len(selected) >= minimum_observations:
                reference[segment] = np.quantile(selected, quantile)
        output[shot] = reference
    return output


def weak_perspective_directions(deltas, confidence, shot_ids, calibration, *,
                                minimum_score=.45):
    """Lift observed source ratios to unit vectors in a positive-forward basis.

    Shortening establishes the depth magnitude under the camera model. The
    forward sign is an inference. No direction is returned for an unobserved
    or uncalibrated segment. Lengths longer than the estimate remain planar.
    """
    lengths = np.linalg.norm(deltas, axis=-1)
    references = np.asarray([calibration[shot] for shot in shot_ids])[:, None, :]
    usable = (np.isfinite(lengths) & (lengths > 0) & np.isfinite(references)
              & (references > 0) & (confidence >= minimum_score))
    denominator = np.maximum(lengths, references)
    projected = np.zeros_like(deltas, dtype=float)
    np.divide(deltas, denominator[..., None], where=usable[..., None], out=projected)
    normal = np.where(usable, np.sqrt(np.maximum(0., 1. - (projected * projected).sum(axis=-1))), 0.)
    return np.concatenate((projected, normal[..., None]), axis=-1), usable


def limit_inferred_elevation(directions, usable, shot_ids, times_ms, *, radians_per_second):
    """Limit inferred elevation on the existing clock, independently within each shot.

    Average the lower and upper rate envelopes, then taper toward the original
    planar pose at missing observations. Limb directions in the image plane
    stay fixed. The taper generates no depth for an unobserved frame.
    """
    angles = np.where(usable, np.arcsin(np.clip(directions[..., 2], 0., 1.)), 0.)
    lower, upper = angles.copy(), angles.copy()
    blackout = np.where(usable, np.inf, 0.)
    steps = np.diff(times_ms) * radians_per_second / 1000.
    cuts = np.asarray(shot_ids[1:]) != np.asarray(shot_ids[:-1])
    for first, second, increment in ((0, len(angles) - 1, 1), (len(angles) - 1, 0, -1)):
        for row in range(first, second, increment):
            next_row = row + increment
            edge = min(row, next_row)
            if cuts[edge]:
                continue
            step = steps[edge]
            lower[next_row] = np.minimum(lower[next_row], lower[row] + step)
            upper[next_row] = np.maximum(upper[next_row], upper[row] - step)
            blackout[next_row] = np.minimum(blackout[next_row], blackout[row] + step)
    elevation = np.minimum((lower + upper) * .5, blackout)
    planar = directions[..., :2]
    length = np.linalg.norm(planar, axis=-1)
    projected = np.zeros_like(planar)
    np.divide(planar * np.cos(elevation)[..., None], length[..., None],
              out=projected, where=usable[..., None])
    return np.concatenate((projected, np.sin(elevation)[..., None]), axis=-1)


def apply_limb_directions(world, offsets, parents, chains, directions, usable):
    """Aim each fitted parent with the smallest rotation from its existing pose.

    The caller runs standard FK on the returned local rotations. The initial
    shoulder position and the existing independent wrist orientation remain
    anchored. Other branches retain their original world rotations.
    """
    posed = world.copy()
    for side, chain in enumerate(chains):
        for segment, (parent, child) in enumerate(zip(chain, chain[1:])):
            if usable[side, segment]:
                original = world[parent] @ offsets[child]
                posed[parent] = rotation_between(original, directions[side, segment]) @ world[parent]
            elif segment:
                # An unobserved hinge keeps its original local angle.
                ancestor = parents[parent]
                posed[parent] = posed[ancestor] @ world[ancestor].T @ world[parent]
    local = posed.copy()
    children = parents >= 0
    local[children] = np.swapaxes(posed[parents[children]], 1, 2) @ posed[children]
    return local
