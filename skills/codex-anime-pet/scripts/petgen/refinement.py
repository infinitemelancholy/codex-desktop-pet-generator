"""Edge-weighted local posterior refinement of unknown source-alpha pixels."""
import numpy as np
from scipy import ndimage
from skimage.color import rgb2lab
from skimage.segmentation import random_walker


def refine_unknown(rgba, owners, prompt_records, min_confidence=0.97, min_margin=0.94,
                   max_distance=4.0, beta=90):
    """Keep existing owners; propose nearby unknown pixels using RGB edge cost.

    Ownership IDs are positive integers, 0 is unknown/background. Explicit
    prompts must contain group/positive/negative in original pixel coordinates.
    Source RGB and alpha are never modified. Posterior is an uncalibrated graph
    probability, not visual acceptance. Negative prompts veto that label locally.
    """
    rgba = np.asarray(rgba)
    owners = np.asarray(owners)
    if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4 or owners.shape != rgba.shape[:2]:
        raise ValueError('Expected uint8 source RGBA and matching owner map')
    if np.any(owners < 0) or np.any((owners > 0) & (rgba[:, :, 3] == 0)):
        raise ValueError('Owner map must label visible source pixels only')
    ids = np.unique(owners[owners > 0])
    if not len(ids):
        raise ValueError('At least one existing semantic owner seed is required')
    foreground = rgba[:, :, 3] > 0
    markers = np.zeros(owners.shape, np.int32)
    # Only interiors anchor the graph; existing boundary ownership is retained
    # separately and cannot be changed by this refinement.
    for label in ids:
        markers[ndimage.binary_erosion(owners == label, iterations=1)] = label
    negative_veto = np.zeros((len(ids), *owners.shape), bool)
    seed_events = []
    for record in prompt_records:
        group = record['group']
        channel = int(np.flatnonzero(ids == group)[0])
        for x, y in record['positive']:
            if not (0 <= y < owners.shape[0] and 0 <= x < owners.shape[1]):
                raise ValueError('Prompt outside source')
            consistent = int(owners[y, x]) == group
            if consistent:
                markers[y, x] = group
            seed_events.append(dict(name=record['name'], group=group, xy=[x, y],
                                    used=consistent, existingOwner=int(owners[y, x])))
        for x, y in record['negative']:
            if not (0 <= y < owners.shape[0] and 0 <= x < owners.shape[1]):
                raise ValueError('Negative prompt outside source')
            negative_veto[channel, y, x] = True
    negative_veto = np.stack([ndimage.binary_dilation(v, iterations=1) for v in negative_veto])
    components, _ = ndimage.label(foreground)
    seeded_components = np.unique(components[markers > 0])
    active = foreground & np.isin(components, seeded_components)
    markers[~active] = -1
    lab = rgb2lab(rgba[:, :, :3].astype(np.float64) / 255)
    features = np.stack([lab[:, :, 0]/100, lab[:, :, 1]/128,
                         lab[:, :, 2]/128, rgba[:, :, 3].astype(np.float64)/255], axis=-1)
    posterior = random_walker(features, markers, beta=beta, mode='bf', tol=1e-7,
                              return_full_prob=True, channel_axis=-1)
    raw_range = [float(np.nanmin(posterior)),float(np.nanmax(posterior))]
    numerically_valid = np.isfinite(posterior).all(axis=0) & (posterior.min(axis=0)>=-0.001) & (posterior.max(axis=0)<=1.001)
    posterior = np.clip(np.nan_to_num(posterior), 0, 1).astype(np.float32)
    posterior[negative_veto] = 0
    choice = np.argmax(posterior, axis=0)
    sorted_prob = np.sort(posterior, axis=0)
    confidence = sorted_prob[-1]
    margin = sorted_prob[-1] - sorted_prob[-2] if len(ids)>1 else confidence
    nearest_seed_distance = ndimage.distance_transform_edt(markers <= 0)
    unknown = foreground & (owners == 0)
    added = (unknown & active & numerically_valid & (confidence >= min_confidence) &
             (margin >= min_margin) & (nearest_seed_distance <= max_distance))
    proposed = owners.copy()
    proposed[added] = ids[choice[added]]
    return dict(owners=proposed, added=added, posterior=posterior,
                confidence=confidence, margin=margin, distance=nearest_seed_distance,
                labels=ids, seed_events=seed_events,raw_probability_range=raw_range,
                settings=dict(min_confidence=min_confidence,min_margin=min_margin,
                              max_distance=max_distance,beta=beta))
