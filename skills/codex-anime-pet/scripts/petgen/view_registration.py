"""Measure silhouette conflicts between registered orthographic source views."""

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates


def _camera(view):
    camera = view["camera"]
    basis = np.asarray([camera["right"], camera["down"], camera["toward"]], dtype=float)
    return basis, np.asarray(camera["center"]), np.asarray(camera["principalPoint"]), camera["pixelsPerUnit"]


def _front_rays(pixels, camera, bounds):
    basis, center, principal, scale = camera
    origins = ((pixels - principal) / scale) @ basis[:2] + center
    direction = basis[2]
    moving = np.abs(direction) > 1e-10
    planes = (bounds[:, None, moving] - origins[None, :, moving]) / direction[moving]
    near = planes.min(axis=0).max(axis=1)
    far = planes.max(axis=0).min(axis=1)
    inside = ((origins[:, ~moving] >= bounds[0, ~moving])
              & (origins[:, ~moving] <= bounds[1, ~moving])).all(axis=1)
    return origins, direction, near, far, inside & (far > near)


def _witness(pixels, distances, grids, levels, sole, maximum):
    rows = []
    for index in np.flatnonzero(sole)[:maximum]:
        candidates = np.flatnonzero(levels[index])
        depth = candidates[np.argmax(distances[index, candidates])]
        rows.append({
            "frontPixel": pixels[index].tolist(),
            "viewPixel": grids[index, depth].round(3).tolist(),
            "signedDistancePx": round(float(distances[index, depth]), 3),
        })
    return rows


def audit_view_registration(views, bounds, resolution, *, silhouette_alpha_threshold=0,
                            conflict_tolerance_px=2.0, max_witnesses=12,
                            max_front_samples=32768):
    """Audit exact source silhouettes using the build's registered camera bases.

    Call with the same normalized views, world bounds and grid resolution as
    build_visual_hull. Each front foreground pixel is traced through the build
    bounds. A sole veto exists when lifting only one specific donor's constraint
    makes at least one depth feasible on that ray. Counts may overlap across
    donors because two different depths can yield different sole vetoes.

    Depth is sampled at no more than half the smallest build grid spacing.
    Nominal support uses the same alpha threshold and signed distance convention
    as the hull. The tolerance count repeats the test after allowing the declared
    conflict margin, in pixels, equally across all donors. Existing per-pixel
    reconstruction tolerances are not applied to this raw-source diagnosis.
    The default two-pixel margin measures raster-size residuals separately;
    the audit reports evidence and does not approve or replace a registered view.
    Large sources use deterministic equal-mass strata over the foreground
    raster. Their counters refer to measured rays, without extrapolation.
    Use max_front_samples=None for a full census.
    """
    if not np.isfinite(conflict_tolerance_px) or conflict_tolerance_px < 0:
        raise ValueError("Conflict tolerance must be a finite nonnegative pixel distance")
    if not isinstance(max_witnesses, int) or max_witnesses < 0:
        raise ValueError("Witness limit must be a nonnegative integer")
    if max_front_samples is not None and (not isinstance(max_front_samples, int) or max_front_samples < 1):
        raise ValueError("Front sample limit must be a positive integer or None")

    front = next(view for view in views if view["view"] == "front")
    donors = [view for view in views if view is not front]
    masks = [view["rgba"][:, :, 3] > silhouette_alpha_threshold for view in donors]
    fields = [
        (distance_transform_edt(mask) - distance_transform_edt(~mask)).astype(np.float32)
        for mask in masks
    ]
    front_mask = front["rgba"][:, :, 3] > silhouette_alpha_threshold
    pixels = np.column_stack(np.nonzero(front_mask)[::-1])
    foreground_count = len(pixels)
    if max_front_samples is not None and foreground_count > max_front_samples:
        edges = np.linspace(0, foreground_count, max_front_samples + 1, dtype=np.intp)
        offsets = (np.random.default_rng(0).random(max_front_samples) * np.diff(edges)).astype(np.intp)
        pixels = pixels[edges[:-1] + offsets]
    bounds = np.asarray(bounds, dtype=float)
    front_camera = _camera(front)
    origins, direction, near, far, valid = _front_rays(pixels, front_camera, bounds)
    step = float(np.min((bounds[1] - bounds[0]) / (np.asarray(resolution) - 1))) * .5
    depth_count = int(np.ceil(((bounds[1] - bounds[0]) @ np.abs(direction)) / step)) + 1
    fractions = np.linspace(0., 1., depth_count)
    donors_cameras = [_camera(view) for view in donors]
    statistics = []
    for view, mask, camera in zip(donors, masks, donors_cameras):
        angle = np.degrees(np.arccos(np.clip(direction @ camera[0][2], -1, 1)))
        statistics.append({
            "view": view["view"],
            "sourceId": view.get("sourceId"),
            "cameraAxisToFrontDegrees": round(float(angle), 4),
            "foregroundTouchesImageBorder": bool(mask[0].any() or mask[-1].any()
                                                 or mask[:, 0].any() or mask[:, -1].any()),
            "soleVetoPixels": 0,
            "soleVetoBeyondTolerancePixels": 0,
            "soleVetoFrontBounds": None,
            "witnesses": [],
        })
    conflicts = conflicts_beyond = 0
    # Bound the array volume by sample count and registered camera count.
    batch_size = max(1, 262144 // (depth_count * max(1, len(donors))))
    ids = np.flatnonzero(valid)
    for start in range(0, len(ids), batch_size):
        selected = ids[start:start + batch_size]
        depths = near[selected, None] + (far[selected] - near[selected])[:, None] * fractions
        points = origins[selected, None] + depths[:, :, None] * direction
        grids = []
        samples = []
        for field, (basis, center, principal, scale) in zip(fields, donors_cameras):
            xy = ((points - center) @ basis[:2].T) * scale + principal
            grids.append(xy)
            outside_distance = -float(max(field.shape) + conflict_tolerance_px + 1)
            samples.append(map_coordinates(field, [xy[:, :, 1], xy[:, :, 0]], order=1,
                                           mode="constant", cval=outside_distance, prefilter=False))
        if not samples:
            continue
        margins = np.stack(samples)
        missing, beyond = margins <= 0, margins < -conflict_tolerance_px
        count = missing.sum(axis=0)
        count_beyond = beyond.sum(axis=0)
        no_depth = np.all(count > 0, axis=1)
        no_depth_beyond = np.all(count_beyond > 0, axis=1)
        conflicts += int(no_depth.sum())
        conflicts_beyond += int(no_depth_beyond.sum())
        for i, entry in enumerate(statistics):
            sole = (count == 1) & missing[i]
            only_one = no_depth & sole.any(axis=1)
            tolerant_sole = (count_beyond == 1) & beyond[i]
            only_one_beyond = no_depth_beyond & tolerant_sole.any(axis=1)
            entry["soleVetoPixels"] += int(only_one.sum())
            entry["soleVetoBeyondTolerancePixels"] += int(only_one_beyond.sum())
            if only_one.any():
                affected = pixels[selected][only_one]
                low, high = affected.min(axis=0), affected.max(axis=0)
                prior = entry["soleVetoFrontBounds"]
                if prior is not None:
                    low, high = np.minimum(low, prior[:2]), np.maximum(high, prior[2:])
                entry["soleVetoFrontBounds"] = np.concatenate((low, high)).tolist()
            witness_count = max_witnesses - len(entry["witnesses"])
            if witness_count:
                entry["witnesses"].extend(_witness(pixels[selected], margins[i], grids[i], sole,
                                                   only_one, witness_count))
    for entry in statistics:
        if entry["soleVetoBeyondTolerancePixels"]:
            entry["followUp"] = "Review this view's alignment and matching rest-pose silhouette"
        elif entry["soleVetoPixels"]:
            entry["followUp"] = "Inspect near-edge overlap before using this silhouette as a hard constraint"
    return {
        "measurement": "raw-source-orthographic-raster",
        "frontSourceId": front.get("sourceId"),
        "silhouetteAlphaThreshold": silhouette_alpha_threshold,
        "frontForegroundPixels": foreground_count,
        "frontSampledPixels": len(pixels),
        "sampling": "equal-mass-foreground-strata" if len(pixels) < foreground_count else "all-foreground",
        "frontPixelsOutsideReconstructionBounds": int((~valid).sum()),
        "unresolvedFrontPixels": conflicts,
        "unresolvedFrontPixelsBeyondTolerance": conflicts_beyond,
        "conflictTolerancePx": float(conflict_tolerance_px),
        "maximumRayStepWorldUnits": step,
        "depthSamplesPerRay": depth_count,
        "views": statistics,
    }
