"""Explain transparent motion pixels using independent shape and same-frame surface evidence."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CoverageRays:
    """Nearest geometric triangle and side on the capture's pixel grid.

    Face IDs start at zero. A missing intersection has face ID -1. Exclude
    shell proxies from the active pass and report them separately.
    """

    face: np.ndarray
    back: np.ndarray


@dataclass(frozen=True)
class RegisteredCoverage:
    """A drawn color witness backed by a registered source's visible UV footprint.

    The caller certifies the source ID per sample after checking first-hit
    visibility, four source taps, alpha and part ownership. Use an empty ID
    wherever any of those checks is unavailable.
    """

    rays: CoverageRays
    rgba: np.ndarray
    source: np.ndarray


def diagnose_transparent_coverage(rgba, active, face_owner, registered, inferred, *,
                                  restored=None, proxy=None, reference_owner=None,
                                  wrong_binding=None, unbound=None, donor=None):
    """Attribute low-coverage pixels without assuming that a silhouette gap is a hole.

    All maps share the same pose, camera and output grid. The per-side tables
    are shaped (2, face_count), front first. A named registration is provenance,
    separate from source alpha and from the donor's actual drawn color.

    Independent reference owner -1 is undecided, 0 is established background
    and a positive value identifies a part. Mesh owner 0 is mixed or unlabeled.
    Supply wrong_binding only for a separately verified attachment mismatch.
    An unbound mask must come from material evidence, never from an RGB hue.
    A color-only update may preserve established opaque coverage without an
    independent posed shape reference. Any increase in alpha requires one.
    """
    rgba = np.asarray(rgba)
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError('Expected a byte RGBA capture')
    height, width = shape = rgba.shape[:2]
    face_owner = np.asarray(face_owner)
    registered = np.asarray(registered, dtype=str)
    inferred = np.asarray(inferred, dtype=bool)
    if (face_owner.ndim != 1 or not np.issubdtype(face_owner.dtype, np.integer)
            or not len(face_owner) or (face_owner < 0).any()
            or registered.shape != (2, len(face_owner)) or inferred.shape != registered.shape):
        raise ValueError('Expected owners and front/back material registries for the same mesh')

    empty = np.zeros(shape, bool)
    missing = np.full(shape, -1, dtype=np.int32)

    def rays_data(rays):
        if rays is None:
            return missing, empty
        face, back = np.asarray(rays.face), np.asarray(rays.back)
        if (face.shape != shape or back.shape != shape or back.dtype != np.bool_
                or not np.issubdtype(face.dtype, np.signedinteger)
                or (face < -1).any() or (face >= len(face_owner)).any()):
            raise ValueError('Expected signed face IDs and boolean sides on the capture grid')
        return face, back

    def mask_data(value):
        if value is None:
            return empty
        mask = np.asarray(value)
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError('Expected a boolean evidence mask on the capture grid')
        return mask

    live_face, live_back = rays_data(active)
    hidden_face, hidden_back = rays_data(restored)
    proxy = mask_data(proxy)
    wrong_binding = mask_data(wrong_binding)
    reference = missing if reference_owner is None else np.asarray(reference_owner)
    if (reference.shape != shape or not np.issubdtype(reference.dtype, np.signedinteger)
            or (reference < -1).any()):
        raise ValueError('Expected a signed independent part map on the capture grid')
    alpha = rgba[..., 3]
    low = alpha <= 16
    unbound = mask_data(unbound) & ~low
    active_hit = live_face >= 0
    hidden_hit = ~active_hit & (hidden_face >= 0)
    face = np.where(active_hit, live_face, hidden_face)
    back = np.where(active_hit, live_back, hidden_back)
    has_surface = active_hit | hidden_hit
    owner = np.where(has_surface, face_owner[face], 0)
    materials = registered[back.astype(np.intp), face]
    has_direct = has_surface & (materials != '')
    has_inferred = has_surface & inferred[back.astype(np.intp), face] & ~has_direct
    expected_part = reference > 0
    is_background = reference == 0
    recognized_part = owner > 0
    wrong_part = expected_part & recognized_part & (reference != owner)
    same_shape_part = expected_part & recognized_part & ~wrong_part

    color = empty
    if donor is not None:
        donor_face, donor_back = rays_data(donor.rays)
        paint, source = np.asarray(donor.rgba), np.asarray(donor.source, dtype=str)
        if paint.shape != rgba.shape or paint.dtype != np.uint8 or source.shape != shape:
            raise ValueError('Expected byte RGBA and source IDs from the recovery draw')
        new_coverage = (alpha == 0) & same_shape_part
        fixed_coverage = unbound & (alpha == paint[..., 3]) & recognized_part & ~wrong_part & ~is_background
        color = ((new_coverage | fixed_coverage) & active_hit & ~wrong_binding
                 & has_direct & (source == materials) & (paint[..., 3] >= 252)
                 & (live_face == donor_face) & (live_back == donor_back))

    covered = ~low & ~unbound
    classes = (
        ('wrongBinding', wrong_binding),
        ('visible', covered),
        ('confirmedBackground', is_background),
        ('differentPartOnRay', wrong_part),
        ('registeredColorReady', color),
        ('visibleUnboundColor', unbound),
        ('missingRegisteredBacking', active_hit & back & same_shape_part & ~has_direct),
        ('unregisteredBackSurface', has_surface & back & recognized_part & ~has_direct),
        ('inactiveSurface', hidden_hit),
        ('activeSurfaceLowCoverage', active_hit),
        ('missingDrawnGeometry', expected_part),
        ('proxyOnly', proxy),
    )
    names = tuple(name for name, _ in classes) + ('noActiveGeometryUnverified',)
    classifications = np.full(shape, len(classes), dtype=np.uint8)
    for code, (_, matches) in reversed(tuple(enumerate(classes))):
        classifications[matches] = code

    pixels = np.bincount(classifications.ravel(), minlength=len(names))
    color_sources, color_counts = np.unique(materials[color], return_counts=True)
    surface = (low | unbound | wrong_binding) & has_surface
    groups, memberships, counts = np.unique(np.column_stack((classifications[surface], owner[surface],
                                               back[surface], hidden_hit[surface],
                                               has_direct[surface], has_inferred[surface])),
                               axis=0, return_inverse=True, return_counts=True)
    coords = np.column_stack(np.nonzero(surface))[:, ::-1]
    lower = np.tile([width, height], (len(groups), 1))
    upper = np.full_like(lower, -1)
    np.minimum.at(lower, memberships, coords)
    np.maximum.at(upper, memberships, coords)
    part_counts = []
    for group, count, corner, extent in zip(groups, counts, lower, upper - lower + 1, strict=True):
        category, part, reverse, hidden, direct, guess = map(int, group)
        part_counts.append(dict(classification=names[category], owner=part,
                                side='back' if reverse else 'front', active=not hidden,
                                sourceEvidence='registered' if direct else 'inferred' if guess else 'missing',
                                pixels=int(count), box=[*map(int, corner), *map(int, extent)]))
    report = dict(schema='petgen-coverage-diagnostics-v1', rasterSize=[width, height],
                  pixelCounts={name: int(count) for name, count in zip(names, pixels, strict=True)},
                  sourcesWithRepairPixels={name: int(count) for name, count in
                                           zip(color_sources, color_counts, strict=True)},
                  unresolvedSourcePixels=int((low & has_surface & ~has_direct).sum()),
                  referenceBackgroundPainted=int((is_background & (rgba[..., 3] >= 128)).sum()),
                  proxyOnLowCoverage=int((proxy & low).sum()),
                  byPart=part_counts)
    return report, classifications, names, color
