"""Create reviewed directional-atlas paint from local image correspondences.

All control points and grid coordinates are pixel centers in (x, y) order.
Visibility masks are defined in destination coordinates. A white visibility
pixel selects the first aligned image and a black pixel selects the second.
Gray pixels antialias the edge between these surfaces.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def premultiply(rgba):
    """Convert straight RGBA bytes to float premultiplied RGBA in [0, 255]."""
    return np.dstack((rgba[..., :3] * (rgba[..., 3:] / 255), rgba[..., 3])).astype(np.float32)


def straight_rgba(premultiplied):
    """Convert premultiplied RGBA back to straight RGBA bytes."""
    rgb = premultiplied[..., :3]
    alpha = premultiplied[..., 3:4]
    straight = np.divide(rgb * 255, alpha, out=np.zeros_like(rgb), where=alpha > 1e-6)
    return np.rint(np.clip(np.concatenate((straight, alpha), axis=2), 0, 255)).astype(np.uint8)


def warp_premultiplied(rgba, source_points, destination_points, grid, *, smoothing=0.00008):
    """Align a source to the destination grid using an inverse thin-plate spline."""
    import cv2
    from scipy.interpolate import RBFInterpolator

    source = np.asarray(source_points, dtype=np.float32)
    destination = np.asarray(destination_points, dtype=np.float32)
    if (source.shape != destination.shape or source.ndim != 2
            or source.shape[1] != 2 or len(source) < 3
            or not np.isfinite(source).all() or not np.isfinite(destination).all()):
        raise ValueError('Paint correspondence needs at least three matching finite (x, y) pairs')
    if np.linalg.matrix_rank(destination - destination[0]) < 2:
        raise ValueError('Destination paint control points must not be collinear')
    if len(np.unique(destination, axis=0)) != len(destination):
        raise ValueError('Destination paint control points must be unique')
    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError('Paint correspondence smoothing must be finite and nonnegative')
    # Fit displacement to preserve the original coordinate system outside
    # the controls. Scaling coordinates gives smoothing a stable pixel unit.
    scale = 100
    transform = RBFInterpolator(destination / scale, (source - destination) / scale,
                                kernel='thin_plate_spline', smoothing=smoothing)
    mapped = grid + (scale * transform(grid.reshape(-1, 2) / scale)).reshape(grid.shape)
    x, y = mapped.astype(np.float32).transpose(2, 0, 1)
    return cv2.remap(premultiply(rgba), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def select_visibility(first, second, visibility):
    """Compose aligned premultiplied surfaces across an authored visibility edge."""
    weight = np.asarray(visibility)[..., None]
    return first * weight + second * (1 - weight)


def paint_region(target, painted, coverage):
    """Apply premultiplied paint, preserving the input bytes outside coverage."""
    result = target.copy()
    active = coverage > 0
    mixed = select_visibility(painted, premultiply(target), coverage)
    result[active] = straight_rgba(mixed)[active]
    return result


def reviewed_patch(atlas, box, first, second, visibility, *, coverage=None):
    """Return an atlas-sized RGBA image and a binary mask for reviewedPatches.

    Each source tuple is (RGBA image, source points, destination points).
    Box is (left, top, right, bottom) in atlas pixels, while the grid and
    destination points are local to that box. Visibility and optional
    coverage arrays use [0, 1] and have the box's height and width.
    """
    left, top, right, bottom = box
    if not (0 <= left < right <= atlas.shape[1] and 0 <= top < bottom <= atlas.shape[0]):
        raise ValueError('The paint box must fit inside the target atlas')
    size = (bottom - top, right - left)
    visibility = np.asarray(visibility)
    if coverage is not None:
        coverage = np.asarray(coverage)
    masks = (visibility,) if coverage is None else (visibility, coverage)
    for mask in masks:
        if (mask.shape != size or not np.isfinite(mask).all()
                or mask.min() < 0 or mask.max() > 1):
            raise ValueError('Paint masks must match the box and use values in [0, 1]')
    y, x = np.indices(size, dtype=np.float32)
    grid = np.stack((x, y), axis=2)
    visible = select_visibility(warp_premultiplied(*first, grid),
                                warp_premultiplied(*second, grid), visibility)
    target = atlas[top:bottom, left:right]
    replacement = straight_rgba(visible) if coverage is None else paint_region(target, visible, coverage)
    output = atlas.copy()
    output[top:bottom, left:right] = replacement
    mask = np.zeros(atlas.shape[:2], dtype=np.uint8)
    mask[top:bottom, left:right] = np.any(target != replacement, axis=2) * 255
    return output, mask


def main():
    """Read a local JSON paint recipe and save reviewedPatches input PNGs."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('recipe', type=Path,
                        help='JSON with atlas, box, first, second, visibility, and optional coverage. '
                             'Each source has image, sourcePoints, and destinationPoints.')
    parser.add_argument('--texture', type=Path, required=True, help='Output atlas-sized RGBA PNG')
    parser.add_argument('--mask', type=Path, required=True, help='Output atlas-sized binary grayscale PNG')
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text(encoding='utf-8'))
    parent = args.recipe.parent

    def read_image(name, mode):
        with Image.open(parent / name) as image:
            return np.asarray(image.convert(mode))

    def source(key):
        entry = recipe[key]
        return read_image(entry['image'], 'RGBA'), entry['sourcePoints'], entry['destinationPoints']

    visibility = read_image(recipe['visibility'], 'L') / 255
    coverage = read_image(recipe['coverage'], 'L') / 255 if 'coverage' in recipe else None
    texture, mask = reviewed_patch(read_image(recipe['atlas'], 'RGBA'), recipe['box'],
                                   source('first'), source('second'), visibility, coverage=coverage)
    Image.fromarray(texture).save(args.texture)
    Image.fromarray(mask).save(args.mask)


if __name__ == '__main__':
    main()
