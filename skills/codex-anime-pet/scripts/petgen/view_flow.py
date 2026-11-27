"""Bake bidirectional displacement between adjacent registered views."""

import numpy as np


def bake_view_flow(atlas, tile_size, columns, sample_count):
    """Return the quarter-resolution RGBA displacement atlas for a full turn.

    Each populated tile describes one pair, from the current view to the next
    in RG and from the next view to the current in BA. The last view pairs with
    view zero. Vectors use full-resolution tile pixels, encoded around 128.
    """
    import cv2

    width, height = tile_size
    if min(width, height, columns, sample_count) < 1:
        raise ValueError('View flow needs positive tile dimensions, columns and view count')
    rows = (sample_count + columns - 1) // columns
    if (atlas.dtype != np.uint8 or atlas.ndim != 3 or atlas.shape[2] != 4
            or atlas.shape[0] < rows * height or atlas.shape[1] != columns * width):
        raise ValueError('View flow needs an RGBA byte atlas containing the declared color tiles')

    packed_width, packed_height = (width + 3) // 4, (height + 3) // 4
    result = np.full((rows * packed_height, columns * packed_width, 4), 128, dtype=np.uint8)
    work_width, work_height = max(16, width), max(16, height)
    scale = np.array([width / work_width, height / work_height], dtype=np.float32)
    unit = max(0.25, max(width, height) / 1536)
    xs, ys = np.meshgrid(np.arange(work_width, dtype=np.float32), np.arange(work_height, dtype=np.float32))
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    engine.setFinestScale(0)

    def grayscale(index):
        row, col = divmod(index, columns)
        rgba = atlas[row * height:(row + 1) * height, col * width:(col + 1) * width]
        alpha = rgba[..., 3:4] / 255
        rgb = np.asarray(rgba[..., :3] * alpha + 152 * (1 - alpha), dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if (work_width, work_height) != (width, height):
            gray = cv2.resize(gray, (work_width, work_height), interpolation=cv2.INTER_LINEAR)
        return gray

    def consistent_flow(forward, reverse):
        back = cv2.remap(reverse, xs + forward[..., 0], ys + forward[..., 1],
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        error = np.linalg.norm((forward + back) * scale, axis=2)
        confidence = np.clip(1.5 - 0.25 * error, 0, 1)
        return forward * scale * confidence[..., None]

    first = current = grayscale(0)
    for index in range(sample_count):
        following = grayscale(index + 1) if index + 1 < sample_count else first
        forward = engine.calc(current, following, None)
        reverse = engine.calc(following, current, None)
        fields = np.concatenate((consistent_flow(forward, reverse), consistent_flow(reverse, forward)), axis=2)
        reduced = cv2.resize(fields, (packed_width, packed_height), interpolation=cv2.INTER_AREA)
        packed = np.rint(np.clip(128 + reduced / unit, 1, 255)).astype(np.uint8)
        row, col = divmod(index, columns)
        result[row * packed_height:(row + 1) * packed_height,
               col * packed_width:(col + 1) * packed_width] = packed
        current = following
    return result
