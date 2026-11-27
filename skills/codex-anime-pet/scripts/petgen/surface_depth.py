"""Raster depth for projected material and wrist visibility."""
import numpy as np


def rasterize_nearest_depth(points, triangles, width, height):
    """Sample frontmost mesh depth at each integer raster coordinate."""
    depth = np.full((height, width), -np.inf)
    for start in range(0, len(triangles), 4096):
        vertices = points[triangles[start:start + 4096]]
        a, b, c = vertices.transpose(1, 0, 2)
        ab, ac = b - a, c - a
        determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        lo = np.maximum(np.ceil(vertices[:, :, :2].min(axis=1)).astype(int), 0)
        hi = np.minimum(np.floor(vertices[:, :, :2].max(axis=1)).astype(int), [width - 1, height - 1])
        size = np.maximum(hi - lo + 1, 0)
        count = size.prod(axis=1) * (np.abs(determinant) >= 1e-10)
        face = np.repeat(np.arange(len(vertices)), count)
        local = np.arange(len(face)) - np.repeat(np.cumsum(count) - count, count)
        x, y = (lo[face] + np.column_stack((local % size[face, 0], local // size[face, 0]))).T
        dx, dy = (np.column_stack((x, y)) - a[face, :2]).T
        wb = (dx * ac[face, 1] - dy * ac[face, 0]) / determinant[face]
        wc = (dy * ab[face, 0] - dx * ab[face, 1]) / determinant[face]
        hit = (wb >= -1e-7) & (wc >= -1e-7) & (wb + wc <= 1.0000001)
        z = a[face, 2] + wb * ab[face, 2] + wc * ac[face, 2]
        np.maximum.at(depth, (y[hit], x[hit]), z[hit])
    return depth


def bake_surface_depth(mesh, image_width, binding, bands):
    """Bake the front layer of each material group in its registered rest views."""
    width, tile_height = binding['tileSize']
    columns, samples = binding['columns'], binding['sampleCount']
    rows = (samples + columns - 1) // columns
    x0, y0, x1, y1 = binding['projectionBounds']
    center = (image_width - 1.) / 2.
    positions = mesh['positions']
    x = positions[:, 0] - center
    y = (positions[:, 1] + .5 - y0) * tile_height / (y1 - y0) - .5
    z = positions[:, 2]
    radius = max(1., float(np.max(np.hypot(x, z))))
    result = []
    for band in bands:
        top, height = band['top'], band['height']
        faces = mesh['triangles'][np.isin(mesh['face_owners'], band['owners'])]
        faces = faces[(y[faces].max(axis=1) >= top) & (y[faces].min(axis=1) < top + height)]
        packed = np.zeros((height * rows, width * columns, 4), dtype=np.uint8)
        for index in range(samples):
            angle = -2. * np.pi * index / samples
            c, s = np.cos(angle), np.sin(angle)
            u = (center + c*x + s*z + .5 - x0) * width / (x1 - x0) - .5
            points = np.column_stack((u, y - top, -s*x + c*z))
            depth = rasterize_nearest_depth(points, faces, width, height)
            present = np.isfinite(depth)
            code = np.rint((depth[present] / radius + 1.) * 32767.5).clip(0, 65535).astype(np.uint16)
            row, col = divmod(index, columns)
            tile = packed[row*height:(row+1)*height, col*width:(col+1)*width]
            tile[present, 0] = code >> 8
            tile[present, 1] = code & 255
            tile[present, 3] = 255
        result.append(packed)
    return result, radius
