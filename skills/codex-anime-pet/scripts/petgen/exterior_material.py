"""Project extra registered photographs onto unpainted exterior triangles."""
from collections import defaultdict

import numpy as np

from .surfaces import _front_area_unoccluded, _owned_chart_footprints, registered_camera_view


def bind_exterior_material(hull, inferred, base_views, views, atlas, evidence, uv):
    """Retain the existing silhouette, skin and charts, including partial charts."""
    corners = hull['positions'][hull['triangles']]
    owners = hull['face_owners']
    missing = ~hull['known_faces'] & ~inferred
    claimed = np.zeros(len(corners), dtype=owners.dtype)
    conflict = np.zeros(len(corners), bool)
    corroborated = np.zeros(len(corners), bool)
    first_direction = np.zeros((len(corners), 3))
    best = np.full(len(corners), -np.inf)
    donor = np.full(len(corners), -1, np.intp)
    charts = np.zeros_like(uv)
    for index, view in enumerate(views):
        camera = registered_camera_view(view)
        basis = camera['basis']
        projected = (corners - camera['center']) @ basis.T
        projected[..., :2] = projected[..., :2] * camera['scale'] + camera['principal']
        height, width = camera['owner'].shape
        facing = hull['face_normals'] @ basis[2]
        faces = np.flatnonzero(missing & (facing > 1e-6))
        chart = projected[faces, :, :2]
        inside = ((np.floor(chart.min(axis=1)) >= 0)
                  & (np.ceil(chart.max(axis=1)) < [width, height])).all(axis=1)
        faces = faces[inside]
        centers = np.floor(projected[faces, :, :2].mean(axis=1) + .5).astype(np.intp)
        labels = camera['owner'][centers[:, 1], centers[:, 0]]
        eligible = np.zeros(len(faces), bool)
        for label in np.unique(labels[labels > 0]):
            rows = np.flatnonzero(labels == label)
            valid = (camera['owner'] == label) & (camera['image'][..., 3] == 255)
            eligible[rows] = _owned_chart_footprints(projected[faces[rows], :, :2], valid)
        rows = np.flatnonzero(eligible)
        if not len(rows):
            continue
        rows = rows[_front_area_unoccluded(projected, faces[rows])]
        visible, labels = faces[rows], labels[rows]
        conflict[visible] |= ((claimed[visible] != 0) & (claimed[visible] != labels))
        first = claimed[visible] == 0
        first_direction[visible[first]] = basis[2]
        corroborated[visible] |= (~first & (first_direction[visible] @ basis[2] < np.cos(np.radians(10))))
        claimed[visible] = labels
        selected = visible[facing[visible] > best[visible]]
        best[selected] = facing[selected]
        donor[selected] = index
        charts[selected] = projected[selected, :, :2]

    # With no part label on the original hull, require independent views of
    # the same fully visible, opaque part before attaching its artwork.
    supported = ((owners == claimed) | ((owners == 0) & corroborated)) & ~conflict & (donor >= 0)
    counts = dict.fromkeys((view['sourceId'] for view in views), 0)
    faces = np.flatnonzero(supported)
    if not len(faces):
        return atlas, evidence, uv, counts

    size = np.asarray(atlas.shape[1::-1])
    reserved = _reserve_base_texels(atlas, evidence, uv, base_views)
    placements = _pack_chart_crops(reserved, faces, donor, charts, views)
    if not placements:
        return atlas, evidence, uv, counts

    packed = atlas.copy()
    marks = evidence.copy()
    uv = uv.copy()
    for index, faces, low, high, target in placements:
        x0, y0 = low
        x1, y1 = high
        x, y = target
        image = views[index]['rgba'][y0:y1, x0:x1]
        h, w = image.shape[:2]
        packed[y:y+h, x:x+w] = image
        marks[y:y+h, x:x+w, 1] = np.where(image[..., 3] == 255, 255, 0)
        uv[faces] = (charts[faces] + .5 - low + target) / size
        hull['known_faces'][faces] = True
        hull['face_source_index'][faces] = len(base_views) + index
        counts[views[index]['sourceId']] += len(faces)
    return packed, marks, uv, counts


def _reserve_base_texels(atlas, evidence, uv, base_views):
    height, width = atlas.shape[:2]
    pixel = uv * [width, height]
    # Keep existing normalized UVs, the source artwork, and sampling gutters.
    low = np.clip(np.floor(pixel.min(axis=1)).astype(np.intp) - 2, [0, 0], [width, height])
    high = np.clip(np.ceil(pixel.max(axis=1)).astype(np.intp) + 3, [0, 0], [width, height])
    occupied = np.zeros((height+1, width+1), dtype=np.int32)
    x0, y0 = low.T
    x1, y1 = high.T
    for x, y, count in ((x0, y0, 1), (x1, y1, 1), (x0, y1, -1), (x1, y0, -1)):
        np.add.at(occupied, (y, x), count)
    reserved = (occupied.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)[:-1, :-1] > 0)
    reserved |= np.any(atlas != 0, axis=2) | np.any(evidence[..., :2] != 0, axis=2)
    # The canonical chart can also be read by face-material and elevation paths.
    start = 0
    for view in base_views:
        h, w = view['rgba'].shape[:2]
        if view['view'] == 'front':
            reserved[:h+2, max(0, start-2):start+w+2] = True
        start += w
    return reserved


def _pack_chart_crops(reserved, faces, donor, charts, views):
    """Pack bounded donor groups into unused atlas texels without resizing."""
    height, width = reserved.shape
    pending = faces
    placements = []
    integral = None
    for cell_size in (96, 48, 24):
        if not len(pending) or reserved.all():
            break
        grouped = defaultdict(list)
        cells = np.floor(charts[pending].mean(axis=1) / cell_size).astype(np.intp)
        for face, index, (col, row) in zip(pending, donor[pending], cells, strict=True):
            grouped[index, col, row].append(face)
        crops = []
        for (index, _, _), group in grouped.items():
            selected = charts[group]
            low = np.maximum(0, np.floor(selected.min(axis=(0, 1))).astype(np.intp) - 2)
            high = np.minimum(views[index]['rgba'].shape[1::-1],
                              np.ceil(selected.max(axis=(0, 1))).astype(np.intp) + 3)
            crops.append((index, group, low, high))
        pending = []
        for index, group, low, high in sorted(crops, key=lambda item: -np.prod(item[3] - item[2])):
            w, h = high - low
            if w > width or h > height:
                pending.extend(group)
                continue
            if integral is None:
                integral = np.pad(reserved.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32), ((1, 0), (1, 0)))
            occupied = integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]
            y, x = divmod(int(occupied.argmin()), occupied.shape[1])
            if occupied[y, x]:
                pending.extend(group)
                continue
            reserved[y:y+h, x:x+w] = True
            integral = None
            placements.append((index, group, low, high, np.array([x, y])))
    return placements
