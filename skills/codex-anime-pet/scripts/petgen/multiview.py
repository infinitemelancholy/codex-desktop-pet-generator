"""Bind explicit imported views to a closed silhouette candidate and fixed atlas."""
import json

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .project import sha256
from .surfaces import _front_area_unoccluded, _frontmost_triangle_depth, _owned_chart_footprints, build_visual_hull
from .windows_paths import native, read_text, resolve


def _visible_source_samples(projected_triangles, image, points, labels, owners, *, opaque_only=False):
    shape = points.shape[:-1]
    xy = points[..., :2].reshape(-1, 2)
    pixel = np.floor(xy + .5).astype(np.intp)
    height, width = image.shape[:2]
    inside = ((pixel[:, 0] >= 0) & (pixel[:, 0] < width)
              & (pixel[:, 1] >= 0) & (pixel[:, 1] < height))
    rgba = np.zeros((len(pixel), 4), np.uint8)
    rgba[inside] = image[pixel[inside, 1], pixel[inside, 0]]
    expected = np.broadcast_to(owners[:, None], shape).ravel()
    owned = expected > 0
    if owned.any():
        owned_xy = xy[owned]
        lower = np.floor(owned_xy).astype(np.intp)
        fraction = owned_xy - lower
        taps = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        uv = lower[:, None, :] + taps
        x, y = uv.transpose(2, 0, 1)
        within = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y = x.clip(0, width - 1), y.clip(0, height - 1)
        colors = image[y, x]
        compatible = within & (labels[y, x] == expected[owned, None])
        weights = np.prod(np.where(taps, fraction[:, None, :], 1 - fraction[:, None, :]), axis=2)
        alpha = weights * colors[..., 3] * compatible
        coverage = alpha.sum(axis=1)
        if opaque_only:
            opaque = ((weights == 0) | (compatible & (colors[..., 3] == 255))).all(axis=1)
            coverage[~opaque] = 0
        rgb = np.zeros((len(owned_xy), 3), dtype=float)
        np.divide((colors[..., :3] * alpha[..., None]).sum(axis=1), coverage[:, None],
                  out=rgb, where=coverage[:, None] > 0)
        rgba[owned] = np.rint(np.column_stack((rgb, coverage))).astype(np.uint8)
    candidates = np.flatnonzero(rgba[:, 3] > 0)
    depth = _frontmost_triangle_depth(projected_triangles, xy[candidates])
    visible = np.zeros(len(pixel), bool)
    visible[candidates] = (np.isfinite(depth)
                           & (points[..., 2].ravel()[candidates] >= depth - 1e-6))
    return rgba.reshape((*shape, 4)), visible.reshape(shape)


def _sample_extra_chart_texels(hull, views, corners, faces, points):
    """Find opaque, same-part first hits for unresolved texels of existing charts."""
    labels = hull['face_owners'][faces]
    colors = np.zeros((len(points), 3), dtype=np.uint8)
    sources = np.full(len(points), -1, dtype=np.intp)
    best_facing = np.zeros(len(points))
    for index, view in enumerate(views):
        camera = view['camera']
        basis = np.asarray([camera['right'], camera['down'], camera['toward']])
        facing = hull['face_normals'][faces] @ basis[2]
        candidates = np.flatnonzero(facing > best_facing + 1e-6)
        if not len(candidates):
            continue
        center = camera['center']
        scale, principal = camera['pixelsPerUnit'], camera['principalPoint']
        projected = (corners - center) @ basis.T
        projected[..., :2] = projected[..., :2] * scale + principal
        queries = (points[candidates] - center) @ basis.T
        queries[:, :2] = queries[:, :2] * scale + principal
        rgba, visible = _visible_source_samples(
            projected, view['rgba'], queries[:, None], view['owner_mask'],
            labels[candidates], opaque_only=True)
        known = visible[:, 0] & (rgba[:, 0, 3] == 255)
        selected = candidates[known]
        sources[selected] = index
        colors[selected] = rgba[known, 0, :3]
        best_facing[selected] = facing[selected]
    return colors, sources


def _bake_partial_charts(hull, views, atlas, uv, extension_distance, *, material_views=()):
    evidence = np.zeros_like(atlas)
    evidence[..., 3] = 255
    evidence[..., 1] = np.where(atlas[..., 3] > 0, 255, 0)
    evidence[0, -1, :3] = 0
    """Sample visible source paint on the exposed parts of otherwise unknown faces."""
    missing = np.flatnonzero(~hull['known_faces'])
    recovered = np.zeros(len(hull['triangles']), bool)
    if not missing.size:
        return atlas, uv, recovered, {}, 0, evidence

    corners = hull['positions'][hull['triangles']]
    normals = hull['face_normals'][missing]
    owners = hull['face_owners'][missing]
    probes = np.array([[.9, .05, .05], [.05, .9, .05], [.05, .05, .9],
                       [.45, .45, .1], [.45, .1, .45], [.1, .45, .45]])
    support = np.zeros(len(missing), bool)
    projected_views = []
    for view in views:
        camera = view['camera']
        basis = np.asarray([camera['right'], camera['down'], camera['toward']])
        facing = normals @ basis[2]
        face_ids = np.flatnonzero(facing > 1e-6)
        projected = (corners - camera['center']) @ basis.T
        projected[..., :2] = projected[..., :2] * camera['pixelsPerUnit'] + camera['principalPoint']
        image = view['rgba']
        labels = view['owner_mask']
        _, visible = _visible_source_samples(projected, image, probes @ projected[missing[face_ids]],
                                             labels, owners[face_ids])
        supported = face_ids[visible.any(axis=1)]
        support[supported] = True
        projected_views.append((image, labels, projected, facing, supported))
    candidates = np.flatnonzero(support)
    if not candidates.size:
        return atlas, uv, recovered, {}, 0, evidence

    # Store a fixed triangular chart in each tile. The nearest texel on a
    # hypotenuse tie can be one step outside, so sample those texels on the edge.
    steps = 16
    tile_size = steps + 1
    x, y = np.meshgrid(np.arange(tile_size), np.arange(tile_size))
    reachable = (x + y <= steps + 1).ravel()
    sample_x, sample_y = x.ravel()[reachable], y.ravel()[reachable]
    u, v = sample_x / steps, sample_y / steps
    outside = np.maximum(0., (u + v - 1) * .5)
    u, v = u - outside, v - outside
    grid = np.column_stack((1 - u - v, u, v))
    tiles = np.empty((len(candidates), len(grid), 4), np.uint8)
    tiles[:] = [255, 0, 255, 255]
    best_facing = np.zeros(tiles.shape[:2])
    best_alpha = np.zeros(tiles.shape[:2], dtype=np.uint8)
    source_indices = np.full(tiles.shape[:2], -1, np.intp)
    for index, (image, labels, projected, facing, supported) in enumerate(projected_views):
        rows = np.searchsorted(candidates, supported)
        for start in range(0, len(rows), 256):
            batch = slice(start, start + 256)
            selected = rows[batch]
            face_ids = supported[batch]
            points = grid @ projected[missing[face_ids]]
            rgba, visible = _visible_source_samples(projected, image, points, labels, owners[face_ids])
            alpha = rgba[..., 3]
            better_facing = facing[face_ids, None] > best_facing[selected]
            known_owner = owners[face_ids, None] > 0
            wins = visible & np.where(known_owner, (alpha > best_alpha[selected])
                                      | ((alpha == best_alpha[selected]) & better_facing), better_facing)
            tile_ids, sample_ids = np.nonzero(wins)
            destinations = (selected[tile_ids], sample_ids)
            tiles[destinations] = rgba[wins]
            best_facing[destinations] = facing[face_ids[tile_ids]]
            best_alpha[destinations] = alpha[wins]
            source_indices[destinations] = index

    useful = (source_indices >= 0).any(axis=1)
    faces = missing[candidates[useful]]
    recovered[faces] = True
    tile_count = len(faces)
    if not tile_count:
        return atlas, uv, recovered, {}, 0, evidence
    height, width = atlas.shape[:2]
    packed_width = max(width, tile_size)
    tiles_per_row = packed_width // tile_size
    rows = (tile_count + tiles_per_row - 1) // tiles_per_row
    packed_size = np.array([packed_width, height + rows * tile_size])
    packed = np.zeros((packed_size[1], packed_size[0], 4), np.uint8)
    packed[:height, :width] = atlas
    packed_evidence = np.zeros_like(packed)
    packed_evidence[..., 3] = 255
    packed_evidence[:height, :width] = evidence
    uv *= np.array([width, height]) / packed_size
    corners_uv = np.array([[0, 0], [steps, 0], [0, steps]])
    extended_texels = 0
    for index, (face, samples, origins) in enumerate(zip(faces, tiles[useful], source_indices[useful])):
        left = index % tiles_per_row * tile_size
        top = height + index // tiles_per_row * tile_size
        tile = packed[top:top+tile_size, left:left+tile_size]
        tile[:] = [255, 0, 255, 255]
        labeled = packed_evidence[top:top+tile_size, left:left+tile_size]
        labeled[..., 0] = 255
        confirmed = origins >= 0
        labeled[sample_y[confirmed], sample_x[confirmed], :2] = [0, 255]
        tile[sample_y, sample_x] = samples
        if extension_distance and (origins < 0).any():
            visible = np.flatnonzero(origins >= 0)
            unseen = np.flatnonzero(origins < 0)
            points = grid @ corners[face]
            distance, nearest = cKDTree(points[visible]).query(points[unseen])
            near = distance <= extension_distance
            targets = unseen[near]
            tile[sample_y[targets], sample_x[targets]] = samples[visible[nearest[near]]]
            labeled[sample_y[targets], sample_x[targets], :2] = 0
            extended_texels += len(targets)
        uv[face] = (np.array([left + .5, top + .5]) + corners_uv) / packed_size
    counts = np.bincount(source_indices[source_indices >= 0], minlength=len(views))
    attributed = {view['sourceId']: int(count) for view, count in zip(views, counts) if count}
    if material_views:
        # Existing chart footprints and alpha stay fixed. Only unresolved
        # opaque texels in positive-owner charts are eligible for extra paint.
        index = np.arange(tile_count, dtype=np.intp)
        x = (index % tiles_per_row * tile_size)[:, None] + sample_x
        y = (height + index // tiles_per_row * tile_size)[:, None] + sample_y
        rows, texels = np.nonzero((packed_evidence[y, x, 0] != 0)
                                  & (hull['face_owners'][faces, None] > 0))
        pending = faces[rows]
        points = np.einsum('vi,vij->vj', grid[texels], corners[pending])
        colors, sources = _sample_extra_chart_texels(hull, material_views, corners, pending, points)
        found = sources >= 0
        ty, tx = y[rows[found], texels[found]], x[rows[found], texels[found]]
        packed[ty, tx, :3] = colors[found]
        packed_evidence[ty, tx, :2] = [0, 255]
        counts = np.bincount(sources[found], minlength=len(material_views))
        attributed.update({view['sourceId']: int(count)
                           for view, count in zip(material_views, counts, strict=True) if count})
    return packed, uv, recovered, attributed, extended_texels, packed_evidence


def _extend_neighbor_charts(hull, uv, partial, limit):
    """Continue observed edge colors over adjoining unpainted faces, in world units."""
    triangles = hull['triangles']
    known = hull['known_faces']
    extended = np.zeros(len(triangles), bool)
    if not known.any() or (known | partial).all():
        return extended
    corners = hull['positions'][triangles]
    centers = corners.mean(axis=1)
    edges = np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    shared = np.all(edges[order[1:]] == edges[order[:-1]], axis=1)
    left, right = order[:-1][shared] // 3, order[1:][shared] // 3
    owners = hull['face_owners']
    lengths = np.linalg.norm(centers[left] - centers[right], axis=1)
    remaining = ~known & ~partial
    if np.any(remaining & (owners == 0)):
        # Continue the legacy nearby material on unresolved geometry. The
        # inferred texture adds no positive semantic ownership.
        graph = csr_matrix((lengths, (left, right)), shape=(len(triangles), len(triangles)))
        distances, _, sources = dijkstra(graph, directed=False, indices=np.flatnonzero(known),
                                         min_only=True, return_predecessors=True, limit=limit)
        extended = remaining & (owners == 0) & np.isfinite(distances)
    else:
        sources = np.full(len(triangles), -1, dtype=np.intp)
    if np.any(remaining & (owners > 0)) and np.any(known & (owners > 0)):
        same_owner = (owners[left] > 0) & (owners[left] == owners[right])
        graph = csr_matrix((lengths[same_owner], (left[same_owner], right[same_owner])),
                           shape=(len(triangles), len(triangles)))
        distances, _, matching_sources = dijkstra(graph, directed=False, indices=np.flatnonzero(known & (owners > 0)),
                                                  min_only=True, return_predecessors=True, limit=limit)
        matched = remaining & (owners > 0) & np.isfinite(distances)
        sources[matched] = matching_sources[matched]
        extended |= matched
    donors = sources[extended]
    # Sample the closest point on the donor's perimeter. The inferred UV
    # stays inside that observed triangle, including on its shared edge.
    start = corners[donors]
    edges = np.roll(start, -1, axis=1) - start
    offsets = corners[extended, :, None] - start[:, None, :]
    lengths_sq = np.einsum('fei,fei->fe', edges, edges)
    t = np.clip(np.einsum('fvei,fei->fve', offsets, edges) / lengths_sq[:, None, :], 0, 1)
    delta = offsets - t[..., None] * edges[:, None, :]
    edge = np.einsum('fvei,fvei->fve', delta, delta).argmin(axis=2)
    fraction = np.take_along_axis(t, edge[..., None], axis=2)
    uv[extended] = (1 - fraction) * uv[donors[:, None], edge] + fraction * uv[donors[:, None], (edge + 1) % 3]
    return extended


def _front_chart_visibility(triangles, face_ids):
    """Test fractional witnesses and every canonical pixel-center ray inside each face."""
    probes = np.array([[1/3, 1/3, 1/3], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8],
                       [.49, .49, .02], [.49, .02, .49], [.02, .49, .49]])
    samples, owners = [], []
    for local, face_id in enumerate(face_ids):
        triangle = triangles[face_id]
        p, q, r = triangle
        lo = np.ceil(triangle[:, :2].min(axis=0)).astype(int)
        hi = np.floor(triangle[:, :2].max(axis=0)).astype(int)
        x, y = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1))
        offsets = np.column_stack((x.ravel(), y.ravel())) - p[:2]
        # Positive front normals already exclude projection-degenerate faces.
        sides = np.column_stack((q[:2]-p[:2], r[:2]-p[:2]))
        weights = np.linalg.solve(sides, offsets.T).T
        inside = (weights > 1e-9).all(axis=1) & (weights.sum(axis=1) < 1-1e-9)
        points = np.vstack((probes @ triangle, p + weights[inside] @ (triangle[1:] - p)))
        samples.append(points)
        owners.append(np.full(len(points), local, dtype=np.intp))
    points = np.concatenate(samples)
    depth = _frontmost_triangle_depth(triangles, points[:, :2])
    visible = np.ones(len(face_ids), dtype=bool)
    visible[np.concatenate(owners)[points[:, 2] < depth - 1e-6]] = False
    return visible


def _prefer_opaque_front_charts(hull, views, front_index):
    """Replace edge-leaking directional charts only with a fully supported source front."""
    if len(views) < 2:
        return 0
    source = hull['face_source_index']
    pixels = hull['source_uv']
    face_owners = hull['face_owners']
    edge_leaks = np.zeros(len(source), dtype=bool)
    for index, view in enumerate(views):
        if index == front_index:
            continue
        alpha = view['rgba'][..., 3]
        height, width = alpha.shape
        ids = np.flatnonzero((source == index) & (face_owners > 0))
        footprint = pixels[ids]
        lower = np.floor(footprint.min(axis=1))
        upper = np.ceil(footprint.max(axis=1))
        ids = ids[((lower >= 0) & (upper < [width, height])).all(axis=1)]
        footprint = pixels[ids]
        # A low-alpha path to the image border distinguishes silhouette leakage
        # from enclosed transparency in details such as lace or shoe straps.
        enclosed_or_visible = binary_fill_holes(alpha > 20)
        weak = ~_owned_chart_footprints(footprint, enclosed_or_visible)
        mixed = ~_owned_chart_footprints(footprint[weak], alpha < 128)
        edge_leaks[ids[weak][mixed]] = True
    candidates = edge_leaks & (hull['face_normals'][:, 2] > 1e-6)
    faces, uv = _visible_opaque_front_charts(hull, views[front_index], candidates, 245)
    source[faces] = front_index
    pixels[faces] = uv
    return len(faces)


def _canonical_elevation_charts(hull, views, front_index):
    """Retain original paint on frontal faces a tilted front view also sees."""
    oblique_front = np.array([
        view['camera']['toward'][2] >= .5 and abs(view['camera']['toward'][1]) > .1
        for view in views
    ])
    oblique_front[front_index] = False
    if not oblique_front.any():
        return np.empty(0, dtype=np.intp), np.empty((0, 3, 2)), np.empty(0)
    donors = hull['face_source_index']
    pitched = (donors >= 0) & oblique_front[donors]
    # At grazing incidences the canonical crop can collapse a side strip.
    frontal = hull['face_normals'][:, 2] >= .5
    candidates = pitched & frontal & (hull['face_owners'] > 0)
    for index in np.flatnonzero(oblique_front):
        faces = np.flatnonzero(candidates & (donors == index))
        opaque = views[index]['rgba'][..., 3] == 255
        charts = hull['source_uv'][faces]
        height, width = opaque.shape
        inside = ((np.floor(charts.min(axis=1)) >= 0)
                  & (np.ceil(charts.max(axis=1)) < [width, height])).all(axis=1)
        candidates[faces[~inside]] = False
        inside_faces = faces[inside]
        source_owners = views[index]['owner_mask']
        candidates[inside_faces] = False
        for owner in np.unique(hull['face_owners'][inside_faces]):
            matched = hull['face_owners'][inside_faces] == owner
            candidates[inside_faces[matched]] = _owned_chart_footprints(charts[inside][matched],
                                                                        opaque & (source_owners == owner))
    faces, pixels = _visible_opaque_front_charts(hull, views[front_index], candidates, 255,
                                                continuous_visibility=True)
    # Keep the original donor at its calibrated view. Nearby pitched sources
    # permit a smaller canonical transition cone than the generic 20 degrees.
    forward = np.asarray([view['camera']['toward'][2] for view in views])
    cutoff = np.maximum(np.cos(np.deg2rad(20)), forward[donors[faces]])
    return faces, pixels, cutoff


def _visible_opaque_front_charts(hull, front, candidates, min_alpha, *, continuous_visibility=False):
    face_owners = hull['face_owners']
    camera = front['camera']
    corners = hull['positions'][hull['triangles']]
    projected = corners - camera['center']
    projected[..., :2] = projected[..., :2] * camera['pixelsPerUnit'] + camera['principalPoint']
    candidates = np.flatnonzero(candidates)
    height, width = front['owner_mask'].shape
    lower = np.floor(projected[candidates, :, :2].min(axis=1))
    upper = np.ceil(projected[candidates, :, :2].max(axis=1))
    candidates = candidates[((lower >= 0) & (upper < [width, height])).all(axis=1)]
    eligible = np.zeros(len(candidates), dtype=bool)
    opaque = front['rgba'][..., 3] >= min_alpha
    for owner in np.unique(face_owners[candidates]):
        selected = face_owners[candidates] == owner
        valid = opaque & (front['owner_mask'] == owner)
        eligible[selected] = _owned_chart_footprints(projected[candidates[selected], :, :2], valid)
    candidates = candidates[eligible]
    if len(candidates):
        candidates = candidates[_front_chart_visibility(projected, candidates)]
    if len(candidates) and continuous_visibility:
        candidates = candidates[_front_area_unoccluded(projected, candidates)]
    return candidates, projected[candidates, :, :2]


def build_registered_views(root, project, specification, front_source, *, binding_joints=None):
    """Return front-pixel binding geometry and an unscaled source atlas.

    Cameras remain declared estimates. A watertight silhouette intersection
    cannot certify anatomy, hidden concavities, or a shared rest pose.
    """
    specification = resolve(specification, strict=True)
    document = json.loads(read_text(specification))
    extension = document.get('chartExtensionDistance', 0)
    if type(extension) not in (float, int) or not np.isfinite(extension) or extension < 0:
        raise ValueError('chartExtensionDistance must be a nonnegative finite distance in reconstruction units')
    records = {item['id']: item for item in project['references']}
    views = []
    provenance = []
    base_count = len(document['views'])
    for item in [*document['views'], *document.get('materialViews', [])]:
        source = records[item['referenceId']]
        if source.get('role') == 'underlayer' and front_source.get('role') != 'underlayer':
            raise ValueError('An underlayer cannot supply a complete character view')
        if (source['characterId'] != front_source['characterId']
                or source['outfitId'] != front_source['outfitId']
                or source.get('review') == 'failed' or not source.get('mayBeReference', True)):
            raise ValueError('All views must be eligible sources of the same character and outfit')
        source_path = specification.parent / item['sourcePath'] if item.get('sourcePath') else root / source['path']
        if sha256(source_path) != source['sha256']:
            raise ValueError('Frozen view source differs from its imported identity')
        with Image.open(native(source_path)) as source_image:
            image = np.asarray(source_image.convert('RGBA'))
        owner_path = resolve(specification.parent / item['ownersPath'], strict=True)
        if sha256(owner_path) != item['ownersSha256']:
            raise ValueError('Declared view segmentation changed')
        owners = np.load(native(owner_path), allow_pickle=False)
        remap = item.get('ownersRemap', {})
        if remap:
            original_owners = owners.copy()
            for before, after in remap.items():
                owners[original_owners == int(before)] = int(after)
        views.append(dict(view=item['view'], sourceId=source['id'], rgba=image,
                          owner_mask=owners, camera=item['camera']))
        provenance.append(dict(referenceId=source['id'], view=item['view'],
                               sourceSha256=source['sha256'], origin=source['origin'],
                               ownersSha256=item['ownersSha256'], camera=item['camera']))
        if 'silhouetteTolerancePath' in item:
            tolerance_path = resolve(specification.parent / item['silhouetteTolerancePath'], strict=True)
            if sha256(tolerance_path) != item.get('silhouetteToleranceSha256'):
                raise ValueError('Declared silhouette tolerance map changed')
            with Image.open(native(tolerance_path)) as tolerance:
                if tolerance.mode != 'L' or tolerance.size != (image.shape[1], image.shape[0]):
                    raise ValueError('Silhouette tolerance must be a matching 8-bit grayscale image')
                views[-1]['silhouette_tolerance'] = np.asarray(tolerance)
            provenance[-1]['silhouetteToleranceSha256'] = item['silhouetteToleranceSha256']
    material_views, views = views[base_count:], views[:base_count]
    base_hashes = {row['sourceSha256'] for row in provenance[:base_count]}
    if len({row['sourceSha256'] for row in provenance}) != len(base_hashes) + len(material_views):
        raise ValueError('Additional material views need distinct source images')
    for row in provenance[base_count:]:
        row['use'] = 'exterior-material'
    front_index = next(index for index, view in enumerate(views) if view['view'] == 'front')
    front = views[front_index]
    if front['sourceId'] != front_source['id']:
        raise ValueError('The declared front view must match the build identity source')
    camera = front['camera']
    if (not np.array_equal(camera['right'], [1, 0, 0])
            or not np.array_equal(camera['down'], [0, 1, 0])
            or not np.array_equal(camera['toward'], [0, 0, 1])):
        raise ValueError('Pixel-rig binding requires the canonical front camera basis')
    resolution = tuple(document.get('resolution', [80, 104, 72]))
    threshold = document.get('silhouetteAlphaThreshold', 0)
    hull = build_visual_hull(views, document['bounds'], resolution, silhouette_alpha_threshold=threshold)
    rebound = 0
    if binding_joints is not None:
        from .anchor_evidence import correct_registered_anchors
        rebound = correct_registered_anchors(hull, views, binding_joints)
    opaque_front_fallbacks = _prefer_opaque_front_charts(hull, views, front_index)
    angular_faces, angular_source_pixels, angular_cutoff = _canonical_elevation_charts(hull, views, front_index)
    from .view_registration import audit_view_registration
    registration = audit_view_registration(views, document['bounds'], resolution,
                                           silhouette_alpha_threshold=threshold)
    # Every source keeps its exact native RGBA samples; atlas packing changes
    # coordinates only. The final opaque texel displays unknown geometry.
    widths = [view['rgba'].shape[1] for view in views]
    atlas = np.zeros((max(view['rgba'].shape[0] for view in views), sum(widths)+1, 4), np.uint8)
    starts = np.cumsum([0, *widths[:-1]])
    for start, view in zip(starts, views):
        image = view['rgba']
        atlas[:image.shape[0], start:start+image.shape[1]] = image
    atlas[0, -1] = [255, 0, 255, 255]
    corners = hull['positions'][hull['triangles']]
    scale = float(camera['pixelsPerUnit'])
    positions = (corners - np.asarray(camera['center'])) * scale
    positions[:, :, :2] += camera['principalPoint']
    positions = positions.reshape(-1, 3)
    uv = np.broadcast_to([(atlas.shape[1]-.5)/atlas.shape[1], .5/atlas.shape[0]],
                          (len(hull['triangles']), 3, 2)).copy()
    for index, start in enumerate(starts):
        selected = hull['face_source_index'] == index
        uv[selected] = (hull['source_uv'][selected] + [start+.5, .5]) / [atlas.shape[1], atlas.shape[0]]
    atlas, uv, recovered, patch_samples, extended_texels, material_evidence = _bake_partial_charts(
        hull, views, atlas, uv, extension, material_views=material_views)
    extended = _extend_neighbor_charts(hull, uv, recovered, extension) if extension else np.zeros_like(recovered)
    exterior_counts = {}
    if material_views:
        from .exterior_material import bind_exterior_material
        atlas, material_evidence, uv, exterior_counts = bind_exterior_material(
            hull, recovered | extended, views, material_views, atlas, material_evidence, uv)
    back_fields, back_report = {}, []
    if 'backMaterials' in document:
        from .back_material import bind_back_materials, load_back_materials
        exterior_ids = {row['referenceId'] for row in provenance}
        materials = load_back_materials(root, records, document['backMaterials'], specification.parent,
                                        front_source, exterior_ids, front_view=front)
        atlas, uv, back_fields, back_report = bind_back_materials(hull, atlas, uv, materials)
    owners = hull['face_owners'].copy()
    confirmed = owners > 0
    direct = hull['known_faces']
    mesh = dict(positions=positions, triangles=np.arange(len(positions), dtype=np.int32).reshape(-1, 3),
                uv=uv.reshape(-1, 2), source_uv=positions[:, :2].copy(),
                vertex_owners=hull['face_corner_owners'].reshape(-1), face_owners=owners,
                known_faces=hull['known_faces'], semantic_known_faces=owners > 0,
                inferred_material_available=recovered | extended,
                face_source_index=hull['face_source_index'], texture=front['rgba'].copy(),
                material_atlas=atlas.copy(),
                material_evidence=material_evidence,
                binding_positions=(hull['positions']-np.asarray(camera['center']))*scale + [*camera['principalPoint'], 0.],
                binding_vertex_owners=hull['binding_vertex_owners'], binding_triangles=hull['triangles'],
                shared_grid_ids=hull['triangles'].reshape(-1), **back_fields)
    report = dict(geometryKind='inferred-orthographic-silhouette-hull',
                  frontSourceIndex=front_index, independentlyConfirmedBindingVertices=rebound,
                  camerasMeasured=False, sharedRestPoseEstablished=False,
                  views=provenance, registrationAudit=registration,
                  unknownMaterialFaces=int(np.count_nonzero(~hull['known_faces'])),
                  partialMaterialFaces=int(recovered.sum()), partialMaterialSourceTexels=patch_samples,
                  sourceOwnership=dict(
                      confirmedFaces=int(confirmed.sum()),
                      canonicalOriginalFaces=int(hull['canonical_material_faces'].sum()),
                      opaqueFrontFallbackFaces=opaque_front_fallbacks,
                      alternateDonorFaces=int((confirmed & direct
                                               & (hull['face_source_index'] != hull['original_face_source_index'])).sum()),
                      partialDonorFaces=int((confirmed & recovered).sum()),
                      extendedDonorFaces=int((confirmed & extended).sum()),
                      noMatchingDonorFaces=int((confirmed & ~direct & ~recovered & ~extended).sum())),
                  chartExtensionDistance=extension, extendedChartFaces=int(extended.sum()),
                  extendedPartialTexels=extended_texels,
                  originalHullVertices=len(hull['positions']), sourceSamplesRescaled=False,
                  physicalAnatomyRecovered=False, completeModelPassed=False)
    if len(angular_faces):
        alternate = np.full((len(hull['triangles']), 3, 3), -1, np.float32)
        alternate[angular_faces, :, :2] = ((angular_source_pixels + [starts[front_index] + .5, .5])
                                           / np.asarray(atlas.shape[1::-1]))
        alternate[angular_faces, :, 2] = angular_cutoff[:, None]
        mesh['canonical_elevation_chart'] = alternate.reshape(-1, 3)
        report['canonicalElevationFaces'] = int(len(angular_faces))
    if material_views:
        report['supplementalExteriorFaces'] = exterior_counts
    if back_report:
        report['backMaterials'] = back_report
    return mesh, atlas, report
