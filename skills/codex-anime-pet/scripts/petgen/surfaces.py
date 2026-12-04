"""Orthographic silhouette visual hull and visibility-owned source projection.

World units are caller supplied. A camera uses orthonormal right/down/toward
vectors, world center, pixelsPerUnit and principalPoint (pixel center coords).
Negative determinant requires explicit horizontalParity=-1; this declares a
mirrored projection rather than silently treating it as a camera rotation.
This recovers silhouette intersection, not concavities or unseen anatomy.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


def _frontmost_triangle_depth(triangles, queries):
    """Return the greatest camera-space Z at each fractional projected XY."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    valid = np.abs(determinant) >= 1e-12
    depth = np.full(len(queries), -np.inf)
    if not valid.any():
        return depth

    a, ab, ac, determinant = a[valid], ab[valid], ac[valid], determinant[valid]
    xy = triangles[valid, :, :2]
    low, high = xy.min(axis=1), xy.max(axis=1)
    half_extent = (high - low) * .5
    # Every projected triangle lies inside its box. Pad the box by the
    # barycentric edge tolerance, then query the largest padded half-extent.
    edge_tolerance = 1e-9
    padding = 4 * edge_tolerance * half_extent
    tree = cKDTree(low + half_extent)
    radius = np.nextafter((half_extent + padding).max(), np.inf)
    low, high = low - padding, high + padding
    for start in range(0, len(queries), 1024):
        batch = queries[start:start+1024]
        candidates = tree.query_ball_point(batch, radius, p=np.inf, return_sorted=False)
        query_ids = np.repeat(np.arange(len(batch)), [len(row) for row in candidates])
        face_ids = np.asarray([face for row in candidates for face in row], dtype=np.intp)
        points = batch[query_ids]
        in_box = ((points >= low[face_ids]) & (points <= high[face_ids])).all(axis=1)
        query_ids, face_ids = query_ids[in_box], face_ids[in_box]
        offset = batch[query_ids] - a[face_ids, :2]
        edge_b, edge_c = ab[face_ids], ac[face_ids]
        denom = determinant[face_ids]
        wb = (offset[:, 0] * edge_c[:, 1] - offset[:, 1] * edge_c[:, 0]) / denom
        wc = (edge_b[:, 0] * offset[:, 1] - edge_b[:, 1] * offset[:, 0]) / denom
        hit = (wb >= -edge_tolerance) & (wc >= -edge_tolerance) & (wb + wc <= 1 + edge_tolerance)
        z = a[face_ids, 2] + wb * edge_b[:, 2] + wc * edge_c[:, 2]
        np.maximum.at(depth[start:start+len(batch)], query_ids[hit], z[hit])
    return depth



def _owned_chart_footprints(triangles, valid):
    """Check every source texel with a nonzero bilinear contribution."""
    low = np.floor(triangles.min(axis=1)).astype(int)
    high = np.ceil(triangles.max(axis=1)).astype(int) + 1
    x0, y0 = low.T
    x1, y1 = high.T
    integral = np.pad(valid.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32), ((1, 0), (1, 0)))
    matched = integral[y1, x1] - integral[y1, x0] - integral[y0, x1] + integral[y0, x0]
    accepted = matched == (x1 - x0) * (y1 - y0)
    unresolved = np.flatnonzero(~accepted)
    for start in range(0, len(unresolved), 4096):
        faces = unresolved[start:start + 4096]
        size = high[faces] - low[faces]
        count = size.prod(axis=1)
        ids = np.repeat(np.arange(len(faces)), count)
        local = np.arange(len(ids)) - np.repeat(np.cumsum(count) - count, count)
        pixels = low[faces[ids]] + np.column_stack((local % size[ids, 0], local // size[ids, 0]))
        outside = ~valid[pixels[:, 1], pixels[:, 0]]
        ids, pixels = ids[outside], pixels[outside]
        # Rectangle bounds already test the x/y separating axes. Test the
        # three remaining axes perpendicular to the triangle edges.
        points = triangles[faces]
        edges = np.roll(points, -1, axis=1) - points
        axes = np.stack((-edges[:, :, 1], edges[:, :, 0]), axis=2)
        spans = np.einsum('fvi,fai->fav', points, axes)
        center = np.einsum('ni,nai->na', pixels, axes[ids])
        radius = np.abs(axes[ids]).sum(axis=2)
        overlap = ((center + radius > spans[ids].min(axis=2) + 1e-10)
                   & (center - radius < spans[ids].max(axis=2) - 1e-10)).all(axis=1)
        accepted[faces] = True
        accepted[faces[ids[overlap]]] = False
    return accepted


def _unambiguous_vertex_owners(count, triangles, corner_owners):
    """Keep conflicts unassigned at shared geometry vertices."""
    pairs = np.column_stack((triangles.ravel(), corner_owners.ravel()))
    pairs = np.unique(pairs[pairs[:, 1] > 0], axis=0)
    ids, first, counts = np.unique(pairs[:, 0], return_index=True, return_counts=True)
    owners = np.zeros(count, np.int32)
    conflicts = np.zeros(count, bool)
    agrees = counts == 1
    owners[ids[agrees]] = pairs[first[agrees], 1]
    conflicts[ids[~agrees]] = True
    return owners, conflicts

def _screen_cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _front_area_unoccluded(projected, face_ids):
    # On an orthographic triangle depth is affine. The maximum depth difference
    # over an intersection occurs at a contained vertex or an edge intersection.
    xy = projected[..., :2]
    edges = np.roll(xy, -1, axis=1) - xy
    normals = np.cross(projected[:, 1] - projected[:, 0], projected[:, 2] - projected[:, 0])
    valid = np.flatnonzero(np.abs(normals[:, 2]) >= 1e-12)
    slopes = normals[valid, :2] / normals[valid, 2:3]
    intercept = projected[valid, 0, 2] + np.einsum('fi,fi->f', xy[valid, 0], slopes)
    low, high = xy.min(axis=1), xy.max(axis=1)
    centers = (low + high) * .5
    radii = (high - low).max(axis=1) * .5
    near = cKDTree(centers[valid])
    max_radius = radii[valid].max()
    frontmost = np.ones(len(face_ids), dtype=bool)
    for start in range(0, len(face_ids), 512):
        faces = face_ids[start:start+512]
        rows = near.query_ball_point(centers[faces], radii[faces] + max_radius, p=np.inf,
                                    return_sorted=False)
        left = np.repeat(np.arange(len(faces)), [len(row) for row in rows])
        right = np.asarray([candidate for row in rows for candidate in row], dtype=np.intp)
        a, b = faces[left], valid[right]
        overlap = (a != b) & (high[a] > low[b]).all(axis=1) & (high[b] > low[a]).all(axis=1)
        overlap &= projected[b, :, 2].max(axis=1) > projected[a, :, 2].min(axis=1) + 1e-6
        left, right, a, b = left[overlap], right[overlap], a[overlap], b[overlap]

        pa, pb = xy[a], xy[b]
        ea, eb = edges[a], edges[b]
        dela = pa[:, :, None, :] - pb[:, None, :, :]
        ab_inside = (_screen_cross(eb[:, None, :, :], dela) * np.sign(normals[b, 2])[:, None, None] >= -1e-9).all(axis=2)
        ba_inside = (_screen_cross(ea[:, :, None, :], -dela) * np.sign(normals[a, 2])[:, None, None] >= -1e-9).all(axis=1)
        denom = _screen_cross(ea[:, :, None, :], eb[:, None, :, :])
        nonparallel = np.abs(denom) > 1e-12
        theta = -_screen_cross(dela, eb[:, None, :, :]) / np.where(nonparallel, denom, 1)
        phi = -_screen_cross(dela, ea[:, :, None, :]) / np.where(nonparallel, denom, 1)
        intersections = pa[:, :, None, :] + theta[..., None] * ea[:, :, None, :]
        internal = nonparallel & (theta >= -1e-9) & (theta <= 1 + 1e-9) & (phi >= -1e-9) & (phi <= 1 + 1e-9)
        points = np.concatenate((pa, pb, intersections.reshape(-1, 9, 2)), axis=1)
        included = np.concatenate((ab_inside, ba_inside, internal.reshape(-1, 9)), axis=1)
        ai = np.searchsorted(valid, a)
        depth = ((intercept[right] - intercept[ai])[:, None]
                 - np.einsum('fpi,fi->fp', points, slopes[right] - slopes[ai]))
        frontmost[start + left[(included & (depth > 1e-6)).any(axis=1)]] = False
    return frontmost


def registered_camera_view(view):
    image = np.asarray(view['rgba'])
    owner = np.asarray(view['owner_mask'])
    if (image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8
            or owner.shape != image.shape[:2] or not np.issubdtype(owner.dtype, np.integer)
            or np.any(owner < 0)):
        raise ValueError('RGBA uint8 and matching nonnegative integer masks required')
    camera = view['camera']
    basis = np.asarray([camera['right'], camera['down'], camera['toward']], dtype=float)
    center = np.asarray(camera['center'], dtype=float)
    principal = np.asarray(camera['principalPoint'], dtype=float)
    scale = float(camera['pixelsPerUnit'])
    parity = camera.get('horizontalParity', 1)
    if (basis.shape != (3, 3) or not np.isfinite(basis).all()
            or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-7)
            or center.shape != (3,) or not np.isfinite(center).all()
            or principal.shape != (2,) or not np.isfinite(principal).all()
            or not np.isfinite(scale) or scale <= 0
            or parity not in (-1, 1) or not np.isclose(np.linalg.det(basis), parity)):
        raise ValueError('Explicit orthonormal orthographic camera required')
    tolerance = view.get('silhouette_tolerance')
    if tolerance is not None and (tolerance.shape != image.shape[:2] or tolerance.dtype != np.uint8):
        raise ValueError('Silhouette tolerance requires one uint8 pixel distance per source pixel')
    return dict(image=image, owner=owner, basis=basis, tolerance=tolerance,
                center=center, principal=principal, scale=scale, parity=parity)


def build_visual_hull(views, bounds, resolution=(48, 64, 48), *, silhouette_alpha_threshold=0):
    """Return numeric mesh arrays compatible with mesh.fingerprint/save formats.

    views: [{sourceId, rgba:uint8 HxWx4, owner_mask:int HxW,
             camera:{right,down,toward,center,pixelsPerUnit,principalPoint}}].
    At least three named front/side/back views are required (view field).
    face_uv/source_uv are per-corner F x 3 x 2 because charts can differ at a
    shared geometric vertex. Unknown material faces use source index -1.
    Unlabeled source pixels may paint an unresolved face. A positive semantic owner
    requires a chart with the same owner and nontransparent source support.
    Textures are texture_0, texture_1, ...; face_rgba is exact nearest source
    samples, with no resampling blend. Generated/observed provenance remains
    in the source registry, addressed here by source_ids.
    """
    if not isinstance(silhouette_alpha_threshold, int) or not 0 <= silhouette_alpha_threshold < 255:
        raise ValueError('Explicit silhouette alpha threshold must be an integer in 0..254')
    bounds = np.asarray(bounds, dtype=float)
    size = np.asarray(resolution)
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0]) or size.shape != (3,)
            or not np.issubdtype(size.dtype, np.integer) or np.any(size < 4)):
        raise ValueError('Increasing finite 2x3 bounds and three integer resolutions >=4 required')
    if not {'front', 'side', 'back'}.issubset({view['view'] for view in views}):
        raise ValueError('Registered front, side and back views required')
    front_index = next(index for index, view in enumerate(views) if view['view'] == 'front')
    registered, source_ids = [], set()
    for view in views:
        if view['sourceId'] in source_ids:
            raise ValueError('Unique registered view source IDs required')
        source_ids.add(view['sourceId'])
        registered.append(registered_camera_view(view))
    spacing = (bounds[1]-bounds[0])/(size-1)
    axes = [np.linspace(bounds[0, i], bounds[1, i], size[i]) for i in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    signed_field = np.full(len(points), np.inf, dtype=np.float32)
    for view in registered:
        camera_points = (points-view['center']) @ view['basis'].T
        xy = camera_points[:, :2]*view['scale']+view['principal']
        support = view['image'][:, :, 3] > silhouette_alpha_threshold
        signed_pixels = distance_transform_edt(support)-distance_transform_edt(~support)
        if view['tolerance'] is not None:
            signed_pixels += view['tolerance']
        distance = map_coordinates(signed_pixels, [xy[:, 1], xy[:, 0]], order=1,
                                   mode='constant', cval=-float(max(support.shape)), prefilter=False)/view['scale']
        np.minimum(signed_field, distance, out=signed_field)
    occupied = signed_field > 0
    if not occupied.any():
        raise ValueError('Silhouettes have no common occupied volume')
    volume = occupied.reshape(tuple(size))
    # A hull touching bounds is a cropped object, not an accepted closure.
    if any(np.take(volume, index, axis=axis).any() for axis in range(3) for index in (0, -1)):
        raise ValueError('Hull touches bounds; enlarge bounds to retain silhouette closure')
    # Extract the continuous silhouette field instead of interpolating a binary
    # voxel staircase; source color/alpha samples remain untouched below.
    vertices, triangles, _, _ = marching_cubes(
        signed_field.reshape(tuple(size)), 0., spacing=spacing, allow_degenerate=False)
    vertices += bounds[0]
    triangles = triangles.astype(np.int32)
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    if np.einsum('ij,ij->i', a, np.cross(b, c)).sum() < 0:
        triangles = triangles[:, [0, 2, 1]]
    corners = vertices[triangles]
    normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    count = len(triangles)
    source_index = np.full(count, -1, np.int32)
    owners = np.zeros(count, np.int32)
    corner_owners = np.zeros((count, 3), np.int32)
    uv = np.full((count, 3, 2), np.nan)
    normalized_uv = np.full((count, 3, 2), np.nan)
    rgba = np.zeros((count, 3, 4), np.uint8)
    best_facing = np.full(count, -np.inf)
    best_coverage = np.full(count, -1, np.int8)
    semantic_facing = np.full(count, -np.inf)
    semantic_corners = np.zeros_like(corner_owners)
    front_evidence = np.zeros(count, bool)
    evidence = []
    for index, view in enumerate(registered):
        basis, scale = view['basis'], view['scale']
        height, width = view['owner'].shape
        projected = (corners - view['center']) @ basis.T
        pixel_uv = projected[:, :, :2] * scale + view['principal']
        xy = np.floor(pixel_uv + .5).astype(int)
        inside = ((xy[:, :, 0] >= 0) & (xy[:, :, 0] < width)
                  & (xy[:, :, 1] >= 0) & (xy[:, :, 1] < height)).all(axis=1)
        facing = normals @ basis[2]
        candidates = np.flatnonzero(inside & (facing > 1e-6))
        pixels = xy[candidates]
        sampled = view['image'][pixels[:, :, 1], pixels[:, :, 0]]
        supported = (sampled[:, :, 3] > 0).all(axis=1)
        candidates = candidates[supported]
        # Every triangle can occlude, including ones without paint or labels.
        camera_triangles = np.concatenate((pixel_uv, projected[:, :, 2:]), axis=2)
        centroids = camera_triangles[candidates].mean(axis=1)
        depth = _frontmost_triangle_depth(camera_triangles, centroids[:, :2])
        visible = np.isfinite(depth) & (centroids[:, 2] >= depth - 1e-6)
        candidate_ids = candidates[visible]
        centroids = centroids[visible]
        # Insets keep depth and semantic witnesses off shared triangle edges.
        insets = .7 * camera_triangles[candidate_ids] + .3 * centroids[:, None, :]
        depth = _frontmost_triangle_depth(camera_triangles, insets[:, :, :2].reshape(-1, 2)).reshape(-1, 3)
        visible = np.isfinite(depth) & (insets[:, :, 2] >= depth - 1e-6)
        coverage = visible.sum(axis=1)
        witness_uv = np.concatenate((centroids[:, None, :2], insets[:, :, :2]), axis=1)
        witnesses = np.floor(witness_uv + .5).astype(int)
        labels = view['owner'][witnesses[:, :, 1], witnesses[:, :, 0]]
        covered = view['image'][witnesses[:, :, 1], witnesses[:, :, 0], 3] > 0
        positive = (labels[:, 0] > 0) & (labels == labels[:, :1]).all(axis=1) & covered.all(axis=1) & (coverage == 3)
        # The registered front is the character's canonical source. Its
        # positive evidence wins only on the surfaces it actually sees.
        front = index == front_index
        semantic_wins = positive & (front | (~front_evidence[candidate_ids]
                                              & (facing[candidate_ids] > semantic_facing[candidate_ids])))
        selected = candidate_ids[semantic_wins]
        owners[selected] = labels[semantic_wins, 0]
        semantic_facing[selected] = facing[selected]
        semantic_pixels = xy[selected]
        semantic_corners[selected] = view['owner'][semantic_pixels[:, :, 1], semantic_pixels[:, :, 0]]
        front_evidence[selected] = front
        evidence.append((candidate_ids, coverage, facing[candidate_ids], pixel_uv[candidate_ids],
                         np.where(positive, labels[:, 0], 0),
                         np.where(covered[:, 0] & (coverage == 3), labels[:, 0], 0)))
        # Keep the previous material ranking as the explicit fallback for a
        # surface that has no confirmed positive semantic owner.
        wins = ((coverage > best_coverage[candidate_ids])
                | ((coverage == best_coverage[candidate_ids]) & (facing[candidate_ids] > best_facing[candidate_ids])))
        selected = candidate_ids[wins]
        source_index[selected] = index
        best_coverage[selected] = coverage[wins]
        best_facing[selected] = facing[selected]
        pixels = xy[selected]
        corner_owners[selected] = view['owner'][pixels[:, :, 1], pixels[:, :, 0]]
        uv[selected] = pixel_uv[selected]
        normalized_uv[selected] = (pixel_uv[selected] + .5) / [width, height]
        rgba[selected] = view['image'][pixels[:, :, 1], pixels[:, :, 0]]
    original_sources = source_index.copy()
    binding_corner_owners = corner_owners.copy()
    original_owner = np.where((corner_owners == corner_owners[:, :1]).all(axis=1), corner_owners[:, 0], 0)
    retain_semantics = (~front_evidence) & (original_owner > 0)
    owners[retain_semantics] = original_owner[retain_semantics]
    locked = owners > 0
    # The canonical original chart is itself the visible artwork for this
    # face. Keep its original boundary texels, including source antialiasing.
    canonical_chart = front_evidence & (original_sources == front_index)
    direct_chart = canonical_chart.copy()
    for index, (candidate_ids, _, _, _, _, visible_centers) in enumerate(evidence):
        original = original_sources[candidate_ids] == index
        centered = (visible_centers > 0) & (visible_centers == owners[candidate_ids])
        direct_chart[candidate_ids[original & centered]] = True
    # Retain the observed seam from the original source when the complete
    # visibility witness and its center agree with the face owner. A new
    # donor still needs an entirely same-owner footprint.
    reselect = locked & ~direct_chart
    source_index[reselect] = -1
    best_coverage[reselect] = -1
    best_facing[reselect] = -np.inf
    uv[reselect] = normalized_uv[reselect] = np.nan
    rgba[reselect] = 0
    # A face's color donor uses a single interior owner. Rig vertices retain
    # their individually sampled labels where a real source boundary cuts it.
    resolved_corners = locked & ~retain_semantics
    corner_owners[resolved_corners] = semantic_corners[resolved_corners]
    for index, (view, entry) in enumerate(zip(registered, evidence)):
        candidate_ids, coverage, facing, pixel_uv, witnessed, _ = entry
        height, width = view['owner'].shape
        low = np.floor(pixel_uv.min(axis=1)).astype(int)
        high = np.ceil(pixel_uv.max(axis=1)).astype(int)
        labels = owners[candidate_ids]
        inside = (low >= 0).all(axis=1) & (high < [width, height]).all(axis=1) & reselect[candidate_ids]
        matches_witness = (witnessed > 0) & (witnessed == labels)
        eligible = np.zeros(len(candidate_ids), bool)
        for owner in np.unique(labels[inside & (labels > 0)]):
            rows = np.flatnonzero(inside & (labels == owner))
            valid = (view['owner'] == owner) & (view['image'][:, :, 3] > 0)
            eligible[rows] = _owned_chart_footprints(pixel_uv[rows], valid)
        if index == front_index:
            eligible |= reselect[candidate_ids] & matches_witness
        wins = eligible & ((coverage > best_coverage[candidate_ids])
                           | ((coverage == best_coverage[candidate_ids]) & (facing > best_facing[candidate_ids])))
        selected = candidate_ids[wins]
        best_coverage[selected] = coverage[wins]
        best_facing[selected] = facing[wins]
        source_index[selected] = index
        uv[selected] = pixel_uv[wins]
        normalized_uv[selected] = (pixel_uv[wins] + .5) / [width, height]
        pixels = np.floor(pixel_uv[wins] + .5).astype(int)
        rgba[selected] = view['image'][pixels[:, :, 1], pixels[:, :, 0]]
    vertex_owners, semantic_conflicts = _unambiguous_vertex_owners(len(vertices), triangles, corner_owners)
    # A source-paint decision supplies no new rig fitting evidence. Preserve
    # the established shared-vertex binding map independently of its donor.
    binding_owners, _ = _unambiguous_vertex_owners(len(vertices), triangles, binding_corner_owners)
    result = dict(positions=vertices, triangles=triangles, face_owners=owners,
                  face_corner_owners=corner_owners, vertex_owners=vertex_owners,
                  binding_vertex_owners=binding_owners,
                  vertex_semantic_conflicts=semantic_conflicts,
                  known_faces=source_index >= 0, face_source_index=source_index,
                  original_face_source_index=original_sources,
                  canonical_material_faces=canonical_chart,
                  source_ids=np.asarray([view['sourceId'] for view in views]),
                  source_projection_parity=np.asarray([view['parity']for view in registered],np.int32),
                  source_uv=uv, uv=normalized_uv, face_normals=normals,
                  face_view=np.asarray([views[i]['view'] if i >= 0 else 'unknown' for i in source_index]),
                  face_rgba=rgba, voxel_spacing=spacing,
                  geometry_kind=np.array('orthographic-silhouette-visual-hull'),
                  silhouette_field_kind=np.array('continuous-signed-silhouette-distance'),
                  silhouette_alpha_threshold=np.array(silhouette_alpha_threshold),
                  complete_model_passed=np.array(False))
    for index, view in enumerate(registered):
        result['texture_'+str(index)] = view['image'].copy()
    return result


def render_visual_hull(arrays, camera, image_size):
    """Diagnostic orthographic Z render with per-fragment fixed-source sampling.

    Returns RGBA and winning face IDs. Unknown material is opaque magenta.
    No lighting, cross-view blend or source alpha modification is applied.
    """
    width, height = image_size
    basis = np.asarray([camera[key] for key in ('right', 'down', 'toward')])
    world = (arrays['positions']-camera['center']) @ basis.T
    projected = world[:, :2]*camera['pixelsPerUnit']+camera['principalPoint']
    image = np.zeros((height, width, 4), np.uint8)
    depth = np.full((height, width), -np.inf)
    owners = np.full((height, width), -1, np.int32)
    for face, triangle in enumerate(arrays['triangles']):
        screen = projected[triangle]
        low = np.maximum(np.floor(screen.min(0)).astype(int), 0)
        high = np.minimum(np.ceil(screen.max(0)).astype(int), [width-1, height-1])
        if np.any(high < low):
            continue
        a, b, c = screen
        determinant = np.cross(b-a, c-a)
        if abs(determinant) < 1e-12:
            continue
        yy, xx = np.mgrid[low[1]:high[1]+1, low[0]:high[0]+1]
        relative = np.stack((xx, yy), axis=-1)-a
        wb = (relative[:, :, 0]*(c-a)[1]-relative[:, :, 1]*(c-a)[0])/determinant
        wc = ((b-a)[0]*relative[:, :, 1]-(b-a)[1]*relative[:, :, 0])/determinant
        weights = np.stack((1-wb-wc, wb, wc), axis=-1)
        z = weights @ world[triangle, 2]
        region = (slice(low[1], high[1]+1), slice(low[0], high[0]+1))
        winning = (weights.min(-1) >= -1e-9)&(z > depth[region])
        if not winning.any():
            continue
        colors = np.full((*winning.shape, 4), [255, 0, 180, 255], np.uint8)
        source = int(arrays['face_source_index'][face])
        if source >= 0:
            texture = arrays['texture_'+str(source)]
            source_uv = weights @ arrays['source_uv'][face]
            xy = np.floor(source_uv+.5).astype(int)
            xy[:, :, 0] = np.clip(xy[:, :, 0], 0, texture.shape[1]-1)
            xy[:, :, 1] = np.clip(xy[:, :, 1], 0, texture.shape[0]-1)
            colors = texture[xy[:, :, 1], xy[:, :, 0]]
        image[region][winning] = colors[winning]
        depth[region][winning] = z[winning]
        owners[region][winning] = face
    return image, owners
