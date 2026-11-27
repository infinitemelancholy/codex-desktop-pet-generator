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


def build_visual_hull(views, bounds, resolution=(48, 64, 48), *, silhouette_alpha_threshold=0):
    """Return numeric mesh arrays compatible with mesh.fingerprint/save formats.

    views: [{sourceId, rgba:uint8 HxWx4, owner_mask:int HxW,
             camera:{right,down,toward,center,pixelsPerUnit,principalPoint}}].
    At least three named front/side/back views are required (view field).
    face_uv/source_uv are per-corner F x 3 x 2 because charts can differ at a
    shared geometric vertex. Unknown material faces use source index -1.
    Semantic owner0 can also occur on known material; the axes are independent.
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
    registered, source_ids = [], set()
    for view in views:
        image = np.asarray(view['rgba'])
        owner = np.asarray(view['owner_mask'])
        if (image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8
                or owner.shape != image.shape[:2] or not np.issubdtype(owner.dtype, np.integer)
                or np.any(owner < 0) or view['sourceId'] in source_ids):
            raise ValueError('Unique source IDs, RGBA uint8 and nonnegative integer masks required')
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
        source_ids.add(view['sourceId'])
        tolerance = view.get('silhouette_tolerance')
        if tolerance is not None and (tolerance.shape != image.shape[:2] or tolerance.dtype != np.uint8):
            raise ValueError('Silhouette tolerance requires one uint8 pixel distance per source pixel')
        registered.append(dict(image=image, owner=owner, basis=basis, tolerance=tolerance,
                               center=center, principal=principal, scale=scale, parity=parity))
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
    for index, view in enumerate(registered):
        basis, scale = view['basis'], view['scale']
        height, width = view['owner'].shape
        projected = (corners-view['center']) @ basis.T
        pixel_uv = projected[:, :, :2]*scale+view['principal']
        xy = np.floor(pixel_uv+.5).astype(int)
        inside = ((xy[:, :, 0] >= 0)&(xy[:, :, 0] < width)
                  &(xy[:, :, 1] >= 0)&(xy[:, :, 1] < height)).all(axis=1)
        safe = xy.copy(); safe[:, :, 0] = np.clip(safe[:, :, 0], 0, width-1)
        safe[:, :, 1] = np.clip(safe[:, :, 1], 0, height-1)
        face_owners = view['owner'][safe[:, :, 1], safe[:, :, 0]]
        sampled = view['image'][safe[:, :, 1], safe[:, :, 0]]
        facing = normals @ basis[2]
        # Semantic uncertainty is independent of supplied source paint. A
        # source-visible face remains textured across owner0/part boundaries.
        can_improve = (best_coverage < 3) | (facing > best_facing)
        eligible = (inside & (facing > 1e-6) & can_improve
                    & (sampled[:, :, 3] > 0).all(axis=1))
        # Every triangle can occlude, including those that cannot sample paint.
        camera_triangles = np.concatenate((pixel_uv, projected[:, :, 2:]), axis=2)
        centroid = camera_triangles[eligible].mean(axis=1)
        depth = _frontmost_triangle_depth(camera_triangles, centroid[:, :2])
        eligible[eligible] = np.isfinite(depth) & (centroid[:, 2] >= depth - 1e-6)
        candidate_ids = np.flatnonzero(eligible)
        # The centroid can see a chart whose edges project onto foreground
        # paint. Prefer a view with more visible interior samples, then use
        # facing to break ties. Insets avoid hits exactly on shared edges.
        corners_in_view = camera_triangles[candidate_ids]
        insets = .7 * corners_in_view + .3 * corners_in_view.mean(axis=1, keepdims=True)
        depth = _frontmost_triangle_depth(camera_triangles, insets[:, :, :2].reshape(-1, 2)).reshape(-1, 3)
        visible = np.isfinite(depth) & (insets[:, :, 2] >= depth - 1e-6)
        coverage = visible.sum(axis=1)
        previous_coverage = best_coverage[candidate_ids]
        wins = ((coverage > previous_coverage)
                | ((coverage == previous_coverage) & (facing[candidate_ids] > best_facing[candidate_ids])))
        selected = candidate_ids[wins]
        selected_owners = face_owners[selected]
        best_coverage[selected] = coverage[wins]
        source_index[selected] = index
        corner_owners[selected] = selected_owners
        owners[selected] = np.where((selected_owners == selected_owners[:, :1]).all(axis=1),
                                    selected_owners[:, 0], 0)
        uv[selected] = pixel_uv[selected]
        normalized_uv[selected] = (pixel_uv[selected]+.5)/[width, height]
        rgba[selected] = sampled[selected]
        best_facing[selected] = facing[selected]
    vertex_owners = np.zeros(len(vertices), np.int32)
    semantic_conflicts = np.zeros(len(vertices), bool)
    # Keep uncertainty at shared boundaries rather than let one chart's label
    # silently win. Material sources remain fixed per face-corner above.
    semantic_pairs = np.c_[triangles.ravel(), corner_owners.ravel()]
    semantic_pairs = np.unique(semantic_pairs[semantic_pairs[:, 1] > 0], axis=0)
    vertex_ids, first, label_counts = np.unique(semantic_pairs[:, 0], return_index=True, return_counts=True)
    unambiguous = label_counts == 1
    vertex_owners[vertex_ids[unambiguous]] = semantic_pairs[first[unambiguous], 1]
    semantic_conflicts[vertex_ids[~unambiguous]] = True
    result = dict(positions=vertices, triangles=triangles, face_owners=owners,
                  face_corner_owners=corner_owners, vertex_owners=vertex_owners,
                  vertex_semantic_conflicts=semantic_conflicts,
                  known_faces=source_index >= 0, face_source_index=source_index,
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
