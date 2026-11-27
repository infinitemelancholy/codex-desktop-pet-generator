"""Bind independent material corners using the existing face part labels."""
import math

import numpy as np


def _connected_owners(faces, corner_vertices, centres, owners, limit):
    """Find the nearest labelled face over shared manifold edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    face_count = len(faces)
    corners = corner_vertices[faces]
    edges = np.sort(corners[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    face_at_edge = np.repeat(np.arange(face_count), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges = edges[order]
    face_at_edge = face_at_edge[order]
    boundaries = np.r_[0, 1 + np.flatnonzero(np.any(edges[1:] != edges[:-1], axis=1)), len(edges)]
    # Ambiguous non-manifold edges do not establish connectivity.
    paired = boundaries[:-1][np.diff(boundaries) == 2]
    paired = paired[edges[paired, 0] != edges[paired, 1]]
    first, second = face_at_edge[paired], face_at_edge[paired + 1]
    distance = np.maximum(np.linalg.norm(centres[first] - centres[second], axis=1),
                          np.finfo(float).eps)
    graph = coo_matrix((np.tile(distance, 2), (np.r_[first, second], np.r_[second, first])),
                       shape=(face_count, face_count)).tocsr()
    _, _, sources = dijkstra(graph, directed=False, indices=np.flatnonzero(owners > 0),
                             return_predecessors=True, limit=limit, min_only=True)
    inferred = owners.copy()
    reached = (owners == 0) & (sources >= 0)
    inferred[reached] = owners[sources[reached]]
    return inferred


def _chain_weights(points, chain, rest, blend, projection):
    """Assign a rest-space driver and blend between adjacent segments."""
    starts = rest[chain[:-1]]
    axes = rest[chain[1:]] - starts
    if projection == 'axis-xy':
        relative = rest[chain, :2] - rest[chain[0], :2]
        chord = relative[-1]
        extent = np.linalg.norm(chord)
        tolerance = np.finfo(float).eps * 16 * max(1., np.max(np.abs(relative)))
        if extent <= tolerance:
            raise ValueError('Surface part axis-xy requires distinct chain endpoints in the rest XY plane')
        unit = chord / extent
        boundaries = relative @ unit
        lengths = np.diff(boundaries)
        if np.any(lengths <= tolerance):
            raise ValueError('Surface part axis-xy chain joints must advance from the first to last rest joint')
        along = (points[:, :2] - rest[chain[0], :2]) @ unit
        segment = np.searchsorted(boundaries[1:-1], along, side='left')
    else:
        lengths = np.linalg.norm(axes, axis=1)
        if np.any(lengths <= 0):
            raise ValueError('Surface part chain joints must define nonzero rest segments')
        units = axes / lengths[:, None]
        offset = points[:, None] - starts
        projected = np.clip(np.einsum('vsi,si->vs', offset, units), 0., lengths)
        residual = offset - projected[:, :, None] * units
        segment = np.argmin(np.einsum('vsi,vsi->vs', residual, residual), axis=1)
        boundaries = np.r_[0., np.cumsum(lengths)]
        along = boundaries[segment] + projected[np.arange(len(points)), segment]
    if len(chain) == 2:
        return np.full((len(points), 1), chain[0]), np.ones((len(points), 1))
    # Each blend is shorter than a half-segment on either side. At most
    # one joint boundary contributes a nontrivial blend at a given point.
    radius = np.minimum(lengths[1:], lengths[:-1]) * blend
    joint_boundary = boundaries[1:-1]
    # When segment lengths vary, a farther boundary can have a larger blend.
    # Choose the boundary whose normalized blend interval actually contains t.
    if blend > 0:
        nearest = np.argmin(np.abs(along[:, None] - joint_boundary) / radius, axis=1)
        width = radius[nearest]
        blend_weight = np.clip((along - joint_boundary[nearest] + width) / (2. * width), 0., 1.)
        blend_weight *= blend_weight * (3. - 2. * blend_weight)
        in_blend = (blend_weight > 0) & (blend_weight < 1)
        first = np.where(in_blend, nearest, segment)
        second = np.where(in_blend, nearest + 1, segment)
        blend_weight[~in_blend] = 0.
    else:
        first = second = segment
        blend_weight = np.zeros(len(points))
    return chain[np.column_stack((first, second))], np.column_stack((1. - blend_weight, blend_weight))


def bind_surface_parts(mesh, rig, specification):
    """Apply descriptor surfacePartBindings to a render mesh with unique face corners.

    `owners` maps positive face owner IDs to a `joint` or a `chain` of
    names. The last chain joint is an endpoint; each preceding joint
    drives the following rest segment. `blendFraction` defaults to 0.16.
    `projection` defaults to `closest-segment`. `axis-xy` projects corners
    and joints onto the same rest XY line, requiring monotone joint positions.
    `unknown` defaults to `preserve`. `nearest-connected` may use
    `unknownMaxDistance` in rest units, with no change to semantic or material
    observations. Only explicit shared topology can connect distinct faces.
    """
    if not isinstance(specification, dict) or specification.keys() - {'owners', 'unknown', 'unknownMaxDistance'}:
        raise ValueError('surfacePartBindings requires an owners map and optional unknown-face settings')
    configured = specification.get('owners')
    if not isinstance(configured, dict) or not configured:
        raise ValueError('surfacePartBindings.owners must be a nonempty map of positive face owner IDs')
    policy = specification.get('unknown', 'preserve')
    if policy not in ('preserve', 'nearest-connected'):
        raise ValueError('surfacePartBindings.unknown must be preserve or nearest-connected')
    limit = specification.get('unknownMaxDistance', math.inf)
    if 'unknownMaxDistance' in specification and (
            policy != 'nearest-connected' or type(limit) not in (int, float)
            or not math.isfinite(limit) or limit <= 0):
        raise ValueError('unknownMaxDistance requires nearest-connected and a positive finite distance')

    names = {name: index for index, name in enumerate(rig['joint_names'])}
    parts = {}
    for owner, part in configured.items():
        if (not isinstance(owner, str) or not owner.isdecimal() or int(owner) <= 0
                or int(owner) in parts or not isinstance(part, dict)):
            raise ValueError('Surface part bindings require unique positive owner IDs')
        if set(part) == {'joint'}:
            chain, blend = [part['joint']], 0.
            projection = 'closest-segment'
        elif 'chain' in part and not part.keys() - {'chain', 'blendFraction', 'projection'}:
            chain, blend = part['chain'], part.get('blendFraction', .16)
            if (not isinstance(chain, list) or len(chain) < 2
                    or type(blend) not in (int, float) or not 0 <= blend < .5):
                raise ValueError('Surface part chain needs at least two joint names and blendFraction in [0, .5)')
            projection = part.get('projection', 'closest-segment')
            if projection not in ('closest-segment', 'axis-xy'):
                raise ValueError('Surface part chain projection must be closest-segment or axis-xy')
        else:
            raise ValueError('Surface part owner needs a joint or chain')
        if (any(not isinstance(name, str) or name not in names for name in chain)
                or len(set(chain)) != len(chain)):
            raise ValueError('Surface part joints must be distinct names in the rig')
        parts[int(owner)] = np.array([names[name] for name in chain]), blend, projection

    faces, owners, points = mesh['triangles'], mesh['face_owners'], mesh['positions']
    if np.unique(faces).size != faces.size:
        raise ValueError('surfacePartBindings requires independent material vertices for every face corner')
    ids, weights = rig['skin_joints'].copy(), rig['skin_weights'].copy()
    if policy == 'nearest-connected' and np.any(owners == 0) and np.any(owners > 0):
        topology = mesh.get('shared_grid_ids', np.arange(len(points)))
        owners = _connected_owners(faces, topology, points[faces].mean(axis=1), owners, limit)
    for owner, (chain, blend, projection) in parts.items():
        selected = faces[owners == owner].ravel()
        if not len(selected):
            continue
        if len(chain) == 1:
            part_ids, part_weights = chain, np.ones((1, 1))
        else:
            part_ids, part_weights = _chain_weights(points[selected], chain, rig['joint_rest'], blend, projection)
        if part_weights.shape[1] > weights.shape[1]:
            raise ValueError('Surface part blend requires two skin weight slots')
        slots = part_weights.shape[1]
        ids[selected], weights[selected] = chain[0], 0.
        ids[selected, :slots], weights[selected, :slots] = part_ids, part_weights
    return {**rig, 'skin_joints': ids, 'skin_weights': weights}
