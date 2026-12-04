"""Descriptor-driven fixed-length rig and geometric segment skin weights."""
import numpy as np


def build_rig(mesh, descriptor, *, influences=4, projected_owners=None):
    """Build a rig from joints [{name,parent,position:[x,y,z],owners?:[id]}].

    Positions are normalized by image width,height,min(width,height); x/y map
    to pixel centers. Parents are names or null and precede children. Optional
    owners restrict segment influences to semantic vertex owners. Unmatched
    owner assignments fail instead of silently binding to another body part.
    The weights are distance-based estimates, not automatic anatomical proof.
    """
    joints = descriptor['joints']
    if not joints or not isinstance(influences, int) or influences < 1:
        raise ValueError('Nonempty joint descriptor and positive influences required')
    names = [joint['name'] for joint in joints]
    if len(set(names)) != len(names):
        raise ValueError('Unique joint names required')
    height, width = mesh['texture'].shape[:2]
    normalized = np.asarray([joint['position'] for joint in joints], float)
    if (normalized.shape != (len(joints), 3) or not np.isfinite(normalized).all()
            or np.any((normalized[:, :2] < 0) | (normalized[:, :2] > 1))):
        raise ValueError('Finite normalized XYZ with x/y in [0,1] required')
    rest = normalized*[width, height, min(width, height)]-[0.5, 0.5, 0.]
    parents = np.full(len(joints), -1, np.int32)
    for index, joint in enumerate(joints):
        parent = joint.get('parent')
        if parent is not None:
            if parent not in names[:index]:
                raise ValueError('Parents must precede their children')
            parents[index] = names.index(parent)
    offsets = rest.copy()
    children = np.flatnonzero(parents >= 0)
    offsets[children] -= rest[parents[children]]
    lengths = np.linalg.norm(offsets, axis=1)
    if np.any(lengths[children] <= 1e-10):
        raise ValueError('Every bone requires a nonzero rest length')
    points = mesh['positions']
    eligible_owners = mesh['vertex_owners']
    if projected_owners is not None:
        from .skin_binding import local_owner_correction
        candidate = dict(joint_rest=rest, joint_parents=parents)
        eligible_owners = local_owner_correction(mesh, candidate, joints, projected_owners)
    distances = np.full((len(points), len(joints)), np.inf)
    for index, joint in enumerate(joints):
        start = rest[parents[index]] if parents[index] >= 0 else rest[index]
        delta = rest[index]-start
        denominator = float(delta@delta)
        fraction = np.clip((points-start)@delta/denominator, 0., 1.) if denominator else 0.
        closest = start+np.asarray(fraction)[..., None]*delta
        distance = np.linalg.norm(points-closest, axis=1)
        allowed = joint.get('owners')
        if allowed is not None:
            distance[~np.isin(eligible_owners, allowed)] = np.inf
        distances[:, index] = distance
    if np.any(~np.isfinite(distances).any(axis=1)):
        raise ValueError('Every vertex owner needs at least one eligible joint')
    count = min(influences, len(joints))
    ids = np.argsort(distances, axis=1, kind='stable')[:, :count]
    selected = np.take_along_axis(distances, ids, axis=1)
    scale = min(width, height)*0.01
    weights = np.where(np.isfinite(selected), 1./(selected+scale)**2, 0.)
    weights /= weights.sum(axis=1, keepdims=True)
    owner_weights = descriptor.get('ownerJointWeights', {})
    profiles = descriptor.get('ownerWeightProfiles', [])
    bands = descriptor.get('ownerWeightBands', [])
    if owner_weights or profiles or bands:
        dense = np.zeros((len(points), len(joints)))
        np.put_along_axis(dense, ids, weights, axis=1)
        for owner, mapping in owner_weights.items():
            values = np.zeros(len(joints))
            for name, value in mapping.items():
                if name not in names or not np.isfinite(value) or value < 0:
                    raise ValueError('Owner joint weights require known joints and nonnegative finite values')
                values[names.index(name)] = value
            if values.sum() <= 0:
                raise ValueError('Owner joint weights must have positive total')
            dense[mesh['vertex_owners'] == int(owner)] = values/values.sum()
        for profile in profiles:
            first, second = names.index(profile['fromJoint']), names.index(profile['toJoint'])
            start, end = float(profile['startRatio']), float(profile['endRatio'])
            if not np.isfinite([start, end]).all() or end <= start:
                raise ValueError('Owner profile requires increasing finite ratios')
            axis = rest[second]-rest[first]
            if axis@axis <= 1e-20:
                raise ValueError('Owner profile joint axis must have nonzero length')
            chosen = mesh['vertex_owners'] == profile['owner']
            t = np.clip(((points[chosen]-rest[first])@axis/(axis@axis)-start)/(end-start), 0., 1.)
            blend = t*t*t*(10+t*(-15+6*t))
            dense[chosen] = 0.
            dense[np.flatnonzero(chosen), first] = 1.-blend
            dense[np.flatnonzero(chosen), second] = blend
        for band in bands:
            # Bands use immutable rest-space coordinates, never a projected
            # camera UV: a multiview atlas may place the same surface anywhere.
            axis = band['axis']
            knots = band['knots']
            if axis not in ('x', 'y', 'z') or len(knots) < 2:
                raise ValueError('Owner weight band needs a rest axis and at least two knots')
            ratios = np.asarray([knot['ratio'] for knot in knots], float)
            values = np.zeros((len(knots), len(joints)))
            if not np.isfinite(ratios).all() or np.any(np.diff(ratios) <= 0):
                raise ValueError('Owner weight band ratios must be finite and strictly increasing')
            for row, knot in enumerate(knots):
                for name, value in knot['weights'].items():
                    if name not in names or not np.isfinite(value) or value < 0:
                        raise ValueError('Owner weight band needs known joints and nonnegative finite weights')
                    values[row, names.index(name)] = value
            if np.any(values.sum(axis=1) <= 0):
                raise ValueError('Every owner weight band knot needs positive total weight')
            values /= values.sum(axis=1, keepdims=True)
            chosen = np.flatnonzero(mesh['vertex_owners'] == band['owner'])
            component = ('x', 'y', 'z').index(axis)
            size = (width, height, min(width, height))[component]
            coordinate = (points[chosen, component]+(0.5 if component < 2 else 0.))/size
            interval = np.clip(np.searchsorted(ratios, coordinate, side='right')-1, 0, len(knots)-2)
            t = np.clip((coordinate-ratios[interval])/(ratios[interval+1]-ratios[interval]), 0., 1.)
            blend = t*t*t*(10+t*(-15+6*t))
            dense[chosen] = values[interval]*(1.-blend[:, None])+values[interval+1]*blend[:, None]
        ids = np.argsort(-dense, axis=1, kind='stable')[:, :count]
        weights = np.take_along_axis(dense, ids, axis=1)
        weights /= weights.sum(axis=1, keepdims=True)
    continuation = descriptor.get('bindingUnknownWeightContinuation')
    if continuation:
        ids, weights = _binding_unknown_weight_continuation(mesh, ids, weights, len(joints))
    if continuation == 'edge-aware':
        ids, weights = _regularize_continued_binding(mesh, ids, weights, names)
    regions = descriptor.get('bindingWeightRegions', [])
    if regions:
        ids, weights = _regularize_continued_binding(mesh, ids, weights, names, regions=regions)
    if descriptor.get('unknownWeightRegions'):
        ids, weights = _unknown_region_weights(mesh, ids, weights, len(joints),
                                               descriptor['unknownWeightRegions'])
    sewn_pairs = descriptor.get('sewnOwnerPairs', [])
    if sewn_pairs:
        ids, weights = _sewn_weights(mesh, ids, weights, len(joints), sewn_pairs,
                                     descriptor.get('sewnTransitionRings', 4))
    return dict(joint_names=np.asarray(names), joint_parents=parents,
                joint_rest=rest, joint_offsets=offsets, bone_lengths=lengths,
                skin_joints=ids.astype(np.int32), skin_weights=weights)


def _binding_unknown_weight_continuation(mesh, ids, weights, joint_count):
    """Continue known weights through actual owner0 binding topology.

    Call on the unique binding mesh before material-corner expansion. Only
    owner0 weights change; semantic/material flags and rest geometry do not.
    Components without an observed owner boundary retain their input weights.
    No screen-space proximity creates an edge or an attachment.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve
    count = len(ids)
    triangles = mesh['triangles']
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = edges[edges[:, 0] != edges[:, 1]]
    graph = coo_matrix((np.ones(len(edges)*2),
                        (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                       shape=(count, count)).tocsr()
    graph.data[:] = 1.
    unknown = np.flatnonzero(mesh['vertex_owners'] == 0)
    if not len(unknown):
        return ids, weights
    known = np.flatnonzero(mesh['vertex_owners'] != 0)
    _, components = connected_components(graph[unknown][:, unknown], directed=False)
    boundary_count = np.asarray(graph[unknown][:, known].sum(axis=1)).ravel()
    anchored = np.unique(components[boundary_count > 0])
    selected = unknown[np.isin(components, anchored)]
    if not len(selected):
        return ids, weights
    dense = np.zeros((count, joint_count))
    # Zero-weight slots can repeat the same joint as an active influence.
    np.add.at(dense, (np.arange(count)[:, None], ids), weights)
    laplacian = diags(np.asarray(graph.sum(axis=1)).ravel())-graph
    continued = np.maximum(0., spsolve(laplacian[selected][:, selected].tocsc(),
                                       graph[selected][:, known]@dense[known])).reshape(len(selected), joint_count)
    continued_ids = np.argsort(-continued, axis=1, kind='stable')[:, :ids.shape[1]]
    continued_weights = np.take_along_axis(continued, continued_ids, axis=1)
    output_ids, output = ids.copy(), weights.copy()
    output_ids[selected] = continued_ids
    output[selected] = continued_weights / continued_weights.sum(axis=1, keepdims=True)
    return output_ids, output


def _binding_box_mask(mesh, boxes):
    bounds = np.asarray(boxes, float)
    if (bounds.ndim != 3 or bounds.shape[1:] != (2, 3)
            or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError('Binding weight regions require finite increasing normalized rest XYZ bounds')
    height, width = mesh['texture'].shape[:2]
    bounds = bounds * [width, height, min(width, height)] - [0.5, 0.5, 0.]
    points = mesh['positions']
    inside = np.zeros(len(points), bool)
    for low, high in bounds:
        inside |= np.all((points >= low) & (points <= high), axis=1)
    return inside


def _regularize_continued_binding(mesh, ids, weights, joint_names, *, regions=None):
    """Soften weight gradients along real rest edges on inferred surfaces.

    Short hull edges couple more strongly than full-size faces. Anchor the
    solve to authored owner weights and let inferred weights move more freely.
    Automatic continuation changes only mixed observed/unobserved components.
    Explicit regions are pairs of rest XYZ bounds normalized like joint
    positions. A region object can also set a common fidelity to existing
    weights and anchor a labelled part to a chosen joint within its rest box.
    Outside vertices act as fixed boundary conditions.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve

    faces = mesh['triangles']
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    first, second = np.unique(np.sort(edges, axis=1), axis=0).T
    joined = first != second
    first, second = first[joined], second[joined]
    length = np.linalg.norm(mesh['positions'][first]-mesh['positions'][second], axis=1)
    if not np.any(length > 0):
        return ids, weights
    typical_length = np.median(length[length > 0])
    conductance = (typical_length / np.maximum(length, .01 * typical_length))**2
    graph = coo_matrix((np.tile(conductance, 2), (np.r_[first, second], np.r_[second, first])),
                       shape=(len(ids), len(ids))).tocsr()
    owners = mesh['vertex_owners']
    observed = owners != 0
    joint_count = len(joint_names)
    authored = []
    if regions is None:
        _, components = connected_components(graph, directed=False)
        mixed = np.intersect1d(components[observed], components[~observed])
        selected = np.flatnonzero(np.isin(components, mixed))
        anchor = np.where(observed[selected], .25, .0125)
    else:
        if isinstance(regions, dict):
            if 'bounds' not in regions or regions.keys() - {'bounds', 'fidelity', 'anchors'}:
                raise ValueError('Binding weight region object needs bounds and optional fidelity and anchors')
            inside = _binding_box_mask(mesh, regions['bounds'])
            fidelity = regions.get('fidelity', .55)
            if type(fidelity) not in (int, float) or not np.isfinite(fidelity) or fidelity <= 0:
                raise ValueError('Binding weight region fidelity must be finite and positive')
            authored = regions.get('anchors', [])
            if not isinstance(authored, list):
                raise ValueError('Binding weight region anchors must be a list')
            unknown_fidelity = fidelity / 8
        else:
            inside = _binding_box_mask(mesh, regions)
            fidelity, unknown_fidelity = .55, .08
        selected = np.flatnonzero(inside)
        fixed = np.flatnonzero(~inside)
        anchor = np.where(observed[selected], fidelity, unknown_fidelity)
    if not len(selected):
        return ids, weights

    dense = np.zeros((len(ids), joint_count))
    np.add.at(dense, (np.arange(len(ids))[:, None], ids), weights)
    preferred = dense[selected].copy()
    for target in authored:
        if not isinstance(target, dict) or target.keys() != {'owner', 'joint', 'bounds'}:
            raise ValueError('Binding region anchors need owner, joint and bounds')
        owner, joint = target['owner'], target['joint']
        if type(owner) is not int or owner <= 0 or joint not in joint_names:
            raise ValueError('Binding region anchors need a positive owner and known joint')
        matching = (owners[selected] == owner) & _binding_box_mask(mesh, [target['bounds']])[selected]
        preferred[matching] = 0.
        preferred[matching, joint_names.index(joint)] = 1.
        anchor[matching] = fidelity * 4.
    adjacent = graph[selected]
    rhs = anchor[:, None] * preferred
    if regions is None:
        adjacent = adjacent[:, selected]
        laplacian = diags(np.asarray(adjacent.sum(axis=1)).ravel() + anchor) - adjacent
    else:
        rhs += adjacent[:, fixed] @ dense[fixed]
        laplacian = diags(np.asarray(adjacent.sum(axis=1)).ravel() + anchor) - adjacent[:, selected]
    smooth = np.maximum(0., spsolve(laplacian.tocsc(), rhs)).reshape(len(selected), joint_count)

    count = ids.shape[1]
    ranked = np.argsort(-smooth, axis=1, kind='stable')[:, :count+1]
    ranked_weights = np.take_along_axis(smooth, ranked, axis=1)
    retained = ranked_weights[:, :count].copy()
    if joint_count > count:
        # Fade a departing influence to zero where it ties the incoming one.
        threshold = ranked_weights[:, count:count+1]
        retained -= threshold
        tied = retained.sum(axis=1) == 0.
        retained[tied] = ranked_weights[tied, :count]
    output_ids, output_weights = ids.copy(), weights.copy()
    output_ids[selected] = ranked[:, :count]
    output_weights[selected] = retained / retained.sum(axis=1, keepdims=True)
    return output_ids, output_weights


def _unknown_region_weights(mesh, ids, weights, joint_count, regions):
    """Infer weights only on explicitly scoped owner0 source-front endpoints.

    Known boundary-owner weights are fixed Dirichlet data, never averaged with
    root-only unknown weights. Harmonic continuation is bounded in source UV
    and topology; outside vertices retain their prior weights. This changes no
    semantic owner, material flag, source position, UV, or topology.
    """
    from collections import defaultdict
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    dense = np.zeros((len(ids), joint_count))
    np.put_along_axis(dense, ids, weights, axis=1)
    owner = mesh['vertex_owners']; uv = mesh['source_uv']
    height, width = mesh['texture'].shape[:2]
    adjacency = defaultdict(set)
    for face in mesh['triangles']:
        for a, b in zip(face, np.roll(face, -1)):
            adjacency[int(a)].add(int(b)); adjacency[int(b)].add(int(a))
    for region in regions:
        box = np.asarray(region['box'], float)
        boundary_owners = region['boundaryOwners']
        rings = region.get('transitionRings', 4)
        if (box.shape != (4,) or not np.isfinite(box).all() or np.any((box < 0) | (box > 1))
                or box[0] >= box[2] or box[1] >= box[3] or not isinstance(rings, int) or rings < 1
                or not boundary_owners or any(not isinstance(value, int) or value <= 0 for value in boundary_owners)):
            raise ValueError('Unknown weight region needs normalized box, positive boundary owners and transition rings')
        lo, hi = box[:2]*[width, height]-.5, box[2:]*[width, height]-.5
        inside = np.all((uv >= lo) & (uv <= hi), axis=1)
        observed = defaultdict(list)
        other_boundary_uv = set()
        for index in np.flatnonzero(inside & (owner > 0) & ~np.isin(owner, boundary_owners)):
            other_boundary_uv.add(tuple(uv[index]))
        for index in np.flatnonzero(inside & np.isin(owner, boundary_owners)):
            observed[tuple(uv[index])].append(int(index))
        constraints = {}
        protected = set()
        for index in np.flatnonzero(inside & (owner == 0)):
            if tuple(uv[index]) in other_boundary_uv:
                protected.add(int(index))
                continue
            matches = observed.get(tuple(uv[index]), [])
            matches = [other for other in matches if np.array_equal(mesh['positions'][index], mesh['positions'][other])]
            if matches:
                constraints[int(index)] = dense[matches].mean(axis=0)
        if not constraints:
            raise ValueError('Unknown region has no exact source-rest boundary match')
        for index, value in constraints.items():
            dense[index] = value
        neighborhood = set(constraints); frontier = set(constraints)
        steps = len(ids) if region.get('connectedComponent', False) else rings
        for _ in range(steps):
            frontier = {neighbor for vertex in frontier for neighbor in adjacency[vertex]
                        if owner[neighbor] == 0 and inside[neighbor]
                        and neighbor not in protected}-neighborhood
            if not frontier:
                break
            neighborhood.update(frontier)
        unknown = sorted(neighborhood-set(constraints)); lookup = {v: i for i, v in enumerate(unknown)}
        matrix = lil_matrix((len(unknown), len(unknown))); rhs = np.zeros((len(unknown), joint_count))
        for row, vertex in enumerate(unknown):
            matrix[row, row] = len(adjacency[vertex])
            for neighbor in adjacency[vertex]:
                if neighbor in lookup:
                    matrix[row, lookup[neighbor]] = -1.
                else:
                    rhs[row] += dense[neighbor]
        if unknown:
            dense[unknown] = np.maximum(0., spsolve(matrix.tocsr(), rhs))
    selected = np.argsort(-dense, axis=1, kind='stable')[:, :ids.shape[1]]
    result = np.take_along_axis(dense, selected, axis=1)
    result /= result.sum(axis=1, keepdims=True)
    return selected, result


def reconcile_material_seams(mesh, rig, specification=(), *, same_owner=False):
    """Share skin weights across connected material corners without welding their UVs.

    Rebinding may split the skin along a common physical edge. Same-owner
    reconciliation joins confirmed positive face owners. Explicit groups
    join their different owners and may select endpoints with a rest-space
    XYZ box. A group including inferred owner 0 requires such a box.
    """
    if not isinstance(specification, (list, tuple)):
        raise ValueError('materialSkinSeams requires a list of registered owner groups')
    groups = []
    for group in specification:
        if not isinstance(group, dict) or group.keys() - {'owners', 'bounds'}:
            raise ValueError('A material skin seam requires owners and optional rest XYZ bounds')
        owners = group.get('owners')
        if (not isinstance(owners, list) or len(owners) < 2
                or any(type(owner) is not int or owner < 0 for owner in owners)
                or len(set(owners)) != len(owners)):
            raise ValueError('A material skin seam requires distinct nonnegative face owners')
        bounds = np.asarray(group['bounds'], float) if 'bounds' in group else None
        if bounds is None and 0 in owners:
            raise ValueError('A material skin seam containing owner 0 requires rest XYZ bounds')
        if bounds is not None and (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
                                   or np.any(bounds[0] > bounds[1])):
            raise ValueError('Material skin seam bounds require finite ordered rest XYZ corners')
        groups.append((owners, bounds))

    grid = mesh.get('shared_grid_ids')
    if grid is None:
        if groups:
            raise ValueError('materialSkinSeams requires registered shared mesh topology')
        return rig
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    faces, owner, positions = (mesh[key] for key in ('triangles', 'face_owners', 'positions'))
    corners = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    physical = grid[corners]
    keys = np.sort(physical, axis=1)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    sorted_keys = keys[order]
    breaks = np.r_[0, 1 + np.flatnonzero(np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)), len(order)]
    paired = breaks[:-1][np.diff(breaks) == 2]
    left, right = order[paired], order[paired + 1]
    # Oppositely oriented edges with two different third vertices distinguish
    # an actual common edge from a duplicated face or non-manifold contact.
    opposite = np.all(physical[left] == physical[right, ::-1], axis=1)
    third_left = grid[faces[left // 3, (left + 2) % 3]]
    third_right = grid[faces[right // 3, (right + 2) % 3]]
    manifold = opposite & (keys[left, 0] != keys[left, 1]) & (third_left != third_right)
    left, right = left[manifold], right[manifold]
    left_owner, right_owner = owner[left // 3], owner[right // 3]
    first, second = corners[left], corners[right, ::-1]
    same_position = np.all(positions[first] == positions[second], axis=-1)
    distinct = (first != second) & same_position
    selected = np.zeros(first.shape, dtype=bool)
    activated = np.zeros(first.shape, dtype=bool)
    if same_owner:
        known = mesh.get('semantic_known_faces', owner > 0)
        auto = (left_owner == right_owner) & (left_owner > 0) & known[left // 3] & known[right // 3]
        activated |= auto[:, None] & distinct
    for owners, bounds in groups:
        eligible = np.isin(left_owner, owners) & np.isin(right_owner, owners)
        included = eligible[:, None] & same_position
        if bounds is not None:
            included &= np.all((positions[first] >= bounds[0]) & (positions[first] <= bounds[1]), axis=-1)
        cross = included & (left_owner != right_owner)[:, None]
        found = cross.any(axis=1)
        if set(np.r_[left_owner[found], right_owner[found]]) != set(owners):
            raise ValueError('Registered material skin seam owners do not share edges within the selected bounds')
        # An authorized cross-owner edge also carries its adjoining material
        # corners around each endpoint. Other fans at the same point stay split.
        selected |= included & distinct
        activated |= cross
    selected |= activated & distinct

    a, b = first[selected], second[selected]
    ids, weights = rig['skin_joints'], rig['skin_weights']
    differs = np.any((ids[a] != ids[b]) | (weights[a] != weights[b]), axis=1)
    if not differs.any():
        return rig
    involved = np.isin(grid[a], grid[a[differs]])
    vertices, links = np.unique(np.r_[a[involved], b[involved]], return_inverse=True)
    first_link, second_link = np.split(links, 2)
    graph = coo_matrix((np.ones(len(first_link)), (first_link, second_link)), shape=(len(vertices), len(vertices)))
    component_count, labels = connected_components(graph, directed=False)
    active_components = np.zeros(component_count, dtype=bool)
    active_components[labels[np.isin(vertices, first[activated])]] = True
    grouped = np.argsort(labels, kind='stable')
    breaks = 1 + np.flatnonzero(np.diff(labels[grouped]))
    result_ids, result_weights = ids.copy(), weights.copy()
    for component in np.split(grouped, breaks):
        if not active_components[labels[component[0]]]:
            continue
        component = vertices[component]
        if (ids[component] == ids[component[0]]).all() and (weights[component] == weights[component[0]]).all():
            continue
        distribution = np.bincount(ids[component].ravel(), weights=weights[component].ravel(),
                                   minlength=len(rig['joint_names']))
        joints = np.argsort(-distribution, kind='stable')[:ids.shape[1]]
        influence = distribution[joints]
        result_ids[component] = joints
        result_weights[component] = influence / influence.sum()
    return {**rig, 'skin_joints': result_ids, 'skin_weights': result_weights}


def _sewn_weights(mesh, ids, weights, joint_count, pairs, rings):
    """Constrain only declared same-source seams, with harmonic neighborhood.

    Shared UV and rest XYZ identify actual duplicated source endpoints. There
    is no nearest-screen-point weld. Boundary conditions stay fixed outside
    the declared transition rings. Output keeps the renderer's four influences.
    """
    from collections import defaultdict
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    if (not isinstance(rings, int) or rings < 1
            or any(len(pair) != 2 or pair[0] == pair[1]
                   or any(not isinstance(owner, int) or owner < 0 for owner in pair)
                   for pair in pairs)):
        raise ValueError('Distinct integer sewn owner pairs and positive transition rings required')
    owner = mesh['vertex_owners']; positions = mesh['positions']; uv = mesh['source_uv']
    eligible = {int(value) for pair in pairs for value in pair}
    groups = defaultdict(list)
    for index in np.flatnonzero(np.isin(owner, list(eligible))):
        groups[tuple(uv[index])].append(int(index))
    dense = np.zeros((len(ids), joint_count))
    np.put_along_axis(dense, ids, weights, axis=1)
    seam = set()
    allowed = {frozenset(pair) for pair in pairs}
    for group in groups.values():
        # Transitive unions happen only through explicitly declared pairs at
        # this exact source UV; undeclared coincident hair/skin stays separate.
        components = [{index} for index in group]
        for first in group:
            for second in group:
                if (frozenset((int(owner[first]), int(owner[second]))) in allowed
                        and np.array_equal(positions[first], positions[second])):
                    a = next(part for part in components if first in part)
                    b = next(part for part in components if second in part)
                    if a is not b:
                        a.update(b); components.remove(b)
        for component in components:
            if len(component) > 1:
                indices = sorted(component)
                dense[indices] = dense[indices].mean(axis=0)
                seam.update(indices)
    if not seam:
        raise ValueError('Declared sewn owners have no exact shared source endpoints')
    adjacency = defaultdict(set)
    for face in mesh['triangles']:
        for a, b in zip(face, np.roll(face, -1)):
            adjacency[int(a)].add(int(b)); adjacency[int(b)].add(int(a))
    neighborhood = set(seam); frontier = set(seam)
    for _ in range(rings):
        frontier = {neighbor for vertex in frontier for neighbor in adjacency[vertex]}-neighborhood
        neighborhood.update(frontier)
    unknown = sorted(neighborhood-seam)
    lookup = {vertex: index for index, vertex in enumerate(unknown)}
    matrix = lil_matrix((len(unknown), len(unknown)))
    rhs = np.zeros((len(unknown), joint_count))
    for row, vertex in enumerate(unknown):
        matrix[row, row] = len(adjacency[vertex])
        for neighbor in adjacency[vertex]:
            if neighbor in lookup:
                matrix[row, lookup[neighbor]] = -1.
            else:
                rhs[row] += dense[neighbor]
    if unknown:
        dense[unknown] = np.maximum(0., spsolve(matrix.tocsr(), rhs))
    selected = np.argsort(-dense, axis=1, kind='stable')[:, :ids.shape[1]]
    result = np.take_along_axis(dense, selected, axis=1)
    result /= result.sum(axis=1, keepdims=True)
    return selected, result


def forward_kinematics(rig, local_rotations=None, *, root_translation=(0., 0., 0.),
                       local_position_deltas=None):
    """Use rigid local rotations and optionally adjust parent-space bone offsets."""
    count = len(rig['joint_parents'])
    rotations = np.broadcast_to(np.eye(3), (count, 3, 3)) if local_rotations is None else np.asarray(local_rotations, float)
    translation = np.asarray(root_translation, float)
    if (rotations.shape != (count, 3, 3) or not np.isfinite(rotations).all()
            or translation.shape != (3,) or not np.isfinite(translation).all()
            or not np.allclose(rotations@np.swapaxes(rotations, 1, 2), np.eye(3), atol=1e-8)
            or not np.allclose(np.linalg.det(rotations), 1., atol=1e-8)):
        raise ValueError('Proper rigid local rotations and finite root translation required')
    positions = np.empty_like(rig['joint_rest'])
    world = np.empty_like(rotations)
    offsets = rig['joint_offsets']
    if local_position_deltas is not None:
        offsets = offsets + local_position_deltas
    for index, parent in enumerate(rig['joint_parents']):
        if parent < 0:
            positions[index] = rig['joint_rest'][index]+translation
            world[index] = rotations[index]
        else:
            positions[index] = positions[parent]+world[parent]@offsets[index]
            world[index] = world[parent]@rotations[index]
    return positions, world


def skin_positions(mesh, rig, joint_positions, joint_rotations):
    """Linear blend skinning on immutable rest vertices and UVs."""
    ids = rig['skin_joints']
    relative = mesh['positions'][:, None, :]-rig['joint_rest'][ids]
    posed = np.einsum('nkij,nkj->nki', np.asarray(joint_rotations)[ids], relative)
    posed += np.asarray(joint_positions)[ids]
    return np.sum(posed*rig['skin_weights'][:, :, None], axis=1)


def solve_owner_ground_contact(mesh, posed_positions, *, owner, ground_y,
                               anchor_max_rest_y, max_iterations=120,
                               continuation_vertices=()):
    """Constrained unique-binding membrane, with mixed-owner seams pinned.

    Solve stretch/inertia energy on the actual owner subgraph. Floor is a
    unilateral bound on free vertices. A pinned point already below the floor
    remains a reported upstream failure; it is never moved through another
    body's seam. Rest positions, UVs and skeleton are not modified.
    """
    from scipy.optimize import minimize
    points = np.asarray(posed_positions, float)
    rest = mesh['binding_positions']
    triangles = mesh['binding_triangles']
    if points.shape != rest.shape or not np.isfinite(points).all():
        raise ValueError('Finite unique binding posed positions required')
    semantic = mesh['binding_vertex_owners']
    incident_other = np.zeros(len(points), bool)
    other_faces = (mesh['face_owners'] > 0) & (mesh['face_owners'] != owner)
    incident_other[triangles[other_faces].ravel()] = True
    selected = semantic == owner
    continuation = np.asarray(continuation_vertices, dtype=int)
    if len(continuation):
        if np.any((continuation < 0) | (continuation >= len(points))) or np.any(semantic[continuation] != 0):
            raise ValueError('Explicit continuation vertices must be unique-binding owner0')
        selected[continuation] = True
    pinned = selected & (incident_other | (rest[:, 1] <= anchor_max_rest_y))
    free = np.flatnonzero(selected & ~pinned)
    faces = triangles[np.any(selected[triangles], axis=1)]
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                                            faces[:, [2, 0]]]), axis=1), axis=0)
    edges = edges[(selected[edges[:, 0]] | selected[edges[:, 1]]) & (edges[:, 0] != edges[:, 1])]
    original_delta = points[edges[:, 1]]-points[edges[:, 0]]
    lengths = np.linalg.norm(original_delta, axis=1)
    initial = points[free].copy()
    initial[:, 1] = np.minimum(initial[:, 1], ground_y)
    bounds = [(None, ground_y) if axis == 1 else (None, None)
              for _ in free for axis in range(3)]
    def energy(flat):
        current = points.copy()
        current[free] = flat.reshape(-1, 3)
        delta = current[edges[:, 1]]-current[edges[:, 0]]
        distance = np.linalg.norm(delta, axis=1)
        stretch = distance-lengths
        force = delta*(stretch/np.maximum(distance, 1e-10))[:, None]
        gradient = np.zeros_like(points)
        np.add.at(gradient, edges[:, 1], force)
        np.add.at(gradient, edges[:, 0], -force)
        displacement = current[free]-points[free]
        gradient[free] += .02*displacement
        return .5*float(stretch@stretch)+.01*float(np.sum(displacement**2)), gradient[free].ravel()
    initial_energy = energy(initial.ravel())[0] if len(free) else 0.
    result = minimize(energy, initial.ravel(), jac=True, method='L-BFGS-B', bounds=bounds,
                      options=dict(maxiter=max_iterations, ftol=1e-10, gtol=1e-6)) if len(free) else None
    output = points.copy()
    if result is not None:
        output[free] = result.x.reshape(-1, 3)
    updated_length = np.linalg.norm(output[edges[:, 1]]-output[edges[:, 0]], axis=1)
    pinned_below = pinned & (points[:, 1] > ground_y+1e-8)
    report = dict(owner=int(owner), freeVertices=len(free), pinnedVertices=int(pinned.sum()),
                  inferredUnknownDomainVertices=len(continuation),
                  frozenSeamBelowGroundVertices=int(pinned_below.sum()),
                  maxPinnedPenetration=float(max(0., points[pinned, 1].max()-ground_y)) if pinned.any() else 0.,
                  freeMaxPenetration=float(max(0., output[free, 1].max()-ground_y)) if len(free) else 0.,
                  maxEdgeLengthChange=float(np.max(np.abs(updated_length-lengths))) if len(edges) else 0.,
                  floorProjectedInitialEnergy=initial_energy,
                  finalElasticInertiaEnergy=float(result.fun) if result is not None else 0.,
                  solverConverged=bool(result.success) if result is not None else True,
                  solverMessage=str(result.message) if result is not None else 'no free owner vertices',
                  iterations=int(result.nit) if result is not None else 0,
                  sharedBindingOnly=True, collisionPassed=False)
    return output, report


def solve_chain_ground_contact(mesh, rig, local_rotations, root_translation, *,
                               joints, owner, ground_y, max_evaluations=80):
    """Try fixed-length secondary joint rotations without changing body pose.

    Mixed-owner seam motion is a residual, not silently reassigned semantics.
    Callers must inspect the returned seam displacement before consuming pose.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    local = np.asarray(local_rotations, float)
    names = list(rig['joint_names'])
    controlled = [names.index(name) for name in joints]
    start_positions, start_rotations = forward_kinematics(rig, local, root_translation=root_translation)
    baseline = skin_positions(mesh, rig, start_positions, start_rotations)
    chosen = mesh['vertex_owners'] == owner
    # Only immutable shared IDs define seams; no nearest screen matching.
    owner_min = np.full(len(mesh['binding_positions']), np.iinfo(np.int32).max)
    owner_max = np.zeros(len(owner_min), int)
    positive = mesh['vertex_owners'] > 0
    np.minimum.at(owner_min, mesh['shared_grid_ids'][positive], mesh['vertex_owners'][positive])
    np.maximum.at(owner_max, mesh['shared_grid_ids'][positive], mesh['vertex_owners'][positive])
    seam = chosen & (owner_min[mesh['shared_grid_ids']] != owner_max[mesh['shared_grid_ids']])
    def evaluate(values):
        candidate = local.copy()
        candidate[controlled] = local[controlled]@Rotation.from_rotvec(values.reshape(-1, 3)).as_matrix()
        positions, rotations = forward_kinematics(rig, candidate, root_translation=root_translation)
        posed = skin_positions(mesh, rig, positions, rotations)
        return candidate, positions, rotations, posed
    def residual(values):
        posed = evaluate(values)[3]
        return np.r_[np.maximum(0., posed[chosen, 1]-ground_y),
                     (posed[seam]-baseline[seam]).ravel()*4., values*.2]
    solution = least_squares(residual, np.zeros(len(controlled)*3), bounds=(-1.6, 1.6),
                             max_nfev=max_evaluations, ftol=1e-7, xtol=1e-7)
    candidate, positions, rotations, posed = evaluate(solution.x)
    seam_motion = np.linalg.norm(posed[seam]-baseline[seam],axis=1)
    report = dict(controls=solution.x.reshape(-1,3).tolist(),jointNames=joints,
                  iterations=int(solution.nfev),solverConverged=bool(solution.success),
                  maxHairPenetration=float(max(0.,posed[chosen,1].max()-ground_y)),
                  maxSeamDisplacement=float(seam_motion.max()) if len(seam_motion) else 0.,
                  fixedBodyLocalRotations=True,collisionPassed=False)
    return positions, rotations, posed, candidate, report


def _quaternion_product(a, b):
    scalar = a[..., :1]*b[..., :1]-np.sum(a[..., 1:]*b[..., 1:], axis=-1, keepdims=True)
    vector = a[..., :1]*b[..., 1:]+b[..., :1]*a[..., 1:]+np.cross(a[..., 1:], b[..., 1:])
    return np.concatenate((scalar, vector), axis=-1)


def skin_positions_dual_quaternion(mesh, rig, joint_positions, joint_rotations):
    """Rigid dual-quaternion blend, explicitly distinct from LBS above.

    Inputs are FK-produced world rotations/positions. Blend signs align to each
    vertex's strongest joint; normalized dual part preserves rigid translation.
    This avoids LBS twist collapse, but does not certify collisions or anatomy.
    """
    rotations = np.asarray(joint_rotations, float)
    positions = np.asarray(joint_positions, float)
    if (rotations.shape != (len(rig['joint_rest']), 3, 3)
            or positions.shape != rig['joint_rest'].shape
            or not np.isfinite(rotations).all() or not np.isfinite(positions).all()
            or not np.allclose(rotations@np.swapaxes(rotations, 1, 2), np.eye(3), atol=1e-8)
            or not np.allclose(np.linalg.det(rotations), 1., atol=1e-8)):
        raise ValueError('Finite FK positions and proper rigid rotations required')
    quaternions = []
    for rotation in rotations:
        trace = np.trace(rotation)
        if trace > 0:
            scale = 2*np.sqrt(trace+1)
            q = [scale/4, (rotation[2, 1]-rotation[1, 2])/scale,
                 (rotation[0, 2]-rotation[2, 0])/scale, (rotation[1, 0]-rotation[0, 1])/scale]
        else:
            i = int(np.argmax(np.diag(rotation))); j = (i+1) % 3; k = (i+2) % 3
            scale = 2*np.sqrt(1+rotation[i, i]-rotation[j, j]-rotation[k, k])
            q = np.empty(4); q[0] = (rotation[k, j]-rotation[j, k])/scale
            q[i+1] = scale/4; q[j+1] = (rotation[j, i]+rotation[i, j])/scale
            q[k+1] = (rotation[k, i]+rotation[i, k])/scale
        quaternions.append(q)
    real = np.asarray(quaternions)
    translation = positions-np.einsum('nij,nj->ni', rotations, rig['joint_rest'])
    dual = 0.5*_quaternion_product(np.c_[np.zeros(len(real)), translation], real)
    ids = rig['skin_joints']; weights = rig['skin_weights']
    selected = real[ids]
    reference = selected[np.arange(len(ids)), np.argmax(weights, axis=1)]
    signs = np.where(np.sum(selected*reference[:, None], axis=2) < 0, -1., 1.)
    blended = np.sum(selected*(weights*signs)[:, :, None], axis=1)
    blended_dual = np.sum(dual[ids]*(weights*signs)[:, :, None], axis=1)
    norm = np.linalg.norm(blended, axis=1, keepdims=True)
    blended /= norm; blended_dual /= norm
    blended_dual -= blended*np.sum(blended*blended_dual, axis=1, keepdims=True)
    conjugate = blended.copy(); conjugate[:, 1:] *= -1
    points = np.c_[np.zeros(len(mesh['positions'])), mesh['positions']]
    rotated = _quaternion_product(_quaternion_product(blended, points), conjugate)[:, 1:]
    shift = 2*_quaternion_product(blended_dual, conjugate)[:, 1:]
    return rotated+shift


def rotation_between(source, target, *, fraction=1.):
    """Proper shortest-arc rotation, including deterministic antiparallel axes."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if (source.shape != (3,) or target.shape != (3,)
            or not np.isfinite(source).all() or not np.isfinite(target).all() or not np.isfinite(fraction)
            or min(np.linalg.norm(source), np.linalg.norm(target)) <= 1e-12):
        raise ValueError('Rotation requires finite nonzero XYZ vectors')
    if fraction == 0.:
        return np.eye(3)
    a, b = source/np.linalg.norm(source), target/np.linalg.norm(target)
    cosine = float(np.clip(a@b, -1., 1.))
    cross = np.cross(a, b)
    sine = float(np.linalg.norm(cross))
    if sine <= 1e-12:
        if cosine >= 0.:
            return np.eye(3)
        basis = np.eye(3)[np.argmin(np.abs(a))]
        axis = np.cross(a, basis)
        axis /= np.linalg.norm(axis)
        if fraction == 1.:
            return 2.*np.outer(axis, axis)-np.eye(3)
        x, y, z = axis
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        angle = np.pi*fraction
        return np.eye(3)+np.sin(angle)*skew+(1.-np.cos(angle))*(skew@skew)
    axis = cross/sine
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    if fraction == 1.:
        return np.eye(3)+sine*skew+(1.-cosine)*(skew@skew)
    angle = np.arctan2(sine, cosine)*fraction
    return np.eye(3)+np.sin(angle)*skew+(1.-np.cos(angle))*(skew@skew)


def two_bone_ik(root, target, upper_length, lower_length, pole):
    """Analytic 3D two-bone solution with clamped reach and zero bone stretch.

    Returns elbow, reachable end, and whether the requested target was reached.
    Pole defines bend direction; at singular collinearity choose a stable axis.
    """
    root, target, pole = (np.asarray(value, float) for value in (root, target, pole))
    if (any(value.shape != (3,) or not np.isfinite(value).all() for value in (root, target, pole))
            or not np.isfinite([upper_length, lower_length]).all()
            or upper_length <= 0 or lower_length <= 0):
        raise ValueError('Finite XYZ and positive fixed bone lengths required')
    delta = target-root
    distance = float(np.linalg.norm(delta))
    direction = delta/distance if distance > 1e-12 else np.array([1., 0., 0.])
    reach = float(np.clip(distance, abs(upper_length-lower_length), upper_length+lower_length))
    bend = pole-root-direction*((pole-root)@direction)
    if np.linalg.norm(bend) < 1e-12:
        axis = np.eye(3)[np.argmin(np.abs(direction))]
        bend = axis-direction*(axis@direction)
    bend /= np.linalg.norm(bend)
    along = ((reach*reach+upper_length**2-lower_length**2)/(2*reach)
             if reach > 1e-12 else 0.)
    across = np.sqrt(max(0., upper_length**2-along**2))
    elbow = root+direction*along+bend*across
    end = root+direction*reach
    return elbow, end, bool(abs(reach-distance) <= 1e-9)
