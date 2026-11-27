"""Fixed-length leg FK support, using explicit source sole/toe anchors.

The caller supplies actual character anchors and contact semantics. This stage
does not infer shoe anatomy from a front image or certify mesh collisions.
"""
import math
import numpy as np

from .rig import forward_kinematics, rotation_between, skin_positions, two_bone_ik


def _axis_rotation(axis, angle):
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3)+math.sin(angle)*skew+(1.-math.cos(angle))*(skew@skew)


def _heel_rotation(axis, vector, up, rise):
    # Find the smallest plantarflexion within +/-60 degrees that produces the
    # requested projected heel rise about a fixed toe, in the supplied frame.
    def height(angle):
        return float((_axis_rotation(axis, angle)@vector-vector)@up)
    grid = np.linspace(-math.pi/3, math.pi/3, 65)
    roots = []
    for left, right in zip(grid[:-1], grid[1:]):
        a, b = height(left)-rise, height(right)-rise
        if a*b <= 0.:
            for _ in range(36):
                middle = (left+right)*.5
                m = height(middle)-rise
                if a*m <= 0.:
                    right = middle
                else:
                    left, a = middle, m
            roots.append((left+right)*.5)
    angle = min(roots, key=abs) if roots else min(grid, key=lambda t: abs(height(t)-rise))
    return _axis_rotation(axis, angle), float(angle), height(angle)-rise


def _project_outer_reach(delta, distance, reach, up):
    """Project to the reach sphere while penalizing ground-plane root slide."""
    lateral_weight = 16.
    vertical = float(delta @ up) * up
    lateral = delta - vertical
    vertical_squared = vertical @ vertical
    lateral_squared = lateral @ lateral
    # Solve the weighted projection's Lagrange multiplier. At the upper
    # bound, both components are at most their radial-clamp lengths.
    lower, upper = 0., lateral_weight * (distance / reach - 1.)
    for _ in range(32):
        multiplier = (lower + upper) * .5
        normal_scale = 1. / (1. + multiplier)
        lateral_scale = lateral_weight / (lateral_weight + multiplier)
        if vertical_squared * normal_scale ** 2 + lateral_squared * lateral_scale ** 2 > reach ** 2:
            lower = multiplier
        else:
            upper = multiplier
    return vertical / (1. + upper) + lateral * (lateral_weight / (lateral_weight + upper))


def solve_support(rig, local_rotations, root_translation, support_requests, legs, *, max_iterations=24):
    """Return complete FK transforms after root conditioning and leg IK.

    legs[side] requires chain=[hip,knee,ankle,toe], contactRest/source XYZ,
    groundAnchor/world XYZ, heelRest/source XYZ, footAxis/world XYZ. Optional
    groundUp defaults to [0,-1,0]; footWorldRotation defaults to identity.
    Source/world units must match the rig. Ground anchors stay frozen across
    the support interval; recomputing them from each frame would allow sliding.

    Requests accept planted/stance or {state:'toe-anchor-request', heelRise:
    source-unit distance}; pitchRadians is also available for an authored foot
    angle. air/swing/held pass through. Other requests are explicitly unresolved.
    A normalized heelRiseHeight is rejected here: bind_rig_sample converts it.
    Root reach conditioning penalizes sliding along the ground. Output
    coordinates are exclusively FK.
    """
    names = list(rig['joint_names'])
    parents = np.asarray(rig['joint_parents'], int)
    local = np.asarray(local_rotations, float).copy()
    translation = np.asarray(root_translation, float).copy()
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError('Positive root conditioning iteration budget required')
    positions, world = forward_kinematics(rig, local, root_translation=translation)
    original_root = translation.copy()
    active, unresolved, bypassed = {}, [], []
    for side, request in support_requests.items():
        state = request['state'] if isinstance(request, dict) else request
        if state in ('air', 'swing', 'held'):
            bypassed.append(side)
            continue
        if state not in ('planted', 'stance', 'toe-anchor-request', 'toe'):
            unresolved.append(dict(side=side, state=state))
            continue
        config = legs[side]
        chain = [names.index(name) for name in config['chain']]
        if len(chain) != 4 or any(parents[chain[i]] != chain[i-1] for i in range(1, 4)):
            raise ValueError('Support requires a hip-knee-ankle-toe parent chain')
        contact, anchor, heel, axis = (np.asarray(config[key], float)
                                      for key in ('contactRest', 'groundAnchor', 'heelRest', 'footAxis'))
        up = np.asarray(config.get('groundUp', [0., -1., 0.]), float)
        foot = np.asarray(config.get('footWorldRotation', np.eye(3)), float)
        if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (contact, anchor, heel, axis, up))
                or min(np.linalg.norm(axis), np.linalg.norm(up)) <= 1e-12
                or foot.shape != (3, 3) or not np.isfinite(foot).all()
                or not np.allclose(foot@foot.T, np.eye(3), atol=1e-8)
                or not np.isclose(np.linalg.det(foot), 1., atol=1e-8)):
            raise ValueError('Finite anchors, nonzero axes and proper foot rotation required')
        axis, up = axis/np.linalg.norm(axis), up/np.linalg.norm(up)
        angle, heel_residual, requested_rise = 0., 0., 0.
        if state in ('toe-anchor-request', 'toe'):
            if not isinstance(request, dict) or 'heelRiseHeight' in request:
                raise ValueError('Toe request requires heelRise in rig units or pitchRadians')
            if 'pitchRadians' in request:
                angle = float(request['pitchRadians'])
                if not np.isfinite(angle):
                    raise ValueError('Finite toe pitch required')
                foot = _axis_rotation(axis, angle)@foot
            else:
                requested_rise = float(request['heelRise'])
                if not np.isfinite(requested_rise) or requested_rise < 0.:
                    raise ValueError('Finite nonnegative heelRise required')
                delta, angle, heel_residual = _heel_rotation(axis, foot@(heel-contact), up, requested_rise)
                foot = delta@foot
        ankle = chain[2]
        target = anchor-foot@(contact-np.asarray(rig['joint_rest'][ankle]))
        lengths = [float(np.linalg.norm(rig['joint_offsets'][chain[i]])) for i in (1, 2)]
        if min(lengths) <= 1e-10:
            raise ValueError('Support leg bones must have positive lengths')
        active[side] = dict(chain=chain, target=target, foot=foot, anchor=anchor,
                            contact=contact, heel=heel, up=up, state=state,
                            lengths=lengths, hipOffset=positions[chain[0]]-translation,
                            pole=positions[chain[1]].copy(), footAngle=angle,
                            requestedHeelRise=requested_rise, heelRiseResidual=heel_residual)
    # Project the requested root into each leg's fixed-length reach. The soft
    # preference for normal motion remains continuous at the outer limit.
    for iteration in range(max_iterations):
        maximum = 0.
        for leg in active.values():
            center = leg['target']-leg['hipOffset']
            delta = translation-center
            distance = float(np.linalg.norm(delta))
            low, high = abs(leg['lengths'][0]-leg['lengths'][1]), sum(leg['lengths'])
            clipped = float(np.clip(distance, low, high))
            maximum = max(maximum, abs(distance-clipped))
            if distance > high + 1e-10:
                translation = center + _project_outer_reach(delta, distance, high, leg['up'])
            elif distance < low - 1e-10:
                direction = delta/distance if distance > 1e-12 else leg['up']
                translation = center+direction*low
        if maximum <= 1e-9:
            break
    positions, world = forward_kinematics(rig, local, root_translation=translation)
    evidence = []
    for side, leg in active.items():
        hip, knee, ankle, _ = leg['chain']
        elbow, end, reached = two_bone_ik(positions[hip], leg['target'], *leg['lengths'], leg['pole'])
        for joint, child, target in ((hip, knee, elbow), (knee, ankle, end)):
            desired = rotation_between(positions[child]-positions[joint], target-positions[joint])@world[joint]
            parent = parents[joint]
            local[joint] = desired if parent < 0 else world[parent].T@desired
            positions, world = forward_kinematics(rig, local, root_translation=translation)
        local[ankle] = world[parents[ankle]].T@leg['foot']
        positions, world = forward_kinematics(rig, local, root_translation=translation)
        point = positions[ankle]+world[ankle]@(leg['contact']-rig['joint_rest'][ankle])
        heel = positions[ankle]+world[ankle]@(leg['heel']-rig['joint_rest'][ankle])
        evidence.append(dict(side=side, state=leg['state'], anchor=leg['anchor'].tolist(),
            contact=point.tolist(), heel=heel.tolist(), footAngleRadians=leg['footAngle'],
            requestedHeelRise=leg['requestedHeelRise'], heelRiseResidual=leg['heelRiseResidual'],
            ankleTargetReachable=reached, ankleResidual=float(np.linalg.norm(positions[ankle]-leg['target'])),
            anchorResidual=float(np.linalg.norm(point-leg['anchor']))))
    children = np.flatnonzero(parents >= 0)
    errors = np.abs(np.linalg.norm(positions[children]-positions[parents[children]], axis=1)
                    -np.linalg.norm(np.asarray(rig['joint_offsets'])[children], axis=1))
    support_passed = not unresolved and all(row['anchorResidual'] <= 1e-7 and abs(row['heelRiseResidual']) <= 1e-7
                                            for row in evidence)
    return dict(local_rotations=local, root_translation=translation, joint_positions=positions,
                joint_rotations=world, evidence=dict(
                    supportAnchorsPassed=support_passed, requestedRoot=original_root.tolist(),
                    conditionedRoot=translation.tolist(), rootCorrection=(translation-original_root).tolist(),
                    iterations=iteration+1, feet=evidence, bypassedSides=bypassed,
                    unresolvedRequests=unresolved, maximumBoneLengthError=float(errors.max()) if len(errors) else 0.,
                    meshSoleContactPassed=False, collisionPassed=False, nativePassed=False, installed=False))


def solve_body_support(mesh, rig, local_rotations, root_translation, requests, specification, *,
                       max_iterations=32, tolerance=1e-4, initial_parameters=None, floor_tolerance=None):
    """Solve registered head/torso support and real mesh ground inequalities.

    specification has ground:{point,up}, anchors:{anchorId:{face,barycentric}},
    regions:{name:{owners:[ids]}}, and controls:[{joint,axis,limits:[lo,hi]}].
    Controls are source-rig local rotation increments; no vertices or world
    markers are moved independently. Only one root translation DOF, along the
    ground normal, is allowed, jointly with the registered articulation DOFs.
    Infeasible hair/cloth geometry remains an explicit residual. Establish and
    release requests carry supportProgress [0,1] (rest anchor gap to contact)
    or targetGroundDistance in source units. initial_parameters resumes the
    previous frame's root-normal/control vector with the same control order.
    floor_tolerance can be stricter than the registered anchor gap tolerance
    when composing with a strict ground barrier; it defaults to tolerance.
    Optional groundContactEnvelopes register integer mesh vertex IDs and a
    finite nonnegative target for the minimum ground distance in each domain.
    """
    floor_tolerance = tolerance if floor_tolerance is None else float(floor_tolerance)
    if not np.isfinite(floor_tolerance) or floor_tolerance <= 0.:
        raise ValueError('Body floor tolerance must be finite and positive')
    base = np.asarray(local_rotations, float).copy()
    original_root = np.asarray(root_translation, float).copy()
    forward_kinematics(rig, base, root_translation=original_root)
    point = np.asarray(specification['ground']['point'], float)
    up = np.asarray(specification['ground']['up'], float)
    if (point.shape != (3,) or up.shape != (3,) or not np.isfinite(point).all()
            or not np.isfinite(up).all() or np.linalg.norm(up) <= 1e-12
            or not isinstance(max_iterations, int) or max_iterations < 1 or tolerance <= 0):
        raise ValueError('Finite ground point/normal and positive iteration/tolerance required')
    up = up/np.linalg.norm(up)
    names = list(rig['joint_names'])
    controls = []
    for control in specification['controls']:
        axis = np.asarray(control['axis'], float)
        limits = np.asarray(control['limits'], float)
        if (axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) <= 1e-12
                or limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] > 0 or limits[1] < 0):
            raise ValueError('Body controls require finite axes and bounds containing the authored pose')
        controls.append((names.index(control['joint']), axis/np.linalg.norm(axis), limits))
    separations = []
    for item in specification.get('jointSeparations', []):
        axis = np.asarray(item['axis'], float)
        minimum = float(item['minimumDistance'])
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) <= 1e-12 or not np.isfinite(minimum) or minimum < 0.:
            raise ValueError('Joint separation requires a finite nonzero frame axis and nonnegative source distance')
        separations.append((names.index(item['left']), names.index(item['right']), names.index(item['frameJoint']), axis/np.linalg.norm(axis), minimum))
    support = []
    unresolved = []
    for request in requests:
        if request['state'] not in ('establish', 'hold', 'release'):
            raise ValueError('Unknown body support phase')
        if request['constraintKind'] == 'support':
            # Establish/release target an explicit registered-anchor path.
            # Hold is the same path with zero distance; no phase is discarded.
            if request['state'] != 'hold' and 'targetGroundDistance' not in request and 'supportProgress' not in request:
                unresolved.append(request['anchorId']+':phase-path-not-supplied')
                continue
            anchor = specification['anchors'].get(request['anchorId'])
            if anchor is None:
                unresolved.append(request['anchorId'])
                continue
            face, bary = anchor['face'], np.asarray(anchor['barycentric'], float)
            if (not isinstance(face, int) or face < 0 or face >= len(mesh['triangles'])
                    or bary.shape != (3,) or not np.isfinite(bary).all() or np.any(bary < 0)
                    or abs(bary.sum()-1.) > 1e-9):
                raise ValueError('Body anchor requires actual triangle barycentric coordinates')
            if 'supportProgress' in request:
                progress = float(request['supportProgress'])
                if not np.isfinite(progress) or not 0. <= progress <= 1.:
                    raise ValueError('Body support progress must be between zero and one')
                rest_anchor = np.sum(mesh['positions'][mesh['triangles'][face]]*bary[:, None], axis=0)
                target = max(0., float((rest_anchor-point)@up))*(1.-progress)
            else:
                target = float(request.get('targetGroundDistance', 0.))
            if not np.isfinite(target) or target < 0.:
                raise ValueError('Body support path distance must be finite and nonnegative')
            support.append((request['anchorId'], mesh['triangles'][face], bary, target, request['state']))
        elif request['constraintKind'] == 'nonpenetration':
            if request['region'] not in specification['regions']:
                unresolved.append(request['anchorId'])
        else:
            raise ValueError('Unknown body constraint kind')
    regions = {name: np.flatnonzero(np.isin(mesh['vertex_owners'], item['owners']))
               for name, item in specification['regions'].items()}
    if any(len(ids) == 0 for ids in regions.values()):
        raise ValueError('Registered body region has no actual mesh vertices')
    floor_owners = specification.get('floorOwners', np.unique(mesh['vertex_owners']).tolist())
    floor_ids = np.union1d(np.flatnonzero(np.isin(mesh['vertex_owners'], floor_owners)), np.asarray(specification.get('floorVertexIds', []), int))
    if np.any(floor_ids < 0) or np.any(floor_ids >= len(mesh['positions'])):
        raise ValueError('Registered rigid floor vertex is outside the actual mesh')
    if not len(floor_ids):
        raise ValueError('Body floor domain requires actual mesh owners')
    deferred_ids = np.setdiff1d(np.arange(len(mesh['positions'])), floor_ids)
    envelopes = []
    for contact in specification.get('groundContactEnvelopes', []):
        vertices = np.asarray(contact['vertexIds'])
        if (vertices.ndim != 1 or vertices.dtype.kind not in 'iu' or not len(vertices)
                or vertices.min() < 0 or vertices.max() >= len(mesh['positions'])):
            raise ValueError('Ground contact envelope requires nonempty integer source vertex IDs in the mesh')
        target = float(contact.get('targetGroundDistance', 0.))
        if not np.isfinite(target) or target < 0.:
            raise ValueError('Ground contact envelope target must be finite and nonnegative')
        envelopes.append((contact['anchorId'], vertices.astype(np.intp, copy=False), target))
    solve_regions = {name: np.intersect1d(ids, floor_ids) for name, ids in regions.items()}
    solve_regions = {name: ids for name, ids in solve_regions.items() if len(ids)}
    anchor_ids = np.concatenate([item[1] for item in support]) if support else np.empty(0, int)
    solve_vertex_ids = np.union1d(floor_ids, anchor_ids)
    if envelopes:
        solve_vertex_ids = np.union1d(solve_vertex_ids, np.concatenate([item[1] for item in envelopes]))
    lower = np.array([specification.get('rootNormalLimits', [-200., 200.])[0]]+[c[2][0] for c in controls])
    upper = np.array([specification.get('rootNormalLimits', [-200., 200.])[1]]+[c[2][1] for c in controls])
    value = np.zeros(len(controls)+1) if initial_parameters is None else np.asarray(initial_parameters, float).copy()
    if value.shape != lower.shape or not np.isfinite(value).all():
        raise ValueError('Body continuation requires root-normal and registered control parameters')
    value = np.clip(value, lower, upper)
    features = specification.get('collisionFeatureConstraints', [])
    feature_ids = np.array([item['vertices'] for item in features], int).reshape(-1, 5)
    if feature_ids.size and (feature_ids.min() < 0 or feature_ids.max() >= len(mesh['positions'])):
        raise ValueError('Collision feature references an actual mesh vertex outside the model')

    def pose(parameters, ids=None):
        local = base.copy()
        for parameter, (joint, axis, _) in zip(parameters[1:], controls):
            local[joint] = _axis_rotation(axis, parameter)@local[joint]
        root = original_root+up*parameters[0]
        positions, rotations = forward_kinematics(rig, local, root_translation=root)
        if ids is None:
            vertices = skin_positions(mesh, rig, positions, rotations)
        else:
            subset = dict(rig, skin_joints=rig['skin_joints'][ids], skin_weights=rig['skin_weights'][ids])
            vertices = skin_positions(dict(positions=mesh['positions'][ids]), subset, positions, rotations)
        return local, root, positions, rotations, vertices

    def measurements(vertices):
        signed = (vertices-point)@up
        gaps = np.array([float((np.sum(vertices[ids]*bary[:, None], axis=0)-point)@up)
                         for _, ids, bary, _, _ in support])
        return signed, gaps

    anchor_band = tolerance-floor_tolerance if floor_tolerance < tolerance else 0.

    def separation_gaps(current):
        positions, rotations = current[2], current[3]
        return np.array([float((positions[right]-positions[left])@(rotations[frame]@axis))-minimum
                         for left, right, frame, axis, minimum in separations])

    def collision_feature_gaps(parameters):
        if not features:
            return np.empty(0)
        world = pose(parameters, feature_ids.ravel())[4].reshape(-1, 5, 3)
        normals = np.cross(world[:, 3]-world[:, 2], world[:, 4]-world[:, 2])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        edge_t = np.array([item['edgeT'] for item in features])
        edge_points = world[:, 0]*(1.-edge_t[:, None])+world[:, 1]*edge_t[:, None]
        distance = np.sum((edge_points-world[:, 2])*normals, axis=1)
        return distance*np.array([item['orientation'] for item in features])-np.array([item['minimumDistance'] for item in features])

    def merit(parameters):
        # Deferred hair/cloth does not participate in this rigid solve. Skin
        # the exact registered rigid vertices during optimization, then skin
        # the entire original mesh once for the final combined gate report.
        current = pose(parameters, solve_vertex_ids)
        signed = np.full(len(mesh['positions']), np.inf)
        signed[solve_vertex_ids] = (current[4]-point)@up
        gaps = np.array([float(np.sum(signed[ids]*bary)) for _, ids, bary, _, _ in support])
        # Worst actual vertices are reselected after every accepted update;
        # support equalities cannot be hidden by lifting the root alone.
        region_worst = np.array([min(0., float(signed[ids].min())) for ids in solve_regions.values()])
        targets = np.array([item[3] for item in support])
        envelope_error = np.array([float(signed[ids].min())-target for _, ids, target in envelopes])
        anchor_error = np.r_[gaps-targets, envelope_error]
        anchor_error = np.sign(anchor_error)*np.maximum(np.abs(anchor_error)-anchor_band, 0.)
        residual = np.r_[anchor_error*2., region_worst*2., min(0., float(signed[floor_ids].min()))*2., np.minimum(separation_gaps(current), 0.)*2., np.minimum(collision_feature_gaps(parameters), 0.)*2.]
        return float(residual@residual), current, signed, gaps

    history = []
    cost, current, signed, gaps = merit(value)
    for iteration in range(max_iterations):
        penetration = max(0., -float(signed[floor_ids].min()))
        envelope_error = np.array([float(signed[ids].min())-target for _, ids, target in envelopes])
        if len(gaps) and np.max(np.abs(gaps-np.array([item[3] for item in support]))) <= tolerance and np.all(np.abs(envelope_error) <= tolerance) and penetration <= floor_tolerance and np.all(separation_gaps(current) >= -tolerance) and np.all(collision_feature_gaps(value) >= -tolerance) and not unresolved:
            break
        selected = []
        for ids in solve_regions.values():
            selected.append(int(ids[np.argmin(signed[ids])]))
        # Whole-model floor checks include arms/legs and unnamed attachments.
        selected.append(int(floor_ids[np.argmin(signed[floor_ids])]))
        if specification.get('allPenetratingFloorConstraints', False):
            # Simultaneously constrain the actual penetrating contact patch.
            # A single worst vertex can alternate across the scalp support
            # cone and stall while the full-mesh merit sees the other side.
            selected.extend(floor_ids[signed[floor_ids] < 0.].tolist())
            selected = np.unique(np.asarray(selected, int))
        else:
            selected = np.asarray(selected, int)
        contact_vertices = np.array([vertices[np.argmin(signed[vertices])] for _, vertices, _ in envelopes], int)
        ids = np.r_[anchor_ids, contact_vertices, selected]
        def residual(parameters, *, raw=False):
            current_pose = pose(parameters, ids)
            vertices = current_pose[4]
            result = []
            offset = 0
            for _, _, bary, target, _ in support:
                error = float((np.sum(vertices[offset:offset+3]*bary[:,None],axis=0)-point)@up)-target
                result.append(error)
                offset += 3
            for _, _, target in envelopes:
                result.append(float((vertices[offset]-point)@up)-target)
                offset += 1
            result.extend(((vertices[offset:]-point)@up).tolist())
            result.extend(separation_gaps(current_pose).tolist())
            result.extend(collision_feature_gaps(parameters).tolist())
            result = np.asarray(result)
            if raw:
                return result
            count = len(support)+len(envelopes)
            result[:count] = np.sign(result[:count])*np.maximum(np.abs(result[:count])-anchor_band, 0.)
            result[count:] = np.minimum(result[count:], 0.)
            return result*2.
        raw0 = residual(value, raw=True)
        equality_count = len(support)+len(envelopes)
        active_constraints = np.r_[np.abs(raw0[:equality_count]) > anchor_band, raw0[equality_count:] < 0.]
        residual0 = residual(value)
        jacobian = np.empty((len(residual0), len(value)))
        for column in range(len(value)):
            shifted = value.copy(); shifted[column] += 1e-6
            # Differentiate the actual smooth FK distances, then apply the
            # current active hinge. Differencing the clipped residual itself
            # loses the contact gradient when a 1e-6 rad probe crosses the floor.
            jacobian[:,column] = 2.*active_constraints*(residual(shifted, raw=True)-raw0)/1e-6
        # Source-pixel root motion and radians have different units. Scale the
        # root column before damping, otherwise the old solve effectively froze
        # root height while allowing large articulation changes.
        scales = np.r_[max(1., float(np.ptp(mesh['positions'][:, 1]))), np.ones(len(controls))]
        scaled_jacobian = jacobian*scales
        damping = .01
        normal = scaled_jacobian.T@scaled_jacobian+damping*np.eye(len(value))
        gradient = scaled_jacobian.T@residual0
        if specification.get('activeControlBounds', False):
            blocked = ((value <= lower+1e-9) & (gradient > 0.)) | ((value >= upper-1e-9) & (gradient < 0.))
            free = np.flatnonzero(~blocked)
            step = np.zeros(len(value))
            step[free] = np.linalg.solve(normal[np.ix_(free, free)], -gradient[free])
        else:
            step = np.linalg.solve(normal, -gradient)
        delta = step*scales
        if len(controls):
            delta *= min(1., .2/max(1e-12, float(np.max(np.abs(delta[1:])))))
        accepted = False
        for scale in (2.**(-i) for i in range(24)):
            trial = np.clip(value+delta*scale, lower, upper)
            trial_cost, trial_pose, trial_signed, trial_gaps = merit(trial)
            if trial_cost < cost*(1.-1e-12):
                value, cost, current, signed, gaps = trial, trial_cost, trial_pose, trial_signed, trial_gaps
                accepted = True
                break
        if not accepted:
            # A newly active floor vertex can invalidate the Gauss-Newton
            # direction. Use the same measured residual's descent direction.
            gradient = scaled_jacobian.T@residual0
            gradient[((value <= lower+1e-9) & (gradient > 0.)) | ((value >= upper-1e-9) & (gradient < 0.))] = 0.
            gradient /= max(1., float(np.linalg.norm(gradient)))
            for scale in (.1*2.**(-i) for i in range(28)):
                trial = np.clip(value-gradient*scales*scale, lower, upper)
                trial_cost, trial_pose, trial_signed, trial_gaps = merit(trial)
                if trial_cost < cost*(1.-1e-12):
                    value, cost, current, signed, gaps = trial, trial_cost, trial_pose, trial_signed, trial_gaps
                    accepted = True
                    break
        if not accepted:
            # At a multi-vertex contact corner the active-set gradient can
            # point outside every adjacent feasible branch. Probe registered
            # DOFs directly and retain only a measured merit decrease.
            best = None
            for step_size in (.01, .002, .0004):
                for column in range(len(value)):
                    for direction in (-1., 1.):
                        trial = value.copy()
                        trial[column] = np.clip(trial[column]+direction*scales[column]*step_size, lower[column], upper[column])
                        measured = merit(trial)
                        if measured[0] < cost*(1.-1e-12) and (best is None or measured[0] < best[1][0]):
                            best = (trial, measured)
                if best is not None:
                    value = best[0]
                    cost, current, signed, gaps = best[1]
                    accepted = True
                    break
        history.append(dict(iteration=iteration+1, cost=cost, accepted=accepted,
                            maximumSupportGap=float(np.max(np.abs(gaps))) if len(gaps) else None,
                            maximumPathResidual=float(np.max(np.abs(gaps-np.array([item[3] for item in support])))) if len(gaps) else None,
                            rigidBodyMaximumGroundPenetration=max(0., -float(signed[floor_ids].min()))))
        if not accepted:
            break
    local, root, positions, rotations, _ = current
    vertices = skin_positions(mesh, rig, positions, rotations)
    signed, gaps = measurements(vertices)
    parents = np.asarray(rig['joint_parents'])
    children = np.flatnonzero(parents >= 0)
    bone_error = np.max(np.abs(np.linalg.norm(positions[children]-positions[parents[children]],axis=1)
                               -np.linalg.norm(np.asarray(rig['joint_offsets'])[children],axis=1)))
    region_report = {name: dict(minimumGroundDistance=float(signed[ids].min()),
        maximumGroundPenetration=max(0., -float(signed[ids].min())),
        belowGroundVertices=int(np.sum(signed[ids] < -tolerance)),
        worstVertex=int(ids[np.argmin(signed[ids])])) for name, ids in regions.items()}
    separation_distances = separation_gaps(current)
    feature_distances = collision_feature_gaps(value)
    envelope_report = []
    for name, ids, target in envelopes:
        distances = signed[ids]
        vertex = ids[np.argmin(distances)]
        gap = float(signed[vertex])
        path_residual = gap-target
        contact = (target <= tolerance and -floor_tolerance <= gap <= tolerance
                   and abs(path_residual) <= tolerance)
        envelope_report.append(dict(
            anchorId=name, state='rolling-source-envelope', signedGroundGap=gap,
            targetGroundDistance=target, pathResidual=path_residual,
            registeredVertex=int(vertex), sourceRest=mesh['positions'][vertex].tolist(),
            worldPosition=vertices[vertex].tolist(),
            contactVertexIds=ids[(distances >= -floor_tolerance) & (distances <= tolerance)].tolist(),
            penetratingVertexIds=ids[distances < -floor_tolerance].tolist(),
            isSupportContact=contact, fixedRegisteredDomain=True))
    anchors_passed = bool(len(support) and not unresolved and np.max(np.abs(gaps-np.array([item[3] for item in support]))) <= tolerance)
    floor_passed = bool(signed[floor_ids].min() >= -floor_tolerance)
    separation_passed = bool(np.all(separation_distances >= -tolerance))
    features_passed = bool(np.all(feature_distances >= -tolerance))
    envelopes_passed = all(abs(item['pathResidual']) <= tolerance for item in envelope_report)
    passed = anchors_passed and floor_passed and separation_passed and features_passed and envelopes_passed
    return dict(local_rotations=local, root_translation=root, joint_positions=positions,
        joint_rotations=rotations, positions=vertices, evidence=dict(
            bodySupportPassed=passed and all(item[3] <= tolerance for item in support)
            and all(item['isSupportContact'] for item in envelope_report),
            bodySupportPathPassed=passed, anchorTolerance=float(tolerance), rigidFloorTolerance=float(floor_tolerance), solverAnchorBand=float(anchor_band), bodySupportScope='registered anchors and explicit rigid floor owners',
            registeredAnchorPathPassed=anchors_passed, rigidFloorPassed=floor_passed,
            jointSeparationsPassed=separation_passed, collisionFeatureConstraintsPassed=features_passed,
            groundContactEnvelopesPassed=envelopes_passed,
            floorOwners=[int(owner) for owner in floor_owners], rigidFloorVertexCount=int(len(floor_ids)),
            deferredGroundOwners=[int(owner) for owner in np.unique(mesh['vertex_owners'][deferred_ids])],
            deferredCollisionPassed=False if len(deferred_ids) else None,
            rigidBodyMaximumGroundPenetration=max(0., -float(signed[floor_ids].min())),
            fullMeshGroundPassed=bool(signed.min() >= -tolerance), unresolvedRequests=unresolved,
            anchors=[dict(anchorId=anchor[0], state=anchor[4], signedGroundGap=float(gap),
                          targetGroundDistance=anchor[3], pathResidual=float(gap-anchor[3])) for anchor, gap in zip(support,gaps)]+envelope_report,
            regions=region_report, maximumGroundPenetration=max(0.,-float(signed.min())),
            jointSeparations=[dict(left=names[left], right=names[right], minimumDistance=minimum, signedMargin=float(gap)) for (left, right, _, _, minimum), gap in zip(separations, separation_distances)],
            collisionFeatureConstraints=[dict(vertices=item['vertices'], edgeT=item['edgeT'], minimumDistance=item['minimumDistance'], signedMargin=float(gap)) for item, gap in zip(features, feature_distances)],
            belowGroundVertices=int(np.sum(signed < -tolerance)),
            maximumBoneLengthError=float(bone_error), rootNormalCorrection=float(value[0]),
            localControlAngles=value[1:].tolist(), continuationParameters=value.tolist(), history=history,
            sourceSupportNormalMeasured=False, collisionPassed=False, fullActionPassed=False,
            nativePassed=False, installed=False))
