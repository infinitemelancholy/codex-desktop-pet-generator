"""Sparse, source-owned facial mesh morphs from explicit normalized features."""
import numpy as np


def build_facial_binding(mesh, features, image_size, rgba, gaze_features=(), *,
                         front_source_index=0, front_faces=None):
    """Bind the frozen front chart, preserving split material vertex identity.

    The front source coordinates drive geometry; gaze shader coordinates use
    the material atlas. Their distinction matters for registered-view meshes.
    Returned chart arrays are for the compiler, not a rewritten source asset.
    """
    size = np.asarray(image_size, dtype=float)
    source = np.asarray(mesh['source_uv'], dtype=float)
    chart = dict(mesh, featureUV=(source+.5)/size)
    if front_faces is None:
        front_faces = (np.asarray(mesh['face_source_index']) == front_source_index
                       if 'face_source_index' in mesh else np.ones(len(mesh['triangles']), dtype=bool))
    chart['feature_front_faces'] = front_faces
    morphs = build_expression_morphs(chart, features, image_size)
    eyes = build_gaze_eyes(chart, gaze_features, image_size, rgba)
    materials = features.get('materials', {})
    bound_materials = {}
    if eyes or materials:
        indices = np.unique(np.asarray(mesh['triangles'])[chart['feature_front_faces']])
        front = chart['featureUV'][indices]
        atlas = np.asarray(mesh['uv'], dtype=float)[indices]
        transform = np.linalg.lstsq(np.c_[front, np.ones(len(front))], atlas, rcond=None)[0]
        residual = np.max(np.abs(np.c_[front, np.ones(len(front))]@transform-atlas))
        if residual > 1e-7 or np.max(np.abs(transform[[0, 1], [1, 0]])) > 1e-7 or np.any(np.diag(transform[:2]) <= 0):
            raise ValueError('Gaze requires an axis-aligned, non-mirrored front material chart')
        scale, offset = np.diag(transform[:2]), transform[2]
        for eye in eyes:
            for key in ('opening', 'irisCenter'):
                eye[key] = (np.asarray(eye[key])*scale+offset).tolist()
            for key in ('irisRadii', 'travel'):
                eye[key] = (np.asarray(eye[key])*scale).tolist()
            eye['coordinateSpace'] = 'material-atlas-normalized'
            eye['frontChartToAtlas'] = {'scale': scale.tolist(), 'offset': offset.tolist()}
        for name, material in materials.items():
            if name not in ('blush', 'mouthOpen', 'eyelidClose'):
                raise ValueError('Unsupported explicit face material channel: '+name)
            item = dict(material)
            if name == 'eyelidClose':
                owner = item.get('ownerId')
                if type(owner) is not int or owner <= 0:
                    raise ValueError('Eyelid material requires a positive ownerId')
                mode = item.get('renderMode')
                if 'renderMode' in item and mode not in ('source-compression-v1', 'painted-closure-v1'):
                    raise ValueError('Unsupported explicit eyelid rendering mode')
                if mode == 'painted-closure-v1':
                    regions, samples, texture = item.get('regions'), item.get('samples'), item.get('textureURL')
                    if (not isinstance(regions, list) or len(regions) != 1
                            or not isinstance(regions[0], list) or len(regions[0]) != 4
                            or not all(type(value) in (int, float) and 0 <= value <= 1 for value in regions[0])
                            or regions[0][0] >= regions[0][2] or regions[0][1] >= regions[0][3]
                            or type(samples) is not int or samples < 2 or not isinstance(texture, str) or not texture):
                        raise ValueError('Painted eyelids require one normalized source region and a texture with at least two samples')
                else:
                    color = item.get('skinColor')
                    if (not isinstance(color, list) or len(color) != 3
                            or not all(type(value) in (int, float) and 0 <= value <= 1 for value in color)):
                        raise ValueError('Eyelid material requires three normalized skinColor components')
                    if mode == 'source-compression-v1' and not eyes:
                        raise ValueError('Source-compression eyelids require registered gaze eyes')
            item['regions'] = [(np.asarray(region).reshape(2, 2)*scale+offset).ravel().tolist()
                               for region in item['regions']]
            if name == 'mouthOpen':
                item['skinOffset'] = (np.asarray(item['skinOffset'])*scale).tolist()
            item['coordinateSpace'] = 'material-atlas-normalized'
            bound_materials[name] = item
        morphs['unboundExpressions'] = [name for name in morphs['unboundExpressions'] if name not in ('eyeYaw', 'eyePitch')]
    if not eyes:
        morphs['unboundExpressions'] = list(dict.fromkeys(morphs['unboundExpressions']+['eyeYaw', 'eyePitch']))
    morphs['unboundExpressions'] = [name for name in morphs['unboundExpressions'] if name not in bound_materials]
    if 'mouthOpen' in bound_materials:
        morphs['mouthInterior'] = bound_materials['mouthOpen'].get('sourceKind', 'explicit-local-mouth-material')
    if bound_materials.get('eyelidClose', {}).get('renderMode') in ('source-compression-v1', 'painted-closure-v1'):
        # Material closure preserves the underlying source triangles.
        morphs['channels']['blink'] = {'indices': [], 'deltas': []}
        morphs['aliases']['eyelid'] = 'blink'
        morphs['unboundExpressions'] = [name for name in morphs['unboundExpressions']
                                        if name not in ('blink', 'eyelid')]
    return {'expressionMorphs': morphs, 'gazeEyes': eyes,
            'expressionMaterials': bound_materials,
            'featureUV': chart['featureUV'], 'feature_front_faces': chart['feature_front_faces']}


def _unbound_morphs(vertex_count, reason):
    names = ['blink', 'eyelid', 'browSad', 'browAngry', 'browFocus', 'smile',
             'mouthOpen', 'eyeYaw', 'eyePitch', 'eyesWide', 'cheekPuff', 'blush']
    return {'vertexCount': vertex_count, 'channels': {}, 'aliases': {},
            'unboundExpressions': names, 'unboundReasons': {name: reason for name in names},
            'sourceUVImmutable': True, 'mouthInterior': 'unknown-unsupplied',
            'semanticDomainsRequired': True, 'outsideDomainsFixed': True,
            'facialBindingReady': False, 'facialVisualPassed': False}


def build_gaze_eyes(mesh, features, image_size, rgba):
    """Bind explicit visible eye apertures and same-source iris/white samples.

    White revealed behind a displaced iris is explicitly inferred from the
    supplied sclera samples. No hidden eyeball/back texture is claimed.
    """
    if not features:
        return []
    size = np.asarray(image_size, dtype=float)
    pixels = np.asarray(rgba)
    if pixels.shape != (int(size[1]), int(size[0]), 4) or pixels.dtype != np.uint8:
        raise ValueError('Source-sized uint8 RGBA required for gaze')
    result = []
    owners = np.asarray(mesh.get('vertex_owners', []))
    if owners.shape != (len(mesh['positions']),):
        raise ValueError('Explicit semantic vertex owners required for gaze')
    for feature in features:
        opening = np.asarray(feature['opening'], dtype=float)
        center = np.asarray(feature['irisCenter'], dtype=float)
        radii = np.asarray(feature['irisRadii'], dtype=float)
        travel = np.asarray(feature['travel'], dtype=float)
        samples = np.asarray(feature['whiteSamples'], dtype=float)
        owner = feature['ownerId']
        # Four 32-point eyes fit alongside the remaining WebGL 2 fragment uniforms.
        if (opening.ndim != 2 or opening.shape[1] != 2 or not 3 <= len(opening) <= 32
                or center.shape != (2,) or radii.shape != (2,) or travel.shape != (2,)
                or samples.ndim != 2 or samples.shape[1] != 2 or not len(samples)
                or type(owner) is not int or owner <= 0
                or not np.isfinite(np.r_[opening.ravel(), center, radii, travel, samples.ravel()]).all()
                or np.any(opening < 0) or np.any(opening > 1) or np.any(center < 0) or np.any(center > 1)
                or np.any(radii <= 0) or np.any(travel < 0) or np.any(travel > radii*.5)
                or np.any(samples < 0) or np.any(samples >= 1)):
            raise ValueError('Invalid explicit gaze feature')
        if not np.any(owners == owner):
            raise ValueError('Gaze face owner has no registered vertices')
        xy = np.floor(samples*size).astype(int)
        observed = pixels[xy[:, 1], xy[:, 0]]
        if np.any(observed[:, 3] < 250):
            raise ValueError('Sclera references must be near-opaque observed source pixels')
        result.append({'opening': opening.tolist(), 'irisCenter': center.tolist(), 'irisRadii': radii.tolist(),
                       'travel': travel.tolist(), 'ownerId': owner,
                       'whiteRGBA': np.mean(observed, axis=0).tolist(), 'whiteSamples': samples.tolist(),
                       'revealedWhiteKind': 'inferred-from-observed-same-source-sclera',
                       'gazeVisualPassed': False})
    if len(result) > 4:
        raise ValueError('At most four explicit eye apertures supported')
    return result


def build_expression_morphs(mesh, features, image_size):
    """Bind visible eye/brow/closed-mouth regions without supplying mouth interior.

    Feature groups eyes/brows/mouth are lists of {region:[x0,y0,x1,y1],
    center:[x,y], ownerIds:[...]}. A group may instead contain regions plus
    shared ownerIds/semanticMask/fixedBoundary. Masks are per-vertex booleans
    or source-sized boolean rasters. All coordinates are normalized. Optional
    innerFraction sets the full-strength horizontal plateau (default .7).
    A nonempty declaration requires mesh.featureUV (normalized front chart)
    or source_uv (front pixels), plus feature_front_faces (explicit booleans).
    Atlas UVs never establish facial ownership. Shared side vertices stay fixed.
    Rest positions, topology, UV and texture are never rewritten.
    """
    positions = np.asarray(mesh['positions'], dtype=float)
    triangles = np.asarray(mesh['triangles'], dtype=int)
    size = np.asarray(image_size, dtype=float)
    if (positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all()
            or size.shape != (2,) or np.any(size <= 0)):
        raise ValueError('Finite source positions and positive image_size required')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or np.any(triangles < 0) or np.any(triangles >= len(positions)):
        raise ValueError('Triangle indices must reference rest positions')
    declared = [features.get(name, []) for name in ('eyes', 'brows', 'mouth', 'cheeks')]
    if not any(bool(value.get('regions', [])) if isinstance(value, dict) else bool(value) for value in declared):
        return _unbound_morphs(len(positions), 'no-visible-facial-feature-declaration')
    owners = np.asarray(mesh.get('vertex_owners', []))
    if 'featureUV' in mesh:
        source = np.asarray(mesh['featureUV'], dtype=float)*size-.5
    elif 'source_uv' in mesh:
        source = np.asarray(mesh['source_uv'], dtype=float)
    else:
        return _unbound_morphs(len(positions), 'front-feature-chart-required; atlas-uv-is-not-a-feature-chart')
    if source.shape != (len(positions), 2):
        raise ValueError('Source UV must match rest vertex count')
    a, b, c = positions[triangles].transpose(1, 0, 2)
    base_area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    if 'feature_front_faces' in mesh:
        front_faces = np.asarray(mesh['feature_front_faces'])
        if front_faces.dtype != bool or front_faces.shape != (len(triangles),):
            return _unbound_morphs(len(positions), 'feature_front_faces-must-be-an-explicit-per-face-boolean-chart')
        front_faces = front_faces & (np.abs(base_area) > 1e-12)
    else:
        return _unbound_morphs(len(positions), 'explicit-visible-feature_front_faces-required')
    front_vertices = np.zeros(len(positions), dtype=bool)
    front_vertices[triangles[front_faces].ravel()] = True
    # Shared front/side attachment vertices stay fixed; a facial morph must
    # not modify a side chart whose projection cannot establish its safety.
    front_vertices[triangles[~front_faces].ravel()] = False
    physical_ids = np.asarray(mesh.get('shared_grid_ids', np.arange(len(positions))))
    if physical_ids.shape != (len(positions),) or not np.issubdtype(physical_ids.dtype, np.integer):
        return _unbound_morphs(len(positions), 'shared-binding-vertex-identity-required-for-split-chart')
    _, binding_ids = np.unique(physical_ids, return_inverse=True)
    binding_count = int(binding_ids.max())+1
    side_binding = np.zeros(binding_count, dtype=bool)
    side_binding[binding_ids[triangles[~front_faces].ravel()]] = True
    front_vertices &= ~side_binding[binding_ids]
    if np.any(~np.isfinite(source[front_vertices])):
        return _unbound_morphs(len(positions), 'visible-front-feature-chart-has-nonfinite-coordinates')
    source = np.where(np.isfinite(source), source, -1000.)
    sample = np.clip(np.floor(source+.5).astype(int), [0, 0], size.astype(int)-1)
    semantic_boundary = np.zeros(len(positions), dtype=bool)
    if owners.shape == (len(positions),):
        # Front and back can project to identical source XY while belonging
        # to different physical surface points. Only actual shared binding
        # vertices establish a semantic seam.
        shared = binding_ids if 'shared_grid_ids' in mesh else np.unique(source, axis=0, return_inverse=True)[1]
        minimum = np.full(int(shared.max())+1, np.iinfo(np.int32).max)
        maximum = np.zeros(len(minimum), dtype=int)
        np.minimum.at(minimum, shared, owners)
        np.maximum.at(maximum, shared, owners)
        semantic_boundary = minimum[shared] != maximum[shared]
    def vertex_mask(value, label):
        mask = np.asarray(value)
        if mask.dtype != bool:
            raise ValueError(label+' must contain explicit booleans')
        if mask.shape == (len(positions),):
            return mask
        if mask.shape == (int(size[1]), int(size[0])):
            return mask[sample[:, 1], sample[:, 0]]
        raise ValueError(label+' must be per-vertex or source-sized')
    parsed = {}
    domains = {}
    for group in ('eyes', 'brows', 'mouth', 'cheeks'):
        parsed[group] = []
        domains[group] = np.zeros(len(positions), dtype=bool)
        supplied = features.get(group, [])
        defaults = supplied if isinstance(supplied, dict) else {}
        for region_feature in (defaults.get('regions', []) if defaults else supplied):
            feature = {**defaults, **region_feature}
            region = np.asarray(feature['region'], dtype=float)
            center = np.asarray(feature['center'], dtype=float)
            plateau = feature.get('innerFraction', .7)
            if (region.shape != (4,) or center.shape != (2,)
                    or not np.isfinite(np.r_[region, center, plateau]).all()
                    or np.any(region < 0) or np.any(region > 1)
                    or not region[0] < center[0] < region[2]
                    or not region[1] < center[1] < region[3]
                    or not 0 < plateau < 1):
                raise ValueError(f'Invalid normalized facial feature: {group}')
            lo, hi, middle = region[:2]*size-.5, region[2:]*size-.5, center*size-.5
            radius = np.minimum(middle-lo, hi-middle)
            local = (source-middle)/radius
            x, y = local[:, 0], local[:, 1]
            fade = np.clip((np.abs(x)-plateau)/(1-plateau), 0, 1)
            horizontal = 1-fade*fade*(3-2*fade)
            vertical = np.maximum(0, 1-y*y)
            weight = horizontal*vertical*(np.abs(y) < 1)
            allowed = (np.abs(x) < 1)&(np.abs(y) < 1)&~semantic_boundary&front_vertices
            owner_ids = feature.get('ownerIds')
            semantic = feature.get('semanticMask')
            if owner_ids is None and semantic is None:
                raise ValueError('Facial feature needs explicit ownerIds or semanticMask')
            if owner_ids is not None:
                if (not isinstance(owner_ids, list) or not owner_ids
                        or any(type(v) is not int or v <= 0 for v in owner_ids)
                        or owners.shape != (len(positions),)):
                    raise ValueError('Positive facial ownerIds and per-vertex semantic owners required')
                allowed &= np.isin(owners, owner_ids)
            if semantic is not None:
                allowed &= vertex_mask(semantic, group+' semanticMask')
            if 'fixedBoundary' in feature:
                allowed &= ~vertex_mask(feature['fixedBoundary'], group+' fixedBoundary')
            blocked_binding = np.zeros(binding_count, dtype=bool)
            np.logical_or.at(blocked_binding, binding_ids, ~allowed)
            allowed &= ~blocked_binding[binding_ids]
            weight *= allowed
            horizontal *= allowed
            domains[group] |= allowed
            parsed[group].append((x, y, radius, weight, horizontal))
    channels = {}
    if parsed['eyes']:
        delta = np.zeros_like(positions)
        wide = np.zeros_like(positions)
        for x, y, radius, weight, horizontal in parsed['eyes']:
            # Compress the actual eye interior; expand only its surrounding
            # skin band to meet the fixed boundary. Keep brow/hair outside.
            lid = np.clip((1-np.abs(y))/.4, 0, 1)*horizontal
            delta[:, 1] -= .985*y*radius[1]*lid
            # Enlarge the observed aperture using its own source pixels.
            # The surrounding fixed skin band bounds the deformation.
            wide[:, 1] += .16*y*radius[1]*lid
        channels['blink'] = delta
        channels['eyesWide'] = wide
    if parsed['brows']:
        brow_features = features['brows']['regions'] if isinstance(features['brows'], dict) else features['brows']
        for name, strength in (('browSad', -.3), ('browAngry', .3), ('browFocus', .14)):
            delta = np.zeros_like(positions)
            for i, (x, y, radius, weight, horizontal) in enumerate(parsed['brows']):
                mirror = 1 if brow_features[i]['center'][0] < .5 else -1
                delta[:, 1] += strength*radius[1]*weight*(1 if name == 'browFocus' else x*mirror)
            channels[name] = delta
    if parsed['mouth']:
        delta = np.zeros_like(positions)
        for x, y, radius, weight, horizontal in parsed['mouth']:
            delta[:, 1] -= .12*radius[1]*weight*x*x
        channels['smile'] = delta
    if parsed['cheeks']:
        delta = np.zeros_like(positions)
        cheek_features = features['cheeks']['regions'] if isinstance(features['cheeks'], dict) else features['cheeks']
        for i, (x, y, radius, weight, horizontal) in enumerate(parsed['cheeks']):
            outward = -1 if cheek_features[i]['center'][0] < .5 else 1
            delta[:, 0] += outward*.2*radius[0]*weight
            delta[:, 1] += .08*radius[1]*weight
        channels['cheekPuff'] = delta
    if not any(np.any(np.abs(delta) > 1e-12) for delta in channels.values()):
        return _unbound_morphs(len(positions), 'declared-feature-domain-has-no-visible-movable-front-interior')
    if 'blink' in channels and not np.any(np.abs(channels['blink']) > 1e-12):
        del channels['blink']
    for delta in channels.values():
        sums = np.zeros((binding_count, 3))
        np.add.at(sums, binding_ids, delta)
        average = sums/np.bincount(binding_ids)[:, None]
        if np.max(np.abs(delta-average[binding_ids])) > 1e-7:
            return _unbound_morphs(len(positions), 'split-front-feature-chart-does-not-preserve-shared-binding-vertices')
        delta[:] = average[binding_ids]
    if 'blink' in channels:
        # A sparse source triangulation can contain diagonal slivers crossing
        # the eyelid field. Project only their affected Y displacements onto
        # the real triangle-area constraints, instead of weakening every lid.
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix, eye, hstack, vstack
        delta = channels['blink']
        active = np.flatnonzero((np.abs(delta[:, 1]) > 1e-12)&domains['eyes'])
        active_binding, active_inverse = np.unique(binding_ids[active], return_inverse=True)
        variable_count = len(active_binding)
        columns_by_binding = np.full(binding_count, -1, dtype=int)
        columns_by_binding[active_binding] = np.arange(variable_count)
        remap = columns_by_binding[binding_ids]
        touched = np.flatnonzero(np.any(remap[triangles] >= 0, axis=1))
        face = triangles[touched]
        x = positions[face, 0]
        coefficients = np.c_[x[:, 2]-x[:, 1], x[:, 0]-x[:, 2], x[:, 1]-x[:, 0]]*np.sign(base_area[touched])[:, None]
        columns = remap[face]
        mask = columns >= 0
        rows = np.broadcast_to(np.arange(len(face))[:, None], columns.shape)
        matrix = coo_matrix((coefficients[mask], (rows[mask], columns[mask])), shape=(len(face), variable_count)).tocsr()
        unit = eye(variable_count, format='csr')
        target = np.bincount(active_inverse, weights=delta[active, 1])/np.bincount(active_inverse)
        constraints = vstack([hstack([-matrix, coo_matrix(matrix.shape)]),
                              hstack([unit, -unit]), hstack([-unit, -unit])], format='csr')
        bound = np.r_[.96*np.abs(base_area[touched]), target, -target]
        solved = linprog(np.r_[np.zeros(variable_count), np.ones(variable_count)], A_ub=constraints,
                         b_ub=bound, bounds=[(None, None)]*variable_count+[(0, None)]*variable_count, method='highs')
        if not solved.success:
            raise ValueError('Eyelid triangle-area projection failed: '+solved.message)
        delta[remap >= 0, 1] = solved.x[:variable_count][remap[remap >= 0]]
    # Coarse source triangles approximate the nonlinear lid map. Bound their
    # actual affine area for every combination of [0,1] channel weights.
    remaining = np.full(len(triangles), .98)
    channel_scales = {}
    for name, delta in channels.items():
        a, b, c = (positions+delta)[triangles].transpose(1, 0, 2)
        area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
        change = np.divide(area, base_area, out=np.ones_like(area), where=front_faces)-1
        negative = np.minimum(change, 0)
        constrained = negative < -1e-12
        channel_scale = min(1., float(np.min(np.maximum(remaining[constrained], 0)/-negative[constrained]))) if constrained.any() else 1.
        channel_scales[name] = channel_scale
        delta *= channel_scale
        remaining += negative*channel_scale
    if 'cheekPuff' in channels:
        # Cheeks add X as well as Y. Bound their cross terms with every
        # existing Y-only channel, so all [0,1] weight combinations stay safe.
        cheek = channels['cheekPuff']
        edge1, edge2 = positions[triangles[:, 1]]-positions[triangles[:, 0]], positions[triangles[:, 2]]-positions[triangles[:, 0]]
        c1, c2 = cheek[triangles[:, 1]]-cheek[triangles[:, 0]], cheek[triangles[:, 2]]-cheek[triangles[:, 0]]
        def cross(a, b):
            return a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
        def ratio(area):
            return np.divide(area, base_area, out=np.zeros_like(area), where=front_faces)
        own = ratio(cross(c1, edge2)+cross(edge1, c2)+cross(c1, c2))
        linear, interaction = [], []
        for name, delta in channels.items():
            if name == 'cheekPuff':
                continue
            d1, d2 = delta[triangles[:, 1]]-delta[triangles[:, 0]], delta[triangles[:, 2]]-delta[triangles[:, 0]]
            linear.append(ratio(cross(d1, edge2)+cross(edge1, d2)))
            interaction.append(ratio(cross(d1, c2)+cross(c1, d2)))
        linear, interaction = np.asarray(linear), np.asarray(interaction)
        low, high = 0., 1.
        for _ in range(32):
            scale = (low+high)*.5
            minimum = 1+own*scale+np.minimum(linear+interaction*scale, 0).sum(axis=0)
            if np.all(minimum[front_faces] >= .015):
                low = scale
            else:
                high = scale
        cheek *= low
        channel_scales['cheekPuff'] *= low
    output = {}
    for name, delta in channels.items():
        moved = positions+delta
        a, b, c = moved[triangles].transpose(1, 0, 2)
        area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
        if np.any((area*base_area <= 0)&front_faces):
            raise ValueError(f'Expression morph folds or collapses source triangles: {name}')
        indices = np.flatnonzero(np.any(np.abs(delta) > 1e-12, axis=1))
        if not len(indices):
            continue
        output[name] = {'indices': indices.tolist(), 'deltas': delta[indices].tolist(),
                        'geometrySafeScale': channel_scales[name],
                        'minimumProjectedAreaRatio': float(np.min(np.divide(area, base_area, out=np.ones_like(area), where=front_faces)))}
    unbound = ['mouthOpen', 'eyeYaw', 'eyePitch', 'blush']
    if 'cheekPuff' not in output:
        unbound.append('cheekPuff')
    if 'eyesWide' not in output:
        unbound.append('eyesWide')
    unbound.extend(name for name in channels if name not in output)
    unbound.extend(name for name in ('browSad', 'browAngry', 'browFocus', 'smile')
                   if name not in output and name not in unbound)
    if 'blink' not in output:
        unbound.extend(['blink', 'eyelid'])
    aliases = {'eyelid': 'blink'} if 'blink' in output else {}
    alias_scales = {}
    if 'browFocus' not in output and 'browAngry' in output:
        # Focus uses the same inward brow bend at subdued intensity; max
        # alias composition avoids adding a second copy of that deformation.
        aliases['browFocus'] = 'browAngry'
        alias_scales['browFocus'] = .45
        unbound = [name for name in unbound if name != 'browFocus']
    return {'vertexCount': len(positions), 'channels': output, 'aliases': aliases, 'aliasScales': alias_scales,
            'unboundExpressions': unbound, 'sourceUVImmutable': True,
            'semanticDomainsRequired': True, 'outsideDomainsFixed': True,
            'fixedSemanticBoundaryVertices': int(semantic_boundary.sum()),
            'featureFrontFaces': int(front_faces.sum()), 'fixedNonFrontVertices': int((~front_vertices).sum()),
            'sharedBindingVerticesPreserved': True,
            'mouthInterior': 'unknown-unsupplied', 'facialVisualPassed': False}


