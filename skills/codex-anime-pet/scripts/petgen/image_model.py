"""Build an editable VRM 1.0 humanoid from independently registered image parts."""
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from .project import sha256


PARENTS = {'hips': None, 'spine': 'hips', 'chest': 'spine', 'upperChest': 'chest', 'neck': 'upperChest', 'head': 'neck'}
for side in ('left', 'right'):
    for child, parent in (('Shoulder', 'upperChest'), ('UpperArm', 'Shoulder'), ('LowerArm', 'UpperArm'),
                          ('Hand', 'LowerArm'), ('UpperLeg', 'hips'), ('LowerLeg', 'UpperLeg'),
                          ('Foot', 'LowerLeg'), ('Toes', 'Foot')):
        PARENTS[side+child] = parent if parent in ('hips', 'upperChest') else side+parent


class BinaryModel:
    def __init__(self):
        self.binary = bytearray()
        self.doc = dict(asset=dict(version='2.0', generator='Desktop Pet Generator'),
                        scene=0, scenes=[dict(nodes=[0])], nodes=[], meshes=[], skins=[], accessors=[],
                        bufferViews=[], materials=[], textures=[], images=[],
                        samplers=[dict(magFilter=9729, minFilter=9729, wrapS=33071, wrapT=33071)])

    def buffer_view(self, data, target=None):
        self.binary.extend(bytes(-len(self.binary) % 4))
        view = dict(buffer=0, byteOffset=len(self.binary), byteLength=len(data))
        if target is not None:
            view['target'] = target
        self.binary.extend(data)
        self.doc['bufferViews'].append(view)
        return len(self.doc['bufferViews'])-1

    def accessor(self, data, kind, component, dtype, target=None, bounds=False):
        array = np.ascontiguousarray(data, dtype=dtype)
        entry = dict(bufferView=self.buffer_view(array.tobytes(), target), type=kind,
                     componentType=component, count=len(array))
        if bounds:
            entry.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        self.doc['accessors'].append(entry)
        return len(self.doc['accessors'])-1

    def material(self, rgba, name, double_sided=False):
        stream = BytesIO()
        Image.fromarray(rgba).save(stream, format='PNG')
        view = self.buffer_view(stream.getvalue())
        index = len(self.doc['images'])
        self.doc['images'].append(dict(bufferView=view, mimeType='image/png', name=name))
        self.doc['textures'].append(dict(sampler=0, source=index))
        texture = dict(index=index)
        # Preserve the painted lighting in the source; the same pigment also supplies the shade.
        toon = dict(specVersion='1.0', shadeColorFactor=[1., 1., 1.], shadeMultiplyTexture=texture,
                    shadingToonyFactor=.95, outlineWidthMode='none', parametricRimFresnelPowerFactor=5.)
        self.doc['materials'].append(dict(name=name, alphaMode='MASK', alphaCutoff=.15, doubleSided=double_sided,
            pbrMetallicRoughness=dict(baseColorTexture=texture, metallicFactor=0., roughnessFactor=1.),
            extensions={'VRMC_materials_mtoon': toon}))
        return len(self.doc['materials'])-1

    def write(self, path):
        self.doc['buffers'] = [dict(byteLength=len(self.binary))]
        header = json.dumps(self.doc, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
        header += b' ' * (-len(header) % 4)
        body = self.binary + bytes(-len(self.binary) % 4)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            pending = Path(temp.name)
        try:
            with pending.open('wb') as handle:
                handle.write(struct.pack('<4sII', b'glTF', 2, 28+len(header)+len(body)))
                for tag, payload in ((b'JSON', header), (b'BIN\0', body)):
                    handle.write(struct.pack('<I4s', len(payload), tag))
                    handle.write(payload)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def source_points(data):
    points = {key: np.asarray([*value, 0.] if len(value) == 2 else value, dtype=float)
              for key, value in data.items() if key in PARENTS}
    for child, pair in {'spine': ('hips','chest'), 'neck': ('chest','head'), 'upperChest': ('chest','neck')}.items():
        if child not in points and all(k in points for k in pair):
            points[child] = (points[pair[0]]+points[pair[1]])*.5
    for side in ('left', 'right'):
        shoulder = side+'Shoulder'
        if shoulder not in points and 'chest' in points and side+'UpperArm' in points:
            points[shoulder] = .35*points[side+'UpperArm']+.65*points['chest']
    required = set(PARENTS)-{'leftToes', 'rightToes'}
    missing = required-points.keys()
    if missing or any(v.shape != (3,) or not np.isfinite(v).all() for v in points.values()):
        raise ValueError('Expected finite humanoid pixel coordinates; missing '+', '.join(sorted(missing)))
    return {key: points[key] for key in PARENTS if key in points}


def part_weights(positions, influence_names, joint_names, rest):
    # Bound the blend to neighbouring bones owned by this part. Clothing cannot acquire hair weights.
    ids = np.zeros((len(positions), 4), dtype='<u2')
    weights = np.zeros((len(positions), 4), dtype='<f4')
    ids[:, 0] = joint_names.index(influence_names[0])
    weights[:, 0] = 1.
    for first, second in zip(influence_names, influence_names[1:]):
        a, b = rest[first], rest[second]
        axis = b-a
        t = np.clip(((positions-a) @ axis / max(float(axis @ axis), 1.e-10)-.64)/.60, 0., 1.)
        t = t*t*(3.-2.*t)
        affected = t > 0.
        ids[affected, 0] = joint_names.index(first)
        ids[affected, 1] = joint_names.index(second)
        weights[affected, 0] = 1.-t[affected]
        weights[affected, 1] = t[affected]
    ids[weights == 0.] = 0
    return ids, weights


def arm_rest_transforms(rest):
    """Raise the illustrated arms into the standard humanoid T pose before skin binding."""
    target = {k:v.copy() for k,v in rest.items()}
    rotations = {k:np.eye(3) for k in rest}
    for side in ('left', 'right'):
        upper, lower, hand = [side+name for name in ('UpperArm','LowerArm','Hand')]
        for start, end in ((upper, lower),(lower, hand)):
            segment = rest[end]-rest[start]
            angle = (0. if side == 'left' else np.pi)-np.arctan2(segment[1],segment[0])
            c, s = np.cos(angle), np.sin(angle)
            rotations[start] = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
            target[end] = target[start]+rotations[start]@segment
        rotations[hand] = rotations[lower]
    return target, rotations


def fit_neck_height(points, fit):
    """Move the head and compress the registered neck band, with a fixed collar."""
    chin, collar, length = fit
    y = points[:, 1]
    span = collar - chin
    t = np.clip((y - chin) / span, 0., 1.)
    ratio = length / span
    # Monotone cubic. Limiting the end slope keeps even a short band upright.
    slope = min(1., 2.*ratio)
    s = t*t*(3. - 2.*t)
    interp = collar - length + length*s + span*slope*(t-s)
    result = points.copy()
    result[:, 1] = np.where(y <= chin, y + span-length, np.where(y >= collar, y, interp))
    dy = np.where((y > chin) & (y < collar), slope + (ratio-slope)*6.*t*(1.-t), 1.)
    return result, dy


def build(parts_file, output, rig_file=None):
    from .image_volume import build_layer_volume
    from .image_sections import build_sections
    from .image_drape import build_drape
    from .image_fabric import build_fabric, sleeve_clearance
    from .image_hand import build_hand
    from .image_ownership import check_views
    from .image_registration import bake_side, fit_front, seat_accessory, seat_cuff
    from scipy.ndimage import distance_transform_edt
    parts_file, output = Path(parts_file).resolve(), Path(output).resolve()
    source = json.loads(parts_file.read_bytes())
    root = parts_file.parent
    width, height = source['imageSize']
    reviewed_pixels = check_views(source, root, (height, width))
    def pixels(relative):
        with Image.open(root/relative) as opened:
            if opened.size != (width, height):
                raise ValueError(f'Image is outside the registered canvas: {relative}')
            return np.array(opened.convert('RGBA'))

    front = pixels(source['front'])
    owners = None
    if source.get('ownerMask'):
        path = root/source['ownerMask']
        if path.suffix.lower() == '.npy':
            owners = np.load(path, allow_pickle=False)
        else:
            with Image.open(path) as opened:
                owners = np.array(opened)
        if owners.shape != (height,width) or owners.dtype.kind not in 'ui':
            raise ValueError('Expected an integer part map registered to the front image')
    ys, xs = np.nonzero(front[:, :, 3] > 64)
    if not len(ys):
        raise ValueError('The registered front is empty')
    rig = json.loads(Path(rig_file).read_bytes()) if rig_file else source
    if rig.get('imageSize',source['imageSize']) != source['imageSize']:
        raise ValueError('The shared skeleton and images must use the same canvas')
    landmarks = source_points(rig['joints'])
    rest = {'hips': landmarks['hips'], **landmarks}
    origin = np.array([rest['hips'][0], rig.get('groundY',ys.max()+.5), 0.])
    figure_height = float(rig.get('heightPixels',ys.max()-ys.min()+1))
    if not np.isfinite(figure_height) or figure_height <= 0:
        raise ValueError('The rest figure height in pixels must be positive')
    meters = 1.3 / figure_height
    units = np.array([meters, -meters, meters])
    parents = {k: PARENTS[k] for k in rest}
    part_names = [p['id'] for p in source['parts']]
    if len(part_names) != len(set(part_names)) or not part_names:
        raise ValueError('Expected unique, nonempty image part identifiers')
    spring_specs = []
    for part in source['parts']:
        chain = part.get('springPoints')
        if chain:
            if len(chain) < 2:
                raise ValueError('A hair spring needs at least two rest points')
            prior = part['bones'][0]
            nodes = []
            for i, xyz in enumerate(chain):
                key = f"{part['id']}.spring.{i}"
                rest[key] = np.asarray(xyz if len(xyz) == 3 else [*xyz, part['centerDepth']*height])
                parents[key] = prior
                nodes.append(key)
                prior = key
            spring_specs.append((part['id'], nodes))
    keys = list(rest)
    mesh = BinaryModel()
    doc = mesh.doc
    bind_rest = rest
    neck_fit = rig.get('neckFit')
    if neck_fit is not None:
        neck_fit = tuple(float(neck_fit[k]) for k in ('chinY','collarY','visiblePixels'))
        chin, collar, length = neck_fit
        if not (np.all(np.isfinite(neck_fit)) and 0 <= chin < collar <= height and 0 < length <= collar-chin):
            raise ValueError('Register a chin above the collar and a positive visible neck length within that band')
        fitted, _ = fit_neck_height(np.array(list(rest.values()), dtype=float), neck_fit)
        bind_rest = dict(zip(keys, fitted, strict=True))
    target, rotations = arm_rest_transforms(bind_rest)
    world = (np.array(list(target.values()))-origin)*units
    rest_array = np.array(list(bind_rest.values()))
    target_array = np.array(list(target.values()))
    rotation_array = np.array(list(rotations.values()))
    for i, key in enumerate(keys):
        parent = parents[key]
        position = world[i] if parent is None else world[i]-world[keys.index(parent)]
        node = dict(name=key, translation=position.tolist())
        children = [j for j, k in enumerate(keys) if parents[k] == key]
        if children:
            node['children'] = children
        doc['nodes'].append(node)
    inverse = np.tile(np.eye(4), (len(keys), 1, 1))
    inverse[:, :3, 3] = -world
    doc['skins'].append(dict(joints=list(range(len(keys))), skeleton=0,
        inverseBindMatrices=mesh.accessor(inverse.transpose(0,2,1).reshape(-1,16), 'MAT4', 5126, '<f4')))
    springs = dict(spring_specs)
    summaries = []
    soles = {'left': [], 'right': []}
    digests = {}
    def input_digest(filename):
        path = (root / filename).resolve()
        if path not in digests:
            digests[path] = sha256(path)
        return digests[path]
    regions, observed = [], []
    for part in source['parts']:
        if part.get('png'):
            rgba = pixels(part['png'])
            visibility = pixels(part['observedFrontPng'])[:,:,3] >= 128 if part.get('observedFrontPng') else None
        else:
            if owners is None or not isinstance(part.get('owner'),int):
                raise ValueError('Each layer requires a PNG or a registered owner ID')
            visibility = owners == part['owner']
            rgba = front.copy()
            rgba[:,:,3] *= visibility
        back = pixels(part['backPng']) if part.get('backPng') else None
        opts = {'back_rgba': back, 'front_fraction': part.get('frontFraction', .5),
                'depth_profile': part.get('depthProfile')}
        if part.get('sidePng'):
            opts['side_rgba'] = pixels(part['sidePng'])
        if 'sideOriginX' in part:
            opts['side_origin_x'] = part['sideOriginX']
        if part.get('surface') == 'cutout':
            from .sheet_model import volume as cutout_volume
            regions.append(cutout_volume(rgba, part, figure_height, rest))
            observed.append(None)
            continue
        if part.get('surface') == 'sweep':
            from .image_sweep import build_sweep
            regions.append(build_sweep(part['stations'], rgba, back))
            observed.append(None)
            continue
        if part.get('surface') == 'hand':
            if len(part['bones']) != 2 or part['bones'][1] != part['handForm']['wrist']:
                raise ValueError('Bind a hand form to its lower-arm and wrist bones')
            regions.append(build_hand(part['handForm'], rest, rgba[:, :, 3] >= 96))
            observed.append(None)
            continue
        if part.get('surface') == 'fabric':
            with Image.open(root/part['fabricTexture']) as outside, Image.open(root/part['liningTexture']) as lining:
                region = build_fabric(part['clothGrid'], part['normalHint'], np.array(outside.convert('RGBA')),
                                      np.array(lining.convert('RGBA')), rgba[:, :, 3] >= 96,
                                      fabric_pixels=part.get('fabricPixels'), lining_pixels=part.get('liningPixels'),
                                      cuff_reveal=part.get('cuffReveal'), joints=rest)
            region['fit_to_front'] = False
            regions.append(region)
            observed.append(None)
            continue
        volume = {'sections': build_sections, 'drape': build_drape, 'volume': build_layer_volume}[part.get('surface', 'volume')]
        if volume is build_sections:
            opts['fullness'] = part.get('fullness')
            opts['tip_taper'] = part.get('tipTaper')
        if any(part.get(key) for key in ('cutoutSidePng', 'oppositeSideCutoutPng', 'observedSidePng', 'observedOppositeSidePng')):
            if volume is not build_sections or not all(part.get(key) for key in ('wrapTexture', 'preserveFront', 'observedFrontPng')):
                raise ValueError(f"{part['id']}: side observations require a wrapped section with registered front paint")
            if ((part.get('oppositeSideCutoutPng') and not part.get('cutoutSidePng')) or
                    (part.get('observedOppositeSidePng') and not part.get('observedSidePng'))):
                raise ValueError(f"{part['id']}: supply the first side observation before its opposite")
        if volume in (build_sections, build_drape):
            opts['wrap_paint'] = part.get('wrapPaint',False)
            if part.get('wrapTexture'):
                with Image.open(root/part['wrapTexture']) as opened:
                    artwork = opened.convert('RGBA')
                    if part.get('wrapTextureRect'):
                        artwork = artwork.crop(part['wrapTextureRect'])
                    opts.update(wrap_texture=np.array(artwork),wrap_u=part.get('wrapU'),
                                wrap_v=part.get('wrapV'),cut_front=part.get('cutFront',False))
                if part.get('preserveFront') and part.get('observedFrontPng'):
                    opts['observed_front'] = pixels(part['observedFrontPng'])
                if part.get('cutoutFrontPng'):
                    opts['cutout_front'] = pixels(part['cutoutFrontPng'])[:, :, 3]
                if part.get('cutoutSidePng'):
                    opts['cutout_side'] = pixels(part['cutoutSidePng'])[:, :, 3]
                if part.get('oppositeSideCutoutPng'):
                    opts['opposite_side_cutout'] = pixels(part['oppositeSideCutoutPng'])[:, :, 3]
                if part.get('observedSidePng'):
                    opts['side_paint'] = pixels(part['observedSidePng'])
                if part.get('observedOppositeSidePng'):
                    opts['opposite_side_paint'] = pixels(part['observedOppositeSidePng'])
        region = volume(rgba, part['centerDepth'], part['thickness'], **opts)
        region['fit_to_front'] = part.get('fitToFront',True)
        region['measured_side'] = bool(part.get('sidePng'))
        if part.get('sidePng') and part.get('useSideColor',True) and 'front_uv' not in region:
            side = opts['side_rgba']
            sx = part.get('sideOriginX', (width-1)*.5)
            bake_side(region, side, sx)
            # Register a permanent UV chart before rest-space occlusion fitting or skinning.
            region['side_uv'] = np.clip((np.column_stack((sx-region['positions'][:,2],region['positions'][:,1]))+.5)/(width,height),0,1)
            fill = distance_transform_edt(side[:,:,3]<64,return_distances=False,return_indices=True)
            region['side_rgba'] = side[tuple(fill)].copy()
            region['side_rgba'][:,:,3] = 255
        regions.append(region)
        observed.append(visibility)
    fit_front(regions, observed, height)
    by_name = dict(zip(part_names,regions,strict=True))
    for part, region in zip(source['parts'], regions, strict=True):
        if 'cuff' in part:
            cuff = part['cuff']
            seat_cuff(region, rest[cuff['wrist']], rest[cuff['elbow']], cuff['palmWidth'])
        if 'attachTo' in part:
            seat_accessory(region,by_name[part['attachTo']],part.get('surfaceClearance',.002)*height)
    for part, region in zip(source['parts'], regions, strict=True):
        position = region['positions']
        binding = part.get('attachTo') if part.get('inheritSkin') else part['id']
        bones = springs.get(binding, source['parts'][part_names.index(binding)]['bones'])
        ids, weights = part_weights(position, bones, keys, rest)
        if 'joint_blend' in region:
            mix = region['joint_blend']
            ids[:, :2] = [keys.index(bone) for bone in bones]
            weights[:, 0] = 1. - mix
            weights[:, 1] = mix
            ids[weights == 0.] = 0
        source_normals = region['normals']
        if neck_fit is not None:
            position, dy = fit_neck_height(position, neck_fit)
            source_normals = source_normals.copy()
            source_normals[:, 1] /= dy
        offsets = position[:,None,:]-rest_array[ids]
        bound = np.einsum('nwij,nwj->nwi',rotation_array[ids],offsets)+target_array[ids]
        positions = np.einsum('nw,nwi->ni',weights,bound)
        normals = np.einsum('nw,nwij,nj->ni',weights,rotation_array[ids],source_normals)
        normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-10)
        vertices = (positions-origin)*units
        for side, cloud in soles.items():
            foot = side+'Foot'
            if foot in bones or side+'Toes' in bones:
                indices = [keys.index(k) for k in (foot, side+'Toes') if k in keys]
                mask = (weights * np.isin(ids, indices)).sum(axis=1) >= .5
                if mask.any():
                    cloud.append(vertices[mask]-world[keys.index(foot)])
        a = dict(POSITION=mesh.accessor(vertices,'VEC3',5126,'<f4',34962,True),
                 NORMAL=mesh.accessor(normals*[1.,-1.,1.], 'VEC3',5126,'<f4',34962),
                 TEXCOORD_0=mesh.accessor(region['uv'],'VEC2',5126,'<f4',34962),
                 JOINTS_0=mesh.accessor(ids,'VEC4',5123,'<u2',34962),
                 WEIGHTS_0=mesh.accessor(weights,'VEC4',5126,'<f4',34962))
        draws = []
        charts = ['front','back']
        if 'side_uv' in region:
            if not region.get('classified_views'):
                average = region['normals'][region['triangles']].mean(axis=1)
                facing = np.abs(average)
                side_faces = (facing[:,0] > facing[:,2]) & (facing[:,0] > facing[:,1]*.55)
                region['face_material'][side_faces] = 2
            charts.append('side')
        for material_id, face in enumerate(charts):
            triangles = region['triangles'][region['face_material'] == material_id]
            if not len(triangles):
                continue
            indices = triangles[:, [0,2,1]].ravel()
            index = mesh.accessor(indices, 'SCALAR', 5125, '<u4', 34963)
            material = mesh.material(region[face+'_rgba'], part['id']+' '+face, region.get('double_sided', False))
            chart_uv = region.get(face+'_uv')
            attributes = a if chart_uv is None else dict(a,TEXCOORD_0=mesh.accessor(chart_uv,'VEC2',5126,'<f4',34962))
            draws.append(dict(attributes=attributes, indices=index, material=material))
        index = len(doc['meshes'])
        doc['meshes'].append(dict(name=part['id'], primitives=draws))
        doc['scenes'][0]['nodes'].append(len(doc['nodes']))
        doc['nodes'].append(dict(name=part['id']+' surface',mesh=index,skin=0))
        references = {key: input_digest(part[key]) for key in
                      ('png','backPng','sidePng','observedFrontPng','wrapTexture','cutoutFrontPng','cutoutSidePng',
                       'observedSidePng','observedOppositeSidePng','oppositeSideCutoutPng','fabricTexture','liningTexture')
                      if part.get(key)}
        summaries.append(dict(part=part['id'], triangles=len(region['triangles']), bones=bones,
                              front=input_digest(part.get('png',source['front'])), back=references.get('backPng'),
                              sources=references))
    # Retargeters need the actual foot volume, including parts bound to the toes.
    if all(soles.values()):
        boxes = []
        for cloud in soles.values():
            points = np.concatenate(cloud)
            low, high = points.min(axis=0), points.max(axis=0)
            boxes.append([((low+high)/2).tolist(), ((high-low)/2).tolist()])
        doc['extras'] = dict(petgenFootBoxes=boxes)
    clearance = sleeve_clearance(source['parts'], regions, rest, meters)
    if clearance:
        doc.setdefault('extras', {})['petgenSleeveFit'] = clearance
    human = {key: dict(node=keys.index(key)) for key in PARENTS if key in rest}
    meta = dict(name=source.get('name', output.stem), version='1.0', authors=[source.get('author','Local user')],
                licenseUrl='https://vrm.dev/licenses/1.0/', avatarPermission='onlyAuthor',
                allowRedistribution=False, modification='allowModification')
    ext = {'VRMC_vrm': dict(specVersion='1.0',meta=meta,humanoid=dict(humanBones=human))}
    if springs:
        ext['VRMC_springBone'] = dict(specVersion='1.0', springs=[
            dict(name=name,joints=[dict(node=keys.index(k), stiffness=1.35, dragForce=.55, gravityPower=.08,
                                        gravityDir=dict(x=0.,y=-1.,z=0.)) for k in chain])
            for name,chain in springs.items()])
    doc['extensions'] = ext
    doc['extensionsUsed'] = [*ext, 'VRMC_materials_mtoon']
    mesh.write(output)
    return dict(path=str(output), sha256=sha256(output), source=sha256(root/source['front']),
                inputs=sha256(parts_file), parts=summaries, springChains=len(springs),
                rigSha256=sha256(Path(rig_file)) if rig_file else sha256(parts_file),
                reviewedOwnership=reviewed_pixels)
