"""Build articulated volumes from the transparent parts of one character."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from .project import write_json


def cutouts(sheet, top_count=4):
    with Image.open(sheet) as image:
        if 'A' not in image.getbands():
            raise ValueError('The cutout sheet needs transparent space around the pieces')
        mask = np.asarray(image.getchannel('A')) >= 128
    labels, _ = label(mask, structure=np.ones((3, 3)))
    counts = np.bincount(labels.ravel())
    # An isolated speck is not a new limb. Require an unambiguous two-row layout.
    pieces = []
    for number, box in enumerate(find_objects(labels), 1):
        if counts[number] < mask.size * .0015:
            continue
        y, x = box
        pieces.append([x.start, y.start, x.stop, y.stop])
    if len(pieces) != top_count+4:
        raise ValueError(f'Expected {top_count+4} separated cutouts, found {len(pieces)}. Review the transparent sheet')
    pieces.sort(key=lambda b: b[1] + b[3])
    if max(b[3] for b in pieces[:top_count]) > min(b[1] for b in pieces[top_count:]):
        raise ValueError('The body row overlaps the limb row')
    ordered = []
    for row in (pieces[:top_count], pieces[top_count:]):
        row.sort()
        if any(a[2] > b[0] for a, b in zip(row, row[1:])):
            raise ValueError('The cutouts in a row need separate columns')
        ordered.extend(row)
    return mask, ordered


def register(sheet, output, *, chin=.34, hem=.76, hair=.64):
    """Use normalized top-to-sole landmarks, independent of the sheet's cell sizes."""
    if not (.21 <= chin <= .47 and chin + .16 <= hem <= .99 and .15 <= hair <= 1.):
        raise ValueError('Check the normalized chin, garment hem and hair-tip landmarks')
    sheet = Path(sheet).resolve()
    mask, boxes = cutouts(sheet)
    head, locks, front, rear, *limbs = boxes
    # Use the central run of the head and garment, excluding projecting ears and tails.
    def section(box, at):
        x, y, end, bottom = box
        scan = mask[y + int((bottom-y)*at), x:end]
        starts, ends = np.flatnonzero(np.diff(np.r_[False, scan, False])).reshape(-1, 2).T
        index = np.argmax(ends-starts)
        return (starts[index]+ends[index]-1)/2, ends[index]-starts[index]

    def span(box):
        return box[3]-box[1]

    center = 500.
    top = 1000 * chin - 17.
    shoulder = top + 42.
    hip = shoulder + (1000.-shoulder) * .365
    knee = (hip + 920.) / 2
    # Hair tips beside the face may extend below the centre of the chin.
    head_x, face_width = section(head, .55)
    patch = mask[head[1]:head[3], head[0]:head[2]]
    chin_px = np.flatnonzero(patch[:, int(head_x)])[-1] + 1
    scale = 1000 * chin / chin_px
    face = np.clip(face_width*scale, 255., 405.)
    bust_x, bust = section(front, .22)
    half = np.clip((hem*1000-top)*bust/span(front)/2, 74., face*.34)
    reach = min(270., (hip-shoulder)*1.16)
    foot_x = max(34., half*.43)
    # A flared garment can reach past the hanging forearm. Measure its
    # smaller side so a tail on one side does not push both arms forward.
    socket_depth = min(.08*reach, .3*half)
    cuff_height = .85*reach
    if shoulder+cuff_height < hem*1000:
        mid, width = section(front, (shoulder+cuff_height-top)/(hem*1000-top))
        flare = (width/2-abs(mid-bust_x))*2*half/bust
        overhang = flare - (half-8 + .31*cuff_height)
        # Shift the painted layer and all three joints together. Limit
        # the depth to keep the arm beside the skirt in profile.
        socket_depth += np.clip(.25*overhang, 0., .04*reach)
    joints = dict(hips=[center, hip], chest=[center, shoulder+55], neck=[center, top+12],
                  upperChest=[center, shoulder+10], head=[center, top-28])
    parts = []

    def solid(name, box, bones, x, y, w, h, depth, thickness, *, back=None, profile=None, **extra):
        part = dict(id=name, bones=bones, surface='cutout', png=str(sheet), crop=box,
                    placement=[x,y,w,h], centerDepth=depth/1000, thickness=thickness/1000)
        if back:
            part['rearCrop'] = back
        if profile:
            part['depthProfile'] = profile
        part.update(extra)
        parts.append(part)

    for i, (side, sign) in enumerate((('right', -1), ('left', 1))):
        leg = [side+bone for bone in ('UpperLeg', 'LowerLeg', 'Foot', 'Toes')]
        x = center + sign*foot_x
        joints.update(zip(leg, ([x,hip], [x,knee], [x,925.], [x,976.,38.])))
        leg_width = min(foot_x*1.96, (1000-hip)*(limbs[i+2][2]-limbs[i+2][0])/span(limbs[i+2]))
        solid(side+'Leg', limbs[i+2], leg, x-leg_width/2, hip-15, leg_width, 1015-hip,
              0., leg_width*.94, profile=[[0,0,1],[.78,0,.86],[.94,.018,1.45],[1,.017,1.32]])

        arm = [side+bone for bone in ('UpperArm', 'LowerArm', 'Hand')]
        box = limbs[i]
        start, end = section(box, .12)[0], section(box, .83)[0]
        arm_h = (reach+17)/.83
        sx = np.clip(arm_h/span(box), .45, .93)
        arm_w = sx*(box[2]-box[0])
        x = center + sign*(half-8)
        wrist = x + (end-start)*sx
        joints.update(zip(arm, ([x,shoulder,socket_depth], [(x+wrist)/2,shoulder+reach*.49,socket_depth],
                                [wrist,shoulder+reach,socket_depth])))
        solid(side+'Arm', box, arm, x-start*sx, shoulder-17, arm_w, arm_h, socket_depth, half*.72,
              profile=[[0,0,1],[.70,0,.86],[.82,.003,.55],[1,.004,.4]])

    sx = 2*half/bust
    solid('outfit', front, ['hips','spine','chest','upperChest'], center-bust_x*sx, top,
          sx*(front[2]-front[0]), hem*1000-top, 0., half*2.08, back=rear,
          profile=[[0,0,.91],[.27,0,.83],[.65,0,1.02],[1,0,1.42]], sleeveClearance=True)
    # A cropped haircut has a single skull. Its rear view belongs on the
    # other side of that solid, or the ears and nape appear twice in profile.
    # For longer hair, align the two crowns before mapping the head's back.
    def crown_top(box):
        x, y, end, bottom = box
        width = mask[y:bottom, x:end].sum(axis=1)
        return int(np.flatnonzero(width > width.max()*.30)[0])

    offset = min(crown_top(head)*scale, 1000*chin*.3)
    start = crown_top(locks)
    if offset > 1000*chin*.065:
        locks = [locks[0], locks[1]+start, *locks[2:]]
    else:
        offset = 4.
    head_height = scale*span(head)
    hair_height = hair*1000 - offset
    long_hair = hair > chin
    rear_head = locks
    if long_hair:
        fraction = min(1., (head_height-offset)/hair_height)
        rear_head = [*locks[:3], locks[1]+round(span(locks)*fraction)]
    sx = face/face_width
    solid('head', head, ['head'], center-head_x*sx, 0., (head[2]-head[0])*sx, head_height,
          18., face*(.76 if long_hair else .85), back=rear_head)
    if long_hair:
        crown_x, crown = section(locks, min(.49, chin*.55/hair))
        sx = min(face*1.08/crown, face*2.30/(locks[2]-locks[0]))
        solid('hair', locks, ['head'], center-crown_x*sx, offset, (locks[2]-locks[0])*sx, hair_height,
              -face*.23, face*.48, profile=[[0,.05,.65],[.32,0,1],[.7,-.045,.63],[1,-.048,.4]])
    recipe = dict(front=str(sheet), imageSize=list(mask.shape[::-1]), heightPixels=1000,
                  groundY=1000, joints=joints, parts=parts)
    write_json(output, recipe)
    return recipe


def register_compact(sheet, output, shoulder=.36, base=.82, reach=.28):
    """Fit an uninterrupted head and belly, with the limb roots buried in the silhouette."""
    if not (.12 <= shoulder < base - .12 and .48 <= base <= .96 and .08 <= reach <= .62):
        raise ValueError('Check the compact shoulder, body base and shoulder-to-tip length')
    sheet = Path(sheet).resolve()
    mask, (front, rear, *limbs) = cutouts(sheet, top_count=2)
    shoulder, base, reach = 1000*shoulder, 1000*base, 1000*reach
    width = base * (front[2]-front[0])/(front[3]-front[1])
    center = 500.
    hip = base - min(95., (1000-base)*.44)
    joints = dict(hips=[center, hip], chest=[center, shoulder+.26*(hip-shoulder)],
                  upperChest=[center, shoulder], neck=[center, shoulder*.75], head=[center, shoulder*.37])
    parts = []

    def place(name, box, bones, x, y, w, h, depth, thickness, **extra):
        parts.append(dict(id=name, bones=bones, surface='cutout', png=str(sheet), crop=box,
                          placement=[x,y,w,h], centerDepth=depth/1000, thickness=thickness/1000, **extra))

    # Carry the complete face on the upper chest. Reusing a human neck for
    # this shape would stretch or fold the eyes during a head turn.
    place('body', front, ['hips', 'spine', 'chest', 'upperChest'], center-width/2, 0.,
          width, base, 0., width*.94, rearCrop=rear, sleeveClearance=True)
    scan = mask[front[1]+round(shoulder/base*(front[3]-front[1])), front[0]:front[2]]
    radius = width * scan.sum() / (2*len(scan))
    for i, (side, sign) in enumerate((('right', -1), ('left', 1))):
        arm = [side+k for k in ('UpperArm','LowerArm','Hand')]
        box = limbs[i]
        arm_h = reach/.875
        arm_w = min(width*.32, arm_h*(box[2]-box[0])/(box[3]-box[1]))
        def axis(at):
            row = mask[box[1]+int(at*(box[3]-box[1])), box[0]:box[2]]
            return (np.flatnonzero(row).mean()+.5)/len(row)*arm_w
        z = radius*.44
        x = center + sign*radius*.91 - axis(.125)
        y = shoulder - arm_h*.125
        for name, at in zip(arm, (.125,.4375,.75)):
            joints[name] = [x+axis(at), y+arm_h*at, z]
        place(side+'Arm', box, arm, x, y, arm_w, arm_h, z, arm_w*.84,
              depthProfile=[[0,0,1],[.63,0,.84],[.84,.006,.52],[1,.006,.4]])
        leg = [side+k for k in ('UpperLeg','LowerLeg','Foot','Toes')]
        box = limbs[i+2]
        h = (1000-hip)/.89
        w = min(width*.36, h*(box[2]-box[0])/(box[3]-box[1]))
        x = center + sign*max(w*.52, width*.166)
        y = 1000-h
        joints.update(zip(leg, ([x,hip], [x,y+h*.455], [x,y+h*.795], [x,y+h*.941,h*.17])))
        place(side+'Leg', box, leg, x-w/2, y, w, h, 0., w,
              depthProfile=[[0,0,1],[.7,0,.8],[.8,0,.86],[.94,h*.000095,1.36],[1,h*.000095,1.35]])
    recipe = dict(front=str(sheet), imageSize=list(mask.shape[::-1]), heightPixels=1000,
                  groundY=1000, joints=joints, parts=parts)
    write_json(output, recipe)
    return recipe


def volume(atlas, part, height, rest=None):
    from scipy.ndimage import distance_transform_edt
    from .image_volume import build_layer_volume, _normals

    x0, y0, x1, y1 = part['crop']
    tile = atlas[y0:y1, x0:x1]
    x, y, w, h = part['placement']
    region = build_layer_volume(tile, part['centerDepth'], part['thickness'],
                                sample_step=max(1.4, max(tile.shape[:2])/90),
                                depth_profile=part.get('depthProfile'), back_rgba=tile)
    pos = region['positions']
    pos[:, 0] = x + w * (pos[:, 0]+.5) / tile.shape[1]
    pos[:, 1] = y + h * (pos[:, 1]+.5) / tile.shape[0]
    pos[:, 2] *= height / tile.shape[0]
    if part['id'] == 'body':
        # Each horizontal cross-section is an ellipse. Depth grows with
        # the visible width of the head, shoulders and belly independently.
        occupied = tile[:, :, 3] >= 96
        rows = np.flatnonzero(occupied.any(axis=1))
        v = region['uv'][:, 1]*tile.shape[0]-.5
        left = np.interp(v, rows, np.argmax(occupied[rows], axis=1))
        right = np.interp(v, rows, tile.shape[1]-1-np.argmax(occupied[rows, ::-1], axis=1))
        px = region['uv'][:, 0]*tile.shape[1]-.5
        half = np.maximum(.5, (right-left+1)*.5)
        depth = np.sqrt(np.maximum(0., half**2 - (px-.5*(left+right))**2))
        pos[:, 2] = np.sign(pos[:, 2])*depth*part['thickness']*height/tile.shape[1]
    if part['id'] == 'outfit':
        # A tail or side decoration can project beyond the garment. Treat the
        # unpaired extension as a rear attachment, keeping the shoulders clear.
        from scipy.ndimage import gaussian_filter1d
        occupied = tile[:, :, 3] >= 96
        center = (500.-x) * tile.shape[1]/w
        l = np.argmax(occupied, axis=1)
        r = tile.shape[1]-1-np.argmax(occupied[:, ::-1], axis=1)
        core = gaussian_filter1d(np.maximum(1., np.minimum(center-l,r-center)), 2.)
        pixel_x, pixel_y = (region['uv'] * tile.shape[1::-1] - .5).T
        radius = np.interp(pixel_y, np.arange(len(core)), core)
        overhang = abs(pixel_x-center) - radius
        extension = np.clip((overhang-3.) / (.09*tile.shape[1]), 0, 1)
        pos[:,2] -= extension * (pos[:,2]*.68 + part['thickness']*height*.61)
        if rest is not None and part.get('sleeveClearance'):
            # A cape may flare at the elbow and taper before the cuff.
            # Roll both cloth surfaces behind the resting forearm, keeping
            # the painted outline, panel thickness and all joints in place.
            for side, sign in (('left', 1), ('right', -1)):
                shoulder = rest[side+'UpperArm']
                reach = np.linalg.norm(rest[side+'Hand'] - shoulder)
                along = (pos[:, 1]-shoulder[1])/reach
                # Match the hanging directions in restArm. Allow for inward sway.
                edge = abs(shoulder[0]-500.) + reach*(.275*along-.04)
                contact = np.clip((radius*w/tile.shape[1]-edge)/(.035*reach), 0, 1)
                across = sign*(pos[:, 0]-500.) - edge
                roll = np.clip((across/reach+.13)/.17, 0, 1)
                band = np.clip((along-.25)/.25, 0, 1)*np.clip((1.19-along)/.25, 0, 1)
                pos[:, 2] -= .11*reach*contact*band*roll*(1-extension)
    region['normals'] = _normals(pos, region['triangles'])
    region['fit_to_front'] = False
    if 'rearCrop' in part:
        x0, y0, x1, y1 = part['rearCrop']
        rear = atlas[y0:y1, x0:x1]
        # A back view faces the other way. Register each opaque row to the same
        # section on the solid, using the illustrated rear instead of a second face.
        def edges(texture, fraction):
            mask = texture[:, :, 3] >= 96
            rows = np.flatnonzero(mask.any(axis=1))
            y = np.clip(fraction * len(mask) - .5, 0, len(mask)-1)
            left = np.argmax(mask[rows], axis=1)
            right = mask.shape[1]-1-np.argmax(mask[rows, ::-1], axis=1)
            return np.interp(y, rows, left), np.interp(y, rows, right), y

        u, v = region['uv'].T
        a, b, _ = edges(tile, v)
        across = np.clip((u*tile.shape[1]-.5-a) / np.maximum(1., b-a), 0, 1)
        left, right, row = edges(rear, v)
        col = right-across*(right-left)
        region['back_uv'] = (np.column_stack((col, row))+.5)/np.array(rear.shape[1::-1])
        region['back_rgba'] = rear
    # Give rim vertices a UV inside their own opaque island. This also avoids
    # sampling through gaps between fingers or through holes in curls.
    for face in ('front','back'):
        texture = region[face+'_rgba']
        size = np.array(texture.shape[1::-1])
        uv = region.get(face+'_uv', region['uv']).copy()
        ix, iy = np.clip((uv*size).astype(int), 0, size-1).T
        void = texture[:, :, 3] < 160
        affected = void[iy, ix]
        if affected.any():
            near = distance_transform_edt(void, return_distances=False, return_indices=True)
            uv[affected] = (near[:, iy[affected], ix[affected]][::-1].T+.5)/size
        # At a grazing angle a one-pixel ink outline can cover an entire
        # sleeve. Sample just inside the contour on side-facing vertices.
        # Keep thin wisps and fingers whose nearest solid patch is far away.
        margin = np.clip(min(size)*.026, 2., 7.)
        depth = distance_transform_edt(np.pad(~void, 1))[1:-1, 1:-1]
        if depth.max() > margin:
            distance, nearest = distance_transform_edt(depth <= margin, return_indices=True)
            ix, iy = np.clip((uv*size).astype(int), 0, size-1).T
            inset = ((np.abs(region['normals'][:, 0]) > .5) & (depth[iy, ix] <= margin)
                     & (distance[iy, ix] < margin*1.55))
            uv[inset] = (nearest[:, iy[inset], ix[inset]][::-1].T+.5)/size
        region[face+'_uv'] = uv
    return region
