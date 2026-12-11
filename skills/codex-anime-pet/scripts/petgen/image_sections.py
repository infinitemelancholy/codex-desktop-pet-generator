"""Loft anatomical sections from paired orthographic drawings in rest space."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt

from .image_volume import _back_fill, _normals


def _extent(mask, rows):
    observed = np.flatnonzero(mask.any(axis=1))
    if not len(observed):
        raise ValueError('Empty section reference')
    left = np.argmax(mask[observed],axis=1)-.5
    right = mask.shape[1]-.5-np.argmax(mask[observed,::-1],axis=1)
    return np.stack([gaussian_filter1d(np.interp(rows,observed,v), .85) for v in (left,right)])


def build_sections(front, center_depth, thickness, *, back_rgba=None, side_rgba=None, side_origin_x=None,
                   depth_profile=None, wrap_paint=False, wrap_texture=None, wrap_u=None, wrap_v=None,
                   observed_front=None, cut_front=False, cutout_front=None, cutout_side=None,
                   side_paint=None, opposite_side_paint=None, opposite_side_cutout=None,
                   fullness=None, tip_taper=None, **_):
    h,w = front.shape[:2]
    mask = front[:,:,3] >= 96
    ys = np.nonzero(mask)[0]
    if not len(ys):
        raise ValueError('Empty front section reference')
    rows = np.linspace(ys.min(),ys.max(),max(3,round((ys.max()-ys.min())/2)+1))
    left,right = _extent(mask,rows)
    x,radius = (left+right)/2, np.maximum(.5,(right-left)/2)
    z = np.full_like(rows,center_depth*h)
    rz = np.maximum(.4, thickness*h/2 * np.sqrt(radius/radius.max()))
    if depth_profile is not None:
        profile = np.asarray(depth_profile,dtype=float)
        phase = (rows-rows[0])/max(1.,rows[-1]-rows[0])
        z += h*np.interp(phase,profile[:,0],profile[:,1])
        rz *= np.interp(phase,profile[:,0],profile[:,2])
    if side_rgba is not None:
        side = side_rgba[:,:,3] >= 96
        front_x, rear_x = _extent(side,rows)
        if side_origin_x is None:
            side_origin_x = (w-1)*.5
        observed = np.nonzero(side)[0]
        # The interior of an observed section is continuous across a small occluded stripe.
        gap = np.maximum(np.maximum(observed.min()-rows,rows-observed.max()),0.)
        confidence = np.clip(1.-gap/max(5.,h*.028),0.,1.)
        z += confidence*(side_origin_x-(front_x+rear_x)/2-z)
        rz += confidence*((rear_x-front_x)/2-rz)
    if tip_taper is not None:
        if not 0. < tip_taper <= 1.:
            raise ValueError('Tip taper is a positive fraction of the section length')
        end = np.clip((rows[-1]-rows) / max(1.,tip_taper*(rows[-1]-rows[0])), 0., 1.)
        taper = np.maximum(.04, np.sin(end*np.pi/2))
        radius *= taper
        rz *= taper
    steps = 64
    theta = np.arange(steps)*2*np.pi/steps
    px = x[:,None]+radius[:,None]*np.sin(theta)
    pz = z[:,None]+rz[:,None]*np.cos(theta)
    coords = np.stack((px,np.broadcast_to(rows[:,None],px.shape),pz),axis=2).reshape(-1,3)
    first = len(coords)
    pos = np.vstack((coords,[x[0],rows[0]-.5,z[0]],[x[-1],rows[-1]+.5,z[-1]]))
    rings = np.arange(first).reshape(len(rows),steps)
    a,b,c,d = rings[:-1],np.roll(rings[:-1],-1,axis=1),np.roll(rings[1:],-1,axis=1),rings[1:]
    faces = np.vstack((np.stack((a,b,d),axis=-1).reshape(-1,3),np.stack((b,c,d),axis=-1).reshape(-1,3),
                       np.column_stack((np.full(steps,first),np.roll(rings[0],-1),rings[0])),
                       np.column_stack((np.full(steps,first+1),rings[-1],np.roll(rings[-1],-1)))))
    # Rest coordinates are X right, Y down, Z forward.
    n = _normals(pos,faces)
    side = (n[faces,2].mean(axis=1)<0).astype(np.uint8)
    padded = np.pad(mask,1)
    field = distance_transform_edt(padded)-distance_transform_edt(~padded)
    back = back_rgba if back_rgba is not None else _back_fill(front,mask,field)
    result = dict(positions=pos,triangles=faces,normals=n,face_material=side,uv=np.clip((pos[:,:2]+.5)/(w,h),0,1),
                  support=mask, front_rgba=front,back_rgba=back)
    angles = np.r_[np.tile(theta,len(rows)),0.,0.]
    if wrap_texture is not None:
        def registered(value,pairs):
            if pairs is None:
                return value
            points = np.asarray(pairs,dtype=float)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or
                    np.any(np.diff(points,axis=0) <= 0) or not np.isfinite(points).all()):
                raise ValueError('Texture landmarks require ordered source and target fractions')
            return np.interp(value,points[:,0],points[:,1])
        result['face_material'] = (np.cos(angles[faces]).mean(axis=1)<0).astype(np.uint8)
        longitude = registered((angles/(2*np.pi)+.5)%1.,wrap_u)
        v = registered(np.clip((pos[:,1]-rows[0])/max(1.,rows[-1]-rows[0]),0.,1.), wrap_v)
        columns = wrap_texture.shape[1]
        if observed_front is not None:
            # Keep identifiable frontal features at their measured positions on the
            # skull. The wrap supplies the temples and the back of the same surface.
            ah = wrap_texture.shape[0]
            inverse_u = None if wrap_u is None else [(v,u) for u,v in wrap_u]
            inverse_v = None if wrap_v is None else [(v,u) for u,v in wrap_v]
            phase = registered((np.arange(ah)+.5)/ah,inverse_v)
            py = rows[0]+phase*(rows[-1]-rows[0])
            phi = (registered((np.arange(columns)+.5)/columns,inverse_u)-.5)*(2*np.pi)
            px = np.interp(py,rows,x)[:,None]+np.interp(py,rows,radius)[:,None]*np.sin(phi)
            iy = np.clip(np.rint(py).astype(int),0,h-1)[:,None]
            ix = np.clip(np.rint(px).astype(int),0,w-1)
            confidence = np.clip((np.cos(phi)-.38)/.30,0.,1.)[None,:]
            confidence = (confidence*(observed_front[iy,ix,3]/255.))[:,:,None]
            wrap_texture = wrap_texture.copy()
            wrap_texture[:,:,:3] = np.rint(wrap_texture[:,:,:3]*(1.-confidence)+observed_front[iy,ix,:3]*confidence)
            alpha = np.ones((ah, columns))
            if cut_front:
                forward = np.clip(np.cos(phi)*3.,0.,1.)[None,:]
                aperture = front[:, :, 3] if cutout_front is None else cutout_front
                alpha -= forward * (1.-aperture[iy,ix]/255.)
            if cutout_side is not None or side_paint is not None:
                if side_origin_x is None:
                    raise ValueError('Side artwork requires the registered side origin')
                sx = side_origin_x - np.interp(py,rows,z)[:,None] - np.interp(py,rows,rz)[:,None]*np.cos(phi)
                side_ix = np.clip(np.rint(sx).astype(int), 0, w-1)
                lateral = np.clip((np.abs(np.sin(phi))-.58)/.30, 0., 1.)[None,:]
                def sample_sides(near, far):
                    picked = near[iy,side_ix]
                    if far is not None:
                        opposite = phi < 0
                        picked[:,opposite] = far[iy,side_ix[:,opposite]]
                    return picked
                if cutout_side is not None:
                    coverage = sample_sides(cutout_side, opposite_side_cutout) / 255.
                    alpha = alpha*(1.-lateral) + coverage*lateral
                if side_paint is not None:
                    color = sample_sides(side_paint, opposite_side_paint)
                    strength = (color[:,:,3]/255.*lateral)[:,:,None]
                    wrap_texture[:,:,:3] = np.rint(wrap_texture[:,:,:3]*(1.-strength) + color[:,:,:3]*strength)
            wrap_texture[:,:,3] = np.rint(wrap_texture[:,:,3]*alpha)
        l,r = round(columns*.25),round(columns*.75)
        result['front_rgba'] = wrap_texture[:,l:r]
        result['back_rgba'] = np.concatenate((wrap_texture[:,r:],wrap_texture[:,:l]),axis=1)
        result['front_uv'] = np.column_stack((np.clip((longitude*columns-l)/(r-l),0,1),v))
        bu = ((longitude*columns-r)%columns)/(columns-r+l)
        result['back_uv'] = np.column_stack((np.clip(bu,0,1),v))
    elif wrap_paint and side_rgba is not None:
        # Bake one continuous angular parameterization in the rest pose. Front
        # and back charts meet on the same sampled meridians at both sides.
        count = max(128,min(1024,2*w))
        vertical = np.arange(h)
        cx,rx,cz,depth = [np.interp(vertical,rows,val)[:,None] for val in (x,radius,z,rz)]
        images = []
        for image in (front,side_rgba,back):
            nearest = distance_transform_edt(image[:,:,3] < 96,return_distances=False,return_indices=True)
            images.append(image[tuple(nearest)][:,:,:3].astype(float))
        side = (np.cos(angles[faces]).mean(axis=1) < 0).astype(np.uint8)
        result['face_material'] = side
        for chart,mid in [('front',0.),('back',np.pi)]:
            phi = np.linspace(mid-np.pi/2,mid+np.pi/2,count)
            fx = np.clip(np.rint(cx+rx*np.sin(phi)).astype(int),0,w-1)
            sx = np.clip(np.rint(side_origin_x-cz-depth*np.cos(phi)).astype(int),0,w-1)
            front_weight = np.maximum(0.,np.cos(phi))**4
            back_weight = np.maximum(0.,-np.cos(phi))**4
            side_weight = np.sin(phi)**4
            color = (images[0][vertical[:,None],fx]*front_weight[None,:,None]
                     +images[1][vertical[:,None],sx]*side_weight[None,:,None]
                     +images[2][vertical[:,None],fx]*back_weight[None,:,None])
            color /= (front_weight+back_weight+side_weight)[None,:,None]
            tex = np.empty((h,count,4),np.uint8)
            tex[:,:,:3] = np.rint(color).astype(np.uint8)
            tex[:,:,3] = 255
            rel = np.arctan2(np.sin(angles-mid),np.cos(angles-mid))
            u = np.clip(rel/np.pi+.5,0.,1.)
            result[chart+'_uv'] = np.column_stack(((u*(count-1)+.5)/count,(pos[:,1]+.5)/h))
            result[chart+'_rgba'] = tex
    if fullness is not None:
        width_scale, depth_scale = fullness
        if not np.isfinite(fullness).all() or min(fullness) <= 0:
            raise ValueError('Section width and depth multipliers must be positive and finite')
        phase = np.clip((pos[:, 1] - rows[0]) / max(1., rows[-1] - rows[0]), 0., 1.)
        blend = np.minimum(1., phase / .25)
        # Grow around each lock's own centerline, preserving its root and length.
        pos[:, 0] += (width_scale - 1.) * blend * (pos[:, 0] - np.interp(pos[:, 1], rows, x))
        pos[:, 2] += (depth_scale - 1.) * blend * (pos[:, 2] - np.interp(pos[:, 1], rows, z))
        result['normals'] = _normals(pos, faces)
    return result
