"""Fit rest geometry to visible layer ownership and bake registered side pigments into its UVs."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .image_volume import _normals


def _chart(region, side):
    faces = region['triangles'][region['face_material'] == side]
    vertices = np.unique(faces)
    mask = region.get('support', region['front_rgba'][:, :, 3] >= 96)
    y, x = np.nonzero(mask)
    nearest = cKDTree(region['positions'][vertices, :2]).query(np.column_stack((x, y)))[1]
    return y, x, vertices[nearest]


def fit_front(parts, visible, height):
    """An observed front pixel identifies the surface that must be closest in its rest pose."""
    if not any(mask is not None for mask in visible):
        return
    shape = next(mask.shape for mask in visible if mask is not None)
    depths = np.full((len(parts), *shape), -np.inf, dtype=np.float32)
    for i, part in enumerate(parts):
        y, x, vertices = _chart(part, 0)
        depths[i,y,x] = part['positions'][vertices, 2]
    delta = []
    for i, owner in enumerate(visible):
        if owner is None:
            continue
        for j, other in enumerate(depths):
            if i == j or not parts[j].get('fit_to_front',True):
                continue
            contact = owner & np.isfinite(depths[i]) & np.isfinite(other)
            if contact.sum() < 8:
                continue
            diff = np.quantile(other[contact]-depths[i,contact], .75) + 1.
            delta.append((i,j,diff,min(1., np.sqrt(contact.sum())/20.)))
    if not delta:
        return
    first, second, gap, weight = np.array(delta).T
    first, second = first.astype(int), second.astype(int)
    def residual(x):
        return np.r_[weight*np.maximum(0.,gap-x[first]+x[second]),.12*x]
    # The registered side silhouette fixes physical depth. Front-layer conflicts
    # may adjust a seam but cannot move a whole measured limb past the torso.
    limits = height*np.array([.012 if part.get('measured_side') else .04 for part in parts])
    offset = least_squares(residual,np.zeros(len(parts)),bounds=(-limits,limits)).x
    depths += offset[:,None,None]
    owners = np.full(shape, -1, np.int32)
    for i, mask in enumerate(visible):
        if mask is not None:
            owners[mask & np.isfinite(depths[i])] = i
    yy, xx = np.indices(shape)
    front = depths[np.maximum(owners,0),yy,xx]
    for i, part in enumerate(parts):
        if not part.get('fit_to_front',True):
            continue
        xyz = part['positions']
        xyz[:, 2] += offset[i]
        hidden = (owners >= 0) & (owners != i) & np.isfinite(depths[i])
        if hidden.any():
            recess = np.zeros(shape)
            recess[hidden] = np.maximum(0.,depths[i,hidden]-front[hidden]+1.)
            # Ease the shift over a few image pixels while keeping front and rear joined.
            recess = gaussian_filter(recess, sigma=max(.8, height/270))
            xyz[:,2] -= np.minimum(limits[i],map_coordinates(recess,[xyz[:,1],xyz[:,0]],order=1,mode='nearest'))
        part['normals'] = _normals(xyz,part['triangles'])


def bake_side(region, side_image, origin_x):
    """Color each fixed material chart from its own registered side image where normals turn away."""
    for side, key in enumerate(('front_rgba','back_rgba')):
        y, x, vertices = _chart(region, side)
        z = region['positions'][vertices,2]
        normal = region['normals'][vertices]
        sx = np.rint(origin_x-z).astype(int)
        sample = side_image[y,np.clip(sx,0,side_image.shape[1]-1)]
        toward = np.abs(normal[:,0])
        face = np.abs(normal[:,2])
        blend = np.clip((toward-face+.10)/.65,0.,1.) * (sample[:,3]/255.)
        blend *= (sx >= 0) & (sx < side_image.shape[1])
        # Use smooth UV-space weights when two adjacent samples straddle a chart boundary.
        view = region[key].copy()
        values = view[y,x,:3]*(1.-blend[:,None])+sample[:,:3]*blend[:,None]
        view[y,x,:3] = np.rint(values).astype(np.uint8)
        region[key] = view


def seat_accessory(accessory, support, clearance):
    """Conform an attachment to the supporting front surface before skin binding."""
    nodes = np.unique(support['triangles'][support['face_material'] == 0])
    xyz = accessory['positions']
    surface = support['positions'][nodes]
    distances, nearest = cKDTree(surface[:,:2]).query(xyz[:,:2],k=min(6,len(surface)))
    weights = 1./np.maximum(.05,distances)**2
    z = np.sum(surface[nearest,2]*weights,axis=1)/weights.sum(axis=1)
    xyz[:,2] += z+clearance-np.median(xyz[:,2])
    accessory['normals'] = _normals(xyz,accessory['triangles'])


def seat_cuff(region, wrist, elbow, palm_width):
    """Bring the distal sleeve cross-sections onto the same rest wrist as the palm."""
    xyz = region['positions']
    axis = wrist-elbow
    t = (xyz-elbow) @ axis / (axis @ axis)
    end = t >= np.quantile(t, .98)
    center = (xyz[end].min(axis=0) + xyz[end].max(axis=0)) * .5
    blend = np.clip((t-.48)/max(.05,float(np.median(t[end]))-.48),0.,1.)
    blend = blend*blend*(3.-2.*blend)
    # Recover the wrist's depth when the side photograph contains an occluding hand.
    span = np.ptp(xyz[end, 2])
    zscale = min(1., palm_width*.80 / max(span, 1.))
    xyz[:, 2] += blend * (zscale-1.)*(xyz[:, 2]-center[2])
    xyz += blend[:, None] * (wrist-center)
    region['normals'] = _normals(xyz, region['triangles'])
