"""Construct a connected palm, wrist, thumb and four fingers from rest landmarks."""
import numpy as np
from skimage.measure import marching_cubes

from .image_volume import _normals


def build_hand(form, rest, footprint):
    wrist = rest[form['wrist']]
    tip = np.asarray(form['tip'], dtype=float)
    direction = tip - wrist
    length = np.linalg.norm(direction)
    width = float(form['palmWidth'])
    if not np.isfinite(length + width) or min(length, width) <= 0:
        raise ValueError('A hand needs separate wrist and fingertip points and a positive palm width')
    direction /= length
    transverse = np.cross(direction, [0., 0., 1.])
    if np.linalg.norm(transverse) < 1e-6:
        transverse = np.cross(direction, [0., 1., 0.])
    transverse /= np.linalg.norm(transverse)
    transverse *= np.sign(form['thumbSide'])
    normal_axis = np.cross(transverse, direction)
    if normal_axis[2] < 0:
        normal_axis = -normal_axis

    step = .026
    lower = np.array([-.77, -.38, -.34])
    axes = [np.arange(a, b, step) for a, b in zip(lower, [.95, 1.14, .35])]
    x, y, z = np.meshgrid(*axes, indexing='ij')
    def oval(cx, cy, cz, rx, ry, rz):
        return (np.sqrt(((x-cx)/rx)**2 + ((y-cy)/ry)**2 + ((z-cz)/rz)**2) - 1.) * min(rx, ry, rz)
    def join(a, b, blend):
        h = np.maximum(blend - np.abs(a-b), 0.) / blend
        return np.minimum(a, b) - h*h*blend*.25
    def finger(x0, y0, x1, y1, rx, rz):
        dx, dy = x1-x0, y1-y0
        t = np.clip(((x-x0)*dx + (y-y0)*dy)/(dx*dx+dy*dy), 0., 1.)
        return (np.sqrt(((x-x0-t*dx)/rx)**2 + ((y-y0-t*dy)/(.72*rx))**2
                        + ((z-.025*t)/rz)**2) - 1.) * min(rx, rz)
    field = join(oval(0., .33, 0., .47, .34, .155), oval(-.02, .018, 0., .26, .32, .125), .06)
    for lateral, finish, spread in [(-.33, .79, -.055), (-.12, .91, -.015), (.10, .94, .01), (.31, .85, .04)]:
        field = join(field, finger(lateral, .45, lateral+spread, finish, .116, .082), .042)
    field = join(field, finger(.30, .22, .63, .58, .13, .094), .07)
    vertices, faces, _, _ = marching_cubes(field.astype('f4'), level=0., spacing=(step, step, step))
    local = vertices + lower
    xyz = (wrist + local[:, :1]*width*transverse + local[:, 1:2]*length*direction
           + local[:, 2:3]*width*normal_axis)
    normals = _normals(xyz, faces)
    if np.sum((xyz-xyz.mean(axis=0))*normals) < 0.:
        faces = faces[:, ::-1]
        normals = -normals
    mapping = np.column_stack(((local[:, 0]+.77)/1.72, (local[:, 1]+.38)/1.52)).clip(0., 1.)
    color = np.asarray(form['skin'], dtype=float)
    gy, gx = np.mgrid[0:96,0:96] / 95.
    warmth = .36*(2.*gx-.9)**2 + .30*gy + .18*np.cos(gy*5.)**2
    paint = np.empty((96, 96, 4), dtype=np.uint8)
    paint[:, :, :3] = np.clip(color[None,None,:]-warmth[:,:,None]*[4.,18.,19.], 0., 255.)
    paint[:, :, 3] = 255
    side = ((normals[faces].mean(axis=1) @ normal_axis) < 0.).astype(np.uint8)
    weight = np.clip((local[:, 1]+.24)/.37, 0., 1.)
    return dict(positions=xyz, normals=normals, triangles=faces, uv=mapping, face_material=side,
                front_rgba=paint, back_rgba=paint, support=footprint, fit_to_front=False,
                joint_blend=weight*weight*(3.-2.*weight))
