"""Bind a two-sided fabric pattern with independently painted lining."""
import numpy as np

from .image_volume import _normals


def _fabric_chart(image, pixels, unit, shape):
    if pixels is None:
        return image, unit
    # A garment can share a large texture sheet with other items. Pack only
    # its referenced texels and preserve the chart at source resolution.
    xy = np.asarray(pixels, dtype=float)
    if xy.shape != (*shape, 2) or not np.isfinite(xy).all():
        raise ValueError('Fabric pixel coordinates must match the cloth grid')
    xy = xy.reshape(-1, 2)
    size = np.array(image.shape[1::-1])
    if (xy < 0).any() or (xy >= size).any():
        raise ValueError('Fabric coordinates fall outside the texture sheet')
    x, y = np.maximum(0, np.floor(xy.min(axis=0)).astype(int) - 1)
    end_x, end_y = np.minimum(size, np.ceil(xy.max(axis=0)).astype(int) + 2)
    chart = image[y:end_y, x:end_x].copy()
    return chart, (xy + .5 - [x, y]) / [end_x - x, end_y - y]


def sleeve_clearance(parts, regions, rest, meters):
    """Measure the torso and both sleeves before the arms rotate into the T pose."""
    pairs = list(zip(parts, regions, strict=True))
    panels = [region['positions'] for part, region in pairs if part.get('sleeveClearance')]
    if not panels:
        return None
    torso = np.concatenate(panels) - rest['chest']
    if any(p.get('sleeveClearance') and p.get('surface') == 'cutout' for p in parts):
        # A sheet carries the chest, flared hem and side attachments together.
        # Limit its envelope to the depth in reach and the shoulder sockets.
        shoulders = [rest[side+'UpperArm']-rest['chest'] for side in ('left','right')]
        wrists = [rest[side+'Hand']-rest['chest'] for side in ('left','right')]
        band = (torso[:,1]>=min(s[1] for s in shoulders)) & (torso[:,1]<=max(w[1] for w in wrists))
        radius = max(torso[band,2].max(initial=0.), *(abs(s[0]) for s in shoulders))
    else:
        radius = np.linalg.norm(torso[:, [0, 2]], axis=1).max()
    if radius <= 0:
        raise ValueError('sleeveClearance needs a front panel with measurable width or depth')
    arms = []
    for side in ('left', 'right'):
        lower = side+'LowerArm'
        sleeves = [region['positions'] for part, region in pairs
                   if lower in part['bones'] and (side+'UpperArm' in part['bones'] or side+'Hand' not in part['bones'])]
        if not sleeves:
            raise ValueError(f'sleeveClearance needs a sleeve bound to {lower}')
        points = np.concatenate(sleeves)-rest[lower]
        axis = rest[side+'Hand']-rest[lower]
        along = (points @ axis)/(axis @ axis)
        widths = np.linalg.norm(points-along[:, None]*axis, axis=1)
        # A flared sleeve can be much wider near the elbow than at the wrist.
        # Fill gaps in sparse grids from adjacent measured cross sections.
        stations = np.linspace(0., 1., 6)
        radii = np.array([widths[np.abs(along-t) <= .1].max(initial=0.) for t in stations])
        measured = radii > 0
        if not measured.any():
            raise ValueError(f'No sleeve cross sections between {lower} and the wrist')
        profile = np.interp(stations, stations[measured], radii[measured])
        arms.append((meters * (profile + .05*np.linalg.norm(axis))).tolist())
    return dict(radius=float(meters*radius), arms=arms)


def build_fabric(grid, normal_hint, outside, lining, support, *, fabric_pixels=None, lining_pixels=None,
                 cuff_reveal=None, joints=None):
    points = np.asarray(grid, dtype=float)
    if points.ndim != 3 or points.shape[2] != 3 or min(points.shape[:2]) < 2 or not np.isfinite(points).all():
        raise ValueError('A fabric pattern requires a rectangular grid of registered XYZ points')
    if cuff_reveal is not None:
        # Open the hem around each forearm in the registered image plane.
        # Split panels share the same joint coordinates at their seam.
        hem = points[-1, :, 1]
        span = hem-points[0, :, 1]
        if not 0 <= cuff_reveal <= 1 or np.any(span <= 0):
            raise ValueError('cuffReveal needs a fraction from 0 to 1 and a top-to-bottom cloth grid')
        rise = np.zeros_like(hem)
        for side in ('left', 'right'):
            wrist = joints[side+'Hand'][:2]
            arm = joints[side+'LowerArm'][:2]-wrist
            centre = wrist + cuff_reveal*arm
            radius = .8*np.linalg.norm(arm)
            if radius > 0:
                distance = (points[-1, :, 0]-centre[0])/radius
                arch = np.maximum(0., 1.-distance**2)**2
                rise = np.maximum(rise, (hem-centre[1])*arch)
        # Limit the slope so even a short pattern cannot fold back on itself.
        v = np.clip((points[:, :, 1]-points[0, :, 1])/span, 0., 1.)
        points = points.copy()
        points[:, :, 1] -= np.minimum(rise, .45*span)*v**2

    rows, columns = points.shape[:2]
    vertices = points.reshape(-1, 3)
    index = np.arange(len(vertices)).reshape(rows, columns)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
    faces = np.stack((a, b, d, b, c, d), axis=-1).reshape(-1, 3)
    n = _normals(vertices, faces)
    if np.dot(n.mean(axis=0), normal_hint) < 0:
        faces = faces[:, ::-1]
        n = -n
    uv = np.stack(np.meshgrid(np.linspace(0., 1., columns), np.linspace(0., 1., rows)), axis=-1).reshape(-1, 2)
    outside, front_uv = _fabric_chart(outside, fabric_pixels, uv, (rows, columns))
    lining, back_uv = _fabric_chart(lining, lining_pixels, uv, (rows, columns))
    return dict(positions=np.vstack((vertices, vertices)), normals=np.vstack((n, -n)),
                triangles=np.vstack((faces, faces[:, ::-1] + len(vertices))), support=support,
                uv=np.vstack((front_uv, back_uv)), face_material=np.repeat([0, 1], len(faces)),
                front_rgba=outside, back_rgba=lining)
