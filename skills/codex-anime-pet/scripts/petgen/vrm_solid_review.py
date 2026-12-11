"""Measure probe vertices inside a selected closed, posed VRM surface."""
from base64 import b64decode
import json
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .vrm_library import motion_for, verify
from .vrm_part_review import OPEN_PLAYER, SET_CLOCK, _review_page


READ_SLOTS = """(ids) => {
  const encode = array => {
    const bytes = new Uint8Array(array.buffer);
    let data = '';
    for (let i = 0; i < bytes.length; i += 16384)
      data += String.fromCharCode(...bytes.subarray(i, i + 16384));
    return btoa(data);
  };
  reviewPlayer.active.vrm.scene.updateMatrixWorld(true);
  return ids.map(id => {
    const slot = reviewSlots[id];
    if (!slot) throw new Error('Unknown material slot ' + id);
    const { mesh, material, renderGroups } = slot;
    const geo = mesh.geometry;
    const vertex = geo.getAttribute('position');
    const count = geo.index?.count ?? vertex.count;
    const indices = [];
    const points = [];
    const used = new Map();
    const point = mesh.position.clone();
    for (const group of renderGroups ?? [{start:0, count}]) {
      const start = Math.max(group.start, geo.drawRange.start);
      const end = Math.min(group.start + group.count, geo.drawRange.start + geo.drawRange.count);
      for (let i = start; i < end; i++) {
        const source = geo.index ? geo.index.getX(i) : i;
        if (!used.has(source)) {
          used.set(source, used.size);
          mesh.getVertexPosition(source, point).applyMatrix4(mesh.matrixWorld);
          points.push(point.x, point.y, point.z);
        }
        indices.push(used.get(source));
      }
    }
    return {id, name:material.name, positions:encode(new Float32Array(points)),
            indices:encode(new Uint32Array(indices))};
  });
}"""


def squared_surface_distance(point, triangles):
    """Return the minimum squared distance to the interiors and edges of these triangles."""
    a = triangles[:, 0]
    normal = np.cross(triangles[:, 1] - a, triangles[:, 2] - a)
    normal_sq = np.einsum('ij,ij->i', normal, normal)
    plane = np.einsum('ij,ij->i', point - a, normal)
    signed_factor = np.divide(plane, normal_sq, out=np.zeros_like(plane), where=normal_sq > 0)
    projected = point - signed_factor[:, None] * normal
    interior = normal_sq > 0
    best = np.inf
    for j in range(3):
        start = triangles[:, j]
        edge = triangles[:, (j + 1) % 3] - start
        interior &= np.einsum('ij,ij->i', np.cross(edge, projected - start), normal) >= 0
        denom = np.einsum('ij,ij->i', edge, edge)
        along = np.einsum('ij,ij->i', point - start, edge)
        position = np.clip(np.divide(along, denom, out=np.zeros_like(along), where=denom > 0), 0, 1)
        delta = point - start - position[:, None] * edge
        best = min(best, np.einsum('ij,ij->i', delta, delta).min())
    if interior.any():
        best = min(best, (plane[interior] * signed_factor[interior]).min())
    return max(0.0, best)


def solid_depth(triangles, probes):
    """Use oriented solid angles to test inclusion even for a fully enclosed probe."""
    triangles = np.asarray(triangles, dtype=float)
    probes = np.unique(probes, axis=0)
    if not len(triangles) or not len(probes):
        raise ValueError('Choose a rendered solid and probe with geometry')
    vertices, ids = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    balance = np.bincount(inverse.ravel(), weights=np.where(edges[:, 0] < edges[:, 1], 1, -1))
    if np.any(counts != 2) or np.any(balance != 0):
        raise ValueError('The solid selection must form a closed, consistently oriented surface')
    graph = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(vertices), len(vertices)))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError('Select one connected solid surface at a time')
    points = probes[((probes >= vertices.min(axis=0)) & (probes <= vertices.max(axis=0))).all(axis=1)]
    centers = triangles.mean(axis=1)
    tree = cKDTree(centers)
    radius = np.linalg.norm(triangles - centers[:, None], axis=2).max()
    depths = []
    batch = max(1, min(16, 250000 // len(triangles)))
    for i in range(0, len(points), batch):
        group = points[i:i+batch]
        vectors = triangles[None] - group[:, None, None, :]
        a, b, c = (vectors[:, :, j] for j in range(3))
        an, bn, cn = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
        determinant = np.einsum('ijk,ijk->ij', a, np.cross(b, c))
        denominator = (an*bn*cn + np.einsum('ijk,ijk->ij', a, b)*cn +
                       np.einsum('ijk,ijk->ij', b, c)*an + np.einsum('ijk,ijk->ij', c, a)*bn)
        angle = 2*np.arctan2(determinant, denominator).sum(axis=1)
        for point in group[np.abs(angle) > 2*np.pi]:
            nearest, _ = tree.query(point)
            # A closer face's center cannot lie farther away than this bound.
            candidates = tree.query_ball_point(point, np.nextafter(nearest + radius, np.inf))
            distance = np.sqrt(squared_surface_distance(point, triangles[candidates]))
            if distance > 1e-8:
                depths.append(float(distance * 1000))
    return dict(probeVertices=len(probes), insideVertices=len(depths), solidTriangles=len(faces),
                maxPenetrationMm=max(depths, default=0.),
                medianInsideDepthMm=float(np.median(depths)) if depths else 0.)


def review(library, revision, outfit, action, times, solid_slots, probe_slots, output=None):
    library = Path(library).resolve()
    if output and Path(output).resolve().is_relative_to(library):
        raise ValueError('Save evidence outside the frozen library')
    if not times or any(not isfinite(t) or t < 0 for t in times):
        raise ValueError('Supply finite, nonnegative times')
    if not solid_slots or not probe_slots or set(solid_slots) & set(probe_slots):
        raise ValueError('Choose distinct solid and probe material slots')
    ids = list(dict.fromkeys([*solid_slots, *probe_slots]))
    if min(ids) < 0:
        raise ValueError('Material slot IDs must be nonnegative')
    base, manifest = verify(library, revision)
    model = manifest['outfits'][outfit]['model']
    motion = motion_for(manifest['actions'][action], outfit)
    report = dict(revision=revision, outfit=outfit, action=action, modelSha256=model['sha256'],
                  motionSha256=motion['sha256'], solidSlots=sorted(set(solid_slots)), probeSlots=sorted(set(probe_slots)), poses=[])
    with _review_page(base) as page:
        if page.evaluate(OPEN_PLAYER, outfit)['modelSha256'] != model['sha256']:
            raise ValueError('The player loaded a different outfit')
        for time in times:
            state = page.evaluate(SET_CLOCK, dict(name=action, time=time))
            if state['motionSha256'] != motion['sha256'] or abs(state['time']-time) > 1e-6:
                raise ValueError('The player loaded a different pose')
            shells, probe = [], []
            for slot in page.evaluate(READ_SLOTS, ids):
                position = np.frombuffer(b64decode(slot['positions']), dtype='<f4').reshape(-1, 3)
                indices = np.frombuffer(b64decode(slot['indices']), dtype='<u4')
                if slot['id'] in solid_slots:
                    shells.append(position[indices.reshape(-1, 3)])
                else:
                    probe.append(position)
            pose = solid_depth(np.concatenate(shells), np.concatenate(probe))
            report['poses'].append(dict(time=time, **pose))
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
