"""Opt-in lower-leg articulation on the shared multiview binding mesh."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


def bind_foot_interiors(mesh, rig, specification):
    """Blend a root-bound foot into its named hip, knee and ankle chain.

    The specification maps positive face owner IDs to a chain and a normalized
    distalWeight. The mesh's triangles refer to shared physical vertices in
    render-face order. The caller expands weights back to material corners.
    """
    if not isinstance(specification, dict) or not specification:
        raise ValueError('footSkinBindings requires a nonempty map of foot owners')
    names = {name: index for index, name in enumerate(rig['joint_names'])}
    parents = rig['joint_parents']
    rest = rig['joint_rest']
    points, faces = mesh['positions'], mesh['triangles']
    vertex_owners, face_owners = mesh['vertex_owners'], mesh['face_owners']
    parts = {}
    for owner, part in specification.items():
        if (not isinstance(owner, str) or not owner.isdecimal() or int(owner) <= 0
                or int(owner) in parts or not isinstance(part, dict)
                or set(part) != {'chain', 'distalWeight'}):
            raise ValueError('Foot binding owner requires a positive owner ID, chain and distalWeight')
        chain, strength = part['chain'], part['distalWeight']
        if (not isinstance(chain, list) or len(chain) != 3
                or any(not isinstance(name, str) or name not in names for name in chain)):
            raise ValueError('Foot binding chain requires three joint names')
        hip, knee, ankle = (names[name] for name in chain)
        if parents[knee] != hip or parents[ankle] != knee:
            raise ValueError('Foot binding requires a connected hip, knee and ankle chain')
        axis = rest[ankle, :2] - rest[hip, :2]
        if axis @ axis <= np.finfo(float).eps:
            raise ValueError('Foot binding chain requires distinct hip and ankle in rest XY')
        if type(strength) not in (int, float) or not 0. < strength <= 1.:
            raise ValueError('Foot binding distalWeight must be in (0, 1]')
        parts[int(owner)] = (hip, knee, ankle, axis, strength)

    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    first, last = edges[edges[:, 0] != edges[:, 1]].T
    lengths = np.linalg.norm(points[first] - points[last], axis=1)
    conductance = 1. / np.maximum(lengths, max(np.median(lengths) * .1, np.finfo(float).eps))
    graph = coo_matrix((np.tile(conductance, 2), (np.r_[first, last], np.r_[last, first])),
                       shape=(len(points), len(points))).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()

    material = mesh['known_faces'] | mesh.get('inferred_material_available', False)
    material |= mesh.get('back_known_faces', False) | mesh.get('inferred_back_material_available', False)
    old_ids, old_weights = rig['skin_joints'], rig['skin_weights']
    dense = np.zeros((len(points), len(names)))
    np.add.at(dense, (np.arange(len(points))[:, None], old_ids), old_weights)
    output = dense.copy()
    active = np.zeros(len(points), bool)

    for owner, (hip, knee, ankle, axis, strength) in parts.items():
        axial = (points[:, :2] - rest[hip, :2]) @ axis / (axis @ axis)
        owned = vertex_owners == owner
        owned[faces[(face_owners > 0) & (face_owners != owner)].ravel()] = False
        # Leave one edge of the shared interface and unsupported paint fixed.
        owned &= (graph @ ~owned) == 0
        owned[faces[~material].ravel()] = False
        selected = np.flatnonzero(owned & (axial > .25) & (degree > 0))
        distal = selected[axial[selected] >= 1.05]
        if not len(distal):
            continue
        _, components = connected_components(graph[selected][:, selected], directed=False, return_labels=True)
        attached = np.isin(components, components[axial[selected] >= 1.05])
        free = selected[attached & (axial[selected] < 1.05)]
        active[distal] = active[free] = True

        distal_knee = strength * np.where(axial[distal] < 1.25, 1., .7)
        output[distal] = (1. - strength) * dense[distal]
        output[distal, knee] += distal_knee
        output[distal, ankle] += strength - distal_knee
        if len(free):
            fixed = np.ones(len(points), bool)
            fixed[free] = False
            output[free] = spsolve(diags(degree[free]) - graph[free][:, free],
                                  graph[free][:, fixed] @ output[fixed])

    weighted = output[active].clip(min=0)
    ids = np.argsort(-weighted, axis=1, kind='stable')[:, :old_ids.shape[1]]
    weights = np.take_along_axis(weighted, ids, axis=1)
    final_ids, final_weights = old_ids.copy(), old_weights.copy()
    final_ids[active] = ids
    final_weights[active] = weights / weights.sum(axis=1, keepdims=True)
    return {**rig, 'skin_joints': final_ids, 'skin_weights': final_weights}
