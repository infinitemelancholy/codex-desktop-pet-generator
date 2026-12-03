from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.motion_bounds import derive_solo_render_bounds


def test_solo_motion_envelope_fits_between_source_keys_without_shrinking_designed_edges():
    # The arm points down halfway through its sweep; neither source key reaches that height.
    vertices = np.asarray([[4.5, 11, 0], [4.5, 4, 0]], dtype=float)
    rig = {'joint_parents': np.asarray([-1]), 'joint_rest': np.asarray([[4.5, 4, 0.]]),
           'joint_offsets': np.asarray([[4.5, 4, 0.]]), 'skin_joints': np.zeros((2, 4), dtype=int),
           'skin_weights': np.asarray([[1., 0, 0, 0], [1., 0, 0, 0]])}
    frames = []
    for i, angle in enumerate((-60, 60)):
        rotation = Rotation.from_euler('z', angle, degrees=True).as_matrix()
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = [4.5, 7.75, 0]
        frames.append({'jointMatrices': [matrix.T.reshape(-1).tolist()], 'localRotations': [rotation.tolist()],
                       'sourceFrameId': str(i)})
    clip = {'sampleMode': 'source-continuous', 'frames': frames}
    original = [-10, -2, 20, 12]
    actual = derive_solo_render_bounds({'positions': vertices}, rig, {'dance.probe': clip}, (10, 18), original)
    assert actual == [-10, -2, 20, 17]
    frames[1]['interpolationBreakBefore'] = True
    assert derive_solo_render_bounds({'positions': vertices}, rig, {'dance.probe': clip}, (10, 18), original) is None


def test_solo_motion_envelope_uses_mesh_radius_and_keeps_empty_morph_channels_usable():
    vertices = np.asarray([[4.5, 4., 0], [4.5, 4., 11], [4.5, 4., 11]])
    rig = {'joint_parents': np.asarray([-1]), 'joint_rest': np.asarray([[4.5, 4, 0.]]),
           'joint_offsets': np.asarray([[4.5, 4, 0.]]), 'skin_joints': np.zeros((3, 4), dtype=int),
           'skin_weights': np.asarray([[1., 0, 0, 0]] * 3)}
    matrix = np.eye(4)
    matrix[:3, 3] = rig['joint_rest'][0]
    frame = {'jointMatrices': [matrix.T.reshape(-1).tolist()], 'expression': {'smile': 1.}}
    morphs = {'channels': {'smile': {'indices': [], 'deltas': []}}}
    box = derive_solo_render_bounds({'positions': vertices}, rig, {'idle': {'frames': [frame]}}, (10, 12),
                                    expression_morphs=morphs)
    assert box == [-7, 0, 17, 12]



def test_compiled_support_raises_only_the_named_grounded_actions():
    vertices = np.asarray([[4.5, 3., 0], [4.5, 15., 0]])
    rig = {'joint_parents': np.asarray([-1]), 'joint_rest': np.asarray([[4.5, 4., 0.]]),
           'joint_offsets': np.asarray([[4.5, 4., 0.]]), 'skin_joints': np.zeros((2, 4), dtype=int),
           'skin_weights': np.asarray([[1., 0, 0, 0]] * 2)}
    matrix = np.eye(4)
    matrix[:3, 3] = rig['joint_rest'][0] + [0, 1, 0]
    clip = {'frames': [{'jointMatrices': [matrix.T.reshape(-1).tolist()]}]}
    mesh = {'positions': vertices, 'vertex_owners': np.asarray([1, 7])}
    ground = {'floorY': 11., 'shoeOwners': [7], 'groundedActions': ['idle']}
    args = (mesh, rig, {'idle': clip}, (10, 20))
    assert derive_solo_render_bounds(*args, transition_ground=ground) == [0, -2, 10, 20]
    ground['groundedActions'] = []
    assert derive_solo_render_bounds(*args, transition_ground=ground) is None
