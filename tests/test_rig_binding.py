from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.rig import _binding_unknown_weight_continuation, build_rig


class BindingContinuationTest(unittest.TestCase):
    def test_preserves_padded_boundary_and_unanchored_weights(self):
        mesh = {
            "triangles": np.array([[0, 1, 2], [3, 4, 5]]),
            "vertex_owners": np.array([1, 2, 0, 0, 0, 0]),
        }
        joints = np.array([
            [0, 0, 0, 0], [3, 2, 0, 1], [1, 0, 0, 0],
            [1, 0, 0, 0], [0, 0, 0, 0], [4, 0, 0, 0],
        ])
        weights = np.array([
            [1., 0., 0., 0.], [.25, .75, 0., 0.], [1., 0., 0., 0.],
            [1., 0., 0., 0.], [1., 0., 0., 0.], [1., 0., 0., 0.],
        ])
        with np.errstate(divide="raise", invalid="raise"):
            actual_joints, actual_weights = _binding_unknown_weight_continuation(mesh, joints, weights, 5)
        untouched = [0, 1, 3, 4, 5]
        np.testing.assert_array_equal(actual_joints[untouched], joints[untouched])
        np.testing.assert_array_equal(actual_weights[untouched], weights[untouched])
        np.testing.assert_array_equal(actual_joints[2], [0, 2, 3, 1])
        np.testing.assert_allclose(actual_weights[2], [.5, .375, .125, 0.])

    def test_region_anchors_bind_only_selected_owner_and_preserve_outside_weights(self):
        mesh = {
            "positions": np.array([[1., 1., 0.], [2., 1., 0.], [1., 2., 0.], [8., 8., 0.]]),
            "triangles": np.array([[0, 1, 2], [1, 2, 3]]),
            "vertex_owners": np.array([1, 1, 2, 1]),
            "texture": np.zeros((10, 10, 4)),
        }
        descriptor = {
            "joints": [
                {"name": "root", "position": [.1, .1, 0.]},
                {"name": "limb", "parent": "root", "position": [.8, .8, 0.]},
            ],
            "ownerJointWeights": {"1": {"root": 1.}, "2": {"root": 1.}},
        }
        bounds = [[0., 0., -.1], [.4, .4, .1]]
        baseline = build_rig(mesh, descriptor)
        legacy = build_rig(mesh, {**descriptor, "bindingWeightRegions": [bounds]})
        rebound = build_rig(mesh, {**descriptor, "bindingWeightRegions": {
            "bounds": [bounds], "fidelity": 2.,
            "anchors": [{"owner": 1, "joint": "limb", "bounds": bounds}],
        }})
        np.testing.assert_allclose(legacy["skin_weights"], baseline["skin_weights"])
        np.testing.assert_array_equal(rebound["skin_joints"][:2, 0], [1, 1])
        limb_weights = (rebound["skin_weights"] * (rebound["skin_joints"] == 1)).sum(axis=1)
        self.assertLess(limb_weights[2], min(limb_weights[:2]))
        np.testing.assert_array_equal(rebound["skin_joints"][3], baseline["skin_joints"][3])
        np.testing.assert_array_equal(rebound["skin_weights"][3], baseline["skin_weights"][3])
        np.testing.assert_allclose(rebound["skin_weights"].sum(axis=1), 1.)
