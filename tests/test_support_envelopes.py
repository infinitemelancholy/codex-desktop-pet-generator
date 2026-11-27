import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.support import solve_body_support


class GroundContactEnvelopeTest(unittest.TestCase):
    def setUp(self):
        self.mesh = dict(
            positions=np.array([[0., 0, 0], [1., 0, 0], [0., 0, 1],
                                [-1., .5, 0], [1., .5, 0], [0., .75, 1]]),
            triangles=np.array([[0, 1, 2], [3, 4, 5]]),
            vertex_owners=np.array([0, 0, 0, 1, 1, 1]),
        )
        self.rig = dict(
            joint_names=["root", "foot"], joint_parents=np.array([-1, 0]),
            joint_rest=np.array([[0., 0, 0], [0., .5, 0]]),
            joint_offsets=np.array([[0., 0, 0], [0., .5, 0]]),
            skin_joints=np.array([[0], [0], [0], [1], [1], [1]]),
            skin_weights=np.ones((6, 1)),
        )
        self.specification = dict(
            ground=dict(point=[0, 0, 0], up=[0, 1, 0]),
            anchors=dict(body=dict(face=0, barycentric=[1, 0, 0])),
            regions=dict(body=dict(owners=[0]), foot=dict(owners=[1])),
            controls=[],
        )
        self.hold = dict(anchorId="body", state="hold", constraintKind="support")
        self.envelope = dict(anchorId="sole", vertexIds=[3, 4, 5])

    def solve(self, *, pitch=0., specification=None, request=None):
        c, s = math.cos(pitch), math.sin(pitch)
        local = np.array([np.eye(3), [[c, -s, 0], [s, c, 0], [0, 0, 1]]])
        return solve_body_support(
            self.mesh, self.rig, local, np.zeros(3),
            [self.hold if request is None else request],
            self.specification if specification is None else specification,
        )

    def test_rolling_support_switches_the_actual_ground_vertex(self):
        specification = dict(self.specification, groundContactEnvelopes=[self.envelope])
        for pitch, vertex in ((math.pi / 6, 3), (-math.pi / 6, 4)):
            with self.subTest(pitch=pitch):
                pose = self.solve(pitch=pitch, specification=specification)
                evidence = pose["evidence"]
                rolling = evidence["anchors"][1]
                self.assertTrue(evidence["bodySupportPassed"])
                self.assertTrue(evidence["bodySupportPathPassed"])
                self.assertEqual(rolling["registeredVertex"], vertex)
                self.assertEqual(rolling["contactVertexIds"], [vertex])
                self.assertEqual(rolling["penetratingVertexIds"], [])
                np.testing.assert_array_equal(rolling["worldPosition"], pose["positions"][vertex])

    def test_elevated_envelope_passes_the_path_without_support_contact(self):
        envelope = dict(self.envelope, targetGroundDistance=.15)
        specification = dict(self.specification, groundContactEnvelopes=[envelope])
        evidence = self.solve(pitch=math.asin(.35), specification=specification)["evidence"]
        self.assertTrue(evidence["bodySupportPathPassed"])
        self.assertTrue(evidence["groundContactEnvelopesPassed"])
        self.assertFalse(evidence["bodySupportPassed"])
        rolling = evidence["anchors"][1]
        self.assertAlmostEqual(rolling["signedGroundGap"], .15)
        self.assertFalse(rolling["isSupportContact"])
        self.assertEqual(rolling["contactVertexIds"], [])

    def test_registered_envelope_drives_a_solver_control_outside_the_rigid_floor(self):
        specification = dict(
            self.specification,
            floorOwners=[0],
            groundContactEnvelopes=[self.envelope],
            controls=[dict(joint="foot", axis=[0, 0, 1], limits=[0, .8])],
        )
        authored = self.solve(pitch=.2)
        solved = self.solve(pitch=.2, specification=specification)
        self.assertGreater(authored["positions"][3, 1], .2)
        self.assertTrue(solved["evidence"]["bodySupportPassed"])
        self.assertAlmostEqual(solved["positions"][3, 1], 0., delta=1e-4)
        np.testing.assert_allclose(solved["positions"][:3], authored["positions"][:3], atol=1e-4)

    def test_fixed_anchor_behavior_and_envelope_validation(self):
        fixed = self.solve(pitch=math.pi / 6)
        empty = self.solve(pitch=math.pi / 6, specification=dict(self.specification, groundContactEnvelopes=[]))
        np.testing.assert_array_equal(fixed["positions"], empty["positions"])
        self.assertTrue(fixed["evidence"]["bodySupportPassed"])
        self.assertEqual([row["anchorId"] for row in fixed["evidence"]["anchors"]], ["body"])
        request = dict(self.hold, state="release", targetGroundDistance=.05)
        released = self.solve(request=request)["evidence"]
        self.assertTrue(released["bodySupportPathPassed"])
        self.assertFalse(released["bodySupportPassed"])
        self.assertAlmostEqual(released["anchors"][0]["signedGroundGap"], .05, places=4)

        for invalid in (dict(vertexIds=[]), dict(vertexIds=[1.5]), dict(vertexIds=[-1]),
                        dict(vertexIds=[6]), dict(targetGroundDistance=-1.), dict(targetGroundDistance=math.nan)):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Ground contact envelope"):
                envelope = dict(self.envelope, **invalid)
                self.solve(specification=dict(self.specification, groundContactEnvelopes=[envelope]))
