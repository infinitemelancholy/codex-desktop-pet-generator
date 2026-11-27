"""Check ownership proposals and explicit rig binding of unresolved pixels."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))

from petgen.compact import build_compact_mesh
from petgen.rig import build_rig
from petgen.segmentation import _compose_owners, _load_owner_corrections
from petgen.semantics import parse_descriptor


class SegmentationTest(unittest.TestCase):
    def test_relative_joint_follows_one_visible_cross_section(self):
        part = dict(id="limb", name="Limb", kind="limb", owner=7, box=[0, 0, 1, 1],
                    positivePoints=[[.5, .5]])
        anchor = {"part": "limb", "at": [.5, .5, .1]}
        descriptor = dict(imageSize=[16, 12], parts=[part],
                          joints=[dict(name="joint", position=anchor)])
        proposal = parse_descriptor(descriptor)['jointPixels'][0]
        self.assertEqual(proposal['basis'], 'prompt-box')
        for top, left, width in [(1, 2, 3), (5, 5, 6)]:
            owners = np.zeros((12, 16), dtype=np.int32)
            owners[0, 0] = 7
            alpha = np.full_like(owners, 255)
            alpha[0, 0] = 0
            for offset in range(5):
                start = left + offset
                owners[top + offset, start:start + width] = 7
            joint = parse_descriptor(descriptor, owner_mask=owners, source_alpha=alpha)['jointPixels'][0]
            self.assertEqual(joint['basis'], 'visible-part-row')
            np.testing.assert_allclose(joint['position'], [left + 2 + (width - 1) / 2, top + 2, 1.2])
            alpha[top + 2, left + 3] = 0
            with self.assertRaisesRegex(ValueError, 'ambiguous or occluded'):
                parse_descriptor(descriptor, owner_mask=owners, source_alpha=alpha)
        with self.assertRaisesRegex(ValueError, 'no visible pixels'):
            parse_descriptor(descriptor, owner_mask=np.zeros_like(owners))

    def test_overlap_remains_unassigned_and_can_bind_explicitly(self):
        rgba = np.full((1, 5, 4), 255, dtype=np.uint8)
        rgba[0, 0, 3] = 0
        rgba[0, 2, 3] = 96
        parts = [dict(id=f"part-{owner}", name=f"Part {owner}", kind="part", owner=owner,
                      box=[0, 0, 1, 1], positivePoints=[[.3 + index * .4, .5]])
                 for index, owner in enumerate((7, 21))]
        masks = [dict(mask=np.array([mask], dtype=bool), area=sum(mask), score=.95)
                 for mask in ([0, 1, 1, 0, 0], [0, 0, 1, 1, 0])]
        owners, preview, counts, details = _compose_owners(rgba, parts, masks)
        np.testing.assert_array_equal(owners, [[0, 7, 0, 21, 0]])
        self.assertEqual(owners.dtype, np.int32)
        self.assertEqual(preview.size, (10, 1))
        self.assertEqual(counts, dict(backgroundPixels=1, foregroundPixels=4, assignedPixels=2,
                                      unclaimedPixels=1, overlapPixels=1))
        self.assertEqual([part["overlapPixels"] for part in details], [1, 1])

        descriptor = dict(imageSize=[5, 1], parts=parts, joints=[
            dict(name="root", parent=None, position=[.3, .5, 0], owners=[7]),
            dict(name="tail", parent="root", position=[.7, .5, 0], owners=[21]),
        ])
        mesh = build_compact_mesh(rgba, owners)
        with self.assertRaisesRegex(ValueError, "Every vertex owner"):
            build_rig(mesh, parse_descriptor(descriptor)["rigDescriptor"])

        descriptor["joints"][0]["owners"].append(0)
        rig = build_rig(mesh, parse_descriptor(descriptor)["rigDescriptor"])
        unassigned = mesh["vertex_owners"] == 0
        np.testing.assert_array_equal(rig["skin_joints"][unassigned, 0], 0)
        np.testing.assert_array_equal(rig["skin_weights"][unassigned, 0], 1)

        descriptor["joints"][0]["owners"].append(999)
        with self.assertRaisesRegex(ValueError, "root.owners"):
            parse_descriptor(descriptor)
        descriptor["parts"][0]["owner"] = 0
        with self.assertRaisesRegex(ValueError, "positive signed-32-bit owner"):
            parse_descriptor(descriptor)

    def test_reviewed_patches_leave_other_pixels_and_raw_counts_unchanged(self):
        rgba = np.full((1, 5, 4), 255, dtype=np.uint8)
        rgba[0, 0, 3] = 0
        parts = [dict(id="head", name="Head", kind="part", owner=7),
                 dict(id="tail", name="Tail", kind="part", owner=21)]
        masks = [dict(mask=np.array([mask], dtype=bool), area=sum(mask), score=.95)
                 for mask in ([0, 1, 1, 0, 0], [0, 0, 1, 1, 0])]
        source_sha256 = "a" * 64
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            for name, levels in (("tail", [255, 0, 255]), ("clear", [255]), ("head", [255, 255])):
                Image.fromarray(np.array([levels], dtype=np.uint8)).save(root / f"{name}.png")
            recipe = root / "corrections.json"
            patches = [dict(partId="tail", mask="tail.png", offset=[2, 0]),
                       dict(partId=None, mask="clear.png", offset=[3, 0]),
                       dict(partId="head", mask="head.png")]
            document = dict(schema="petgen-owner-corrections-v1", sourceSha256=source_sha256, patches=patches)
            recipe.write_text(json.dumps(document), encoding="utf8")
            correction, provenance = _load_owner_corrections(recipe, source_sha256, parts, rgba[:, :, 3] > 0)
            self.assertEqual(provenance["patches"][-1]["ignoredTransparentPixels"], 1)
            final, image, counts, details = _compose_owners(rgba, parts, masks, correction)
            np.testing.assert_array_equal(final, [[0, 7, 21, 0, 21]])
            self.assertEqual(image.size, (15, 1))
            self.assertEqual(counts["rawPrediction"]["overlapPixels"], 1)
            self.assertEqual(counts["rawPrediction"]["unclaimedPixels"], 1)
            self.assertEqual(counts["overlapPixels"] + counts["unclaimedPixels"], 0)
            self.assertEqual(counts["clearedPixels"], 1)
            self.assertEqual(counts["editedPixels"], 4)
            self.assertEqual(counts["changedOwnerPixels"], 3)
            self.assertEqual(details[1]["rawAssignedPixels"], 1)
            self.assertEqual(details[1]["assignedPixels"], 2)

            with self.assertRaisesRegex(ValueError, "selected source SHA-256"):
                _load_owner_corrections(recipe, "b" * 64, parts, rgba[:, :, 3] > 0)
            patches[-1]["offset"] = [1, 0]
            recipe.write_text(json.dumps(document), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "overlaps another correction"):
                _load_owner_corrections(recipe, source_sha256, parts, rgba[:, :, 3] > 0)
