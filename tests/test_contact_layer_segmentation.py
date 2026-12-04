"""Contact prompts register separate visible source layers in the owner proposal."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))

from petgen.project import sha256
from petgen.segmentation import segment_project
from petgen.semantics import parse_descriptor


def descriptor():
    return dict(
        imageSize=[8, 1], joints=[dict(name="root", position=[.5, .5, 0])],
        parts=[
            dict(id="hair", name="Hair", kind="hair", owner=7, box=[0, 0, 1, 1],
                 positivePoints=[[.25, .5]], contactLayerPrompts=[
                     dict(box=[0, 0, .5, 1], positivePoints=[[.25, .5]], negativePoints=[[1, 1]]),
                     dict(box=[.25, 0, 1, 1], positivePoints=[[.625, .5]]),
                 ]),
            dict(id="face", name="Face", kind="head", owner=12, box=[0, 0, 1, 1],
                 positivePoints=[[.75, .5]]),
        ],
    )


class ContactLayerSegmentationTest(unittest.TestCase):
    def test_contact_prompts_use_normalized_part_coordinates(self):
        document = descriptor()
        first = parse_descriptor(document)["contactLayerSamPrompts"][0]
        self.assertEqual(first["owner"], 7)
        self.assertEqual(first["box"], [0, 0, 4, 1])
        self.assertEqual(first["points"], [[1.5, 0], [7.0, 0]])
        self.assertEqual(first["labels"], [1, 0])
        first_layer = document["parts"][0]["contactLayerPrompts"][0]
        first_layer["negativePoints"] = first_layer["positivePoints"]
        with self.assertRaisesRegex(ValueError, r"hair\.contactLayerPrompts\[0\].*contradictory"):
            parse_descriptor(document)
        document["parts"][0]["contactLayerPrompts"] = {}
        with self.assertRaisesRegex(ValueError, "contactLayerPrompts must be an array"):
            parse_descriptor(document)
        document = descriptor()
        document["parts"][0]["kind"] = "head"
        with self.assertRaisesRegex(ValueError, "contactLayerPrompts requires part kind hair"):
            parse_descriptor(document)

    def test_proposal_keeps_same_owner_layers_distinct_in_one_segmentation(self):
        predictions = (
            [0, 1, 1, 1, 1, 1, 0, 0],  # Hair
            [0, 0, 0, 0, 1, 0, 1, 0],  # Face, overlapping hair at x=4
            [1, 1, 1, 0, 1, 0, 0, 0],  # First strand
            [0, 0, 1, 1, 1, 1, 1, 0],  # Second strand
        )

        def predict(rgba, prompts, **options):
            masks = [np.array([mask], dtype=bool) & (rgba[:, :, 3] > 0)
                     for mask in predictions[:len(prompts)]]
            return dict(masks=[dict(mask=mask, area=int(mask.sum()), score=.9) for mask in masks],
                        checkpoint_sha256="fixture", device="cpu", elapsed_seconds=0,
                        peak_cuda_bytes=0, width=8, height=1)

        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            source = root / "source.png"
            rgba = np.full((1, 8, 4), 255, dtype=np.uint8)
            rgba[0, 0, 3] = 0
            Image.fromarray(rgba).save(source)
            reference = dict(id="image", characterId="character", outfitId="default",
                             imageSize=[8, 1], sha256=sha256(source), path=source.name)
            project = dict(references=[reference])
            observation = root / "observation.json"
            document = descriptor()
            observation.write_text(json.dumps(document), encoding="utf8")
            with (patch("petgen.segmentation.load_project", return_value=(root, project)),
                  patch("petgen.segmentation.primary_character"),
                  patch("petgen.segmentation.Sam2Segmenter") as segmenter):
                segment = segmenter.return_value._segment_rgba
                segment.side_effect = predict
                report = segment_project(root, "image", observation, root / "owners.npy", device="cpu")
                segment.assert_called_once()
                self.assertEqual(len(segment.call_args.args[1]), 4)

                del document["parts"][0]["contactLayerPrompts"]
                observation.write_text(json.dumps(document), encoding="utf8")
                baseline = segment_project(root, "image", observation, root / "baseline.npy", device="cpu")
                self.assertNotIn("frontContactLayer", baseline)
                self.assertFalse((root / "baseline-contact-layers.npz").exists())
                self.assertEqual(report["maskSha256"], baseline["maskSha256"])
                self.assertEqual(report["reviewSha256"], baseline["reviewSha256"])

            report_path = root / "owners.json"
            registered = json.loads(report_path.read_text(encoding="utf8"))["frontContactLayer"]
            self.assertEqual(registered, report["frontContactLayer"])
            self.assertEqual(registered["sourceSha256"], sha256(source))
            self.assertEqual(registered["maskPath"], "owners-contact-layers.npz")
            sidecar = report_path.parent / registered["maskPath"]
            self.assertEqual(registered["maskSha256"], sha256(sidecar))
            with np.load(sidecar, allow_pickle=False) as contact:
                np.testing.assert_array_equal(contact["owners"], [7, 7])
                self.assertEqual(contact["owners"].dtype, np.int32)
                self.assertEqual(contact["masks"].dtype, np.bool_)
                np.testing.assert_array_equal(contact["masks"], [
                    [[False, True, True, False, False, False, False, False]],
                    [[False, False, True, True, False, True, False, False]],
                ])


if __name__ == "__main__":
    unittest.main()
