"""Exercise source-owner boundaries in authored directional patches."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.materials import apply_directional_patches


class DirectionalPatchOwnershipTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def labels(self, name, values):
        filename = self.root / (name + '.npy')
        np.save(filename, np.asarray(values, dtype=np.int16), allow_pickle=False)
        return dict(url=filename.name, sha256=hashlib.sha256(filename.read_bytes()).hexdigest())

    def patch(self, paint, selected):
        Image.fromarray(paint).save(self.root / 'patch.png')
        Image.fromarray(np.asarray(selected, dtype=np.uint8) * 255).save(self.root / 'mask.png')
        return dict(textureURL='patch.png', maskURL='mask.png')

    def test_explicit_owner_labels_reject_cross_part_paint_and_isolate_it(self):
        atlas = np.full((1, 6, 4), 90, dtype=np.uint8)
        original = atlas.copy()
        # Uniform donor RGB carries no information about the actual part IDs.
        paint = np.full_like(atlas, 255)
        paint[0, 3, 3] = 0
        patch = self.patch(paint, [[1, 1, 1, 1, 0, 1]])
        patch['ownership'] = dict(source=self.labels('source', [[3, 8, 0, 6, 2, 6]]),
                                  target=self.labels('target', [[3, 3, 0, 4, 1, 6]]))
        with self.assertRaisesRegex(ValueError, '2 conflicting, 1 unknown'):
            apply_directional_patches(atlas, [patch], self.root)
        np.testing.assert_array_equal(atlas, original)

        patch['ownership']['policy'] = 'isolate'
        patch['ownership']['allowMatteEdits'] = True
        reports = apply_directional_patches(atlas, [patch], self.root)
        np.testing.assert_array_equal(atlas[0, [0, 3, 5]], paint[0, [0, 3, 5]])
        np.testing.assert_array_equal(atlas[0, [1, 2, 4]], original[0, [1, 2, 4]])
        self.assertEqual(reports[0]['firstBlocked'], dict(x=1, y=0, sourceOwner=8, targetOwner=3))
        self.assertEqual(reports[0]['appliedPixels'], 3)
        self.assertEqual(reports[0]['appliedMattePixels'], 1)

    def test_rest_mesh_frontmost_and_excluded_layers(self):
        positions, faces, owners = [], [], []
        for left, right, depth, owner in [(1, 6, 0, 1), (3, 4, 2, 2), (1, 2, 3, 9), (5, 6, 3, 0)]:
            first = len(positions)
            positions.extend([(left, 1, depth), (right, 1, depth), (right, 6, depth), (left, 6, depth)])
            faces.extend([[first, first+1, first+2], [first, first+2, first+3]])
            owners.extend([owner, owner])
        mesh = dict(positions=np.array(positions), triangles=np.array(faces), face_owners=np.array(owners))
        binding = dict(tileSize=[8, 8], projectionBounds=[0, 0, 8, 8], sampleCount=2, columns=1,
                       excludeOwners=[9])
        atlas = np.zeros((18, 8, 4), dtype=np.uint8)
        paint = np.full_like(atlas, 255)
        selected = np.zeros(atlas.shape[:2], dtype=bool)
        labels = np.full_like(selected, -1, dtype=np.int16)
        for y, x, owner in [(2, 2, 1), (2, 3, 2), (2, 4, 1), (2, 5, 1), (10, 4, 1), (16, 2, 1)]:
            selected[y, x] = True
            labels[y, x] = owner
        patch = self.patch(paint, selected)
        patch['ownership'] = dict(source=self.labels('source', labels), target='rest-mesh', policy='isolate')
        report, = apply_directional_patches(atlas, [patch], self.root,
                                            rest_registration=(mesh, 8, binding))
        self.assertEqual(report['checkedPixels'], 6)
        self.assertEqual(report['appliedPixels'], 3)
        self.assertEqual(report['unknownPixels'], 2)
        self.assertEqual(report['conflictingPixels'], 1)
        self.assertEqual(report['firstBlocked'], dict(x=4, y=2, sourceOwner=1, targetOwner=2))
        self.assertEqual(atlas[2, 2, 3], 255)
        self.assertEqual(atlas[10, 4, 3], 255)

    def test_source_hash_mismatch_is_rejected_before_paint_changes(self):
        atlas = np.zeros((1, 2, 4), dtype=np.uint8)
        patch = self.patch(np.full_like(atlas, 255), [[1, 1]])
        source = self.labels('source', [[1, 1]])
        patch['ownership'] = dict(source=source, target=self.labels('target', [[1, 1]]))
        self.labels('source', [[2, 2]])
        with self.assertRaisesRegex(ValueError, 'owner map hash mismatch'):
            apply_directional_patches(atlas, [patch], self.root)
        self.assertFalse(atlas.any())
