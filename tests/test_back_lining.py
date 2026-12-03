from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.back_material import bind_back_materials, load_back_materials
from petgen.project import sha256


class LiningReuseTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.front = dict(id='original', sha256='blue-exterior', characterId='actor', outfitId='outfit')
        camera = dict(right=[1, 0, 0], down=[0, 1, 0], toward=[0, 0, 1],
                      center=[0, 0, 0], principalPoint=[0, 0], pixelsPerUnit=1)
        self.front_view = dict(rgba=np.full((24, 24, 4), [20, 45, 125, 255], dtype=np.uint8),
                               owner_mask=np.full((24, 24), 4, dtype=np.uint8), camera=camera)
        path = self.root / 'layer.npy'
        np.save(path, np.ones((24, 24), dtype=np.uint8))
        self.target = dict(referenceId='original', sourceSha256='blue-exterior', label=1,
                           maskPath=path.name, maskSha256=sha256(path))
        self.hull = dict(positions=np.array([[3, 3, 1], [8, 3, 1], [8, 8, 1], [13, 3, 1],
                                               [3, 14, 1], [8, 14, 1], [8, 18, 1]], dtype=float),
                         triangles=np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]]),
                         face_normals=np.tile([0, 0, 1], (3, 1)), face_owners=np.full(3, 4))
        self.front_atlas = self.front_view['rgba']
        self.front_uv = np.zeros((3, 3, 2))
        self.records = {'original': self.front}
        self.entries = []
        self.red = [185, 18, 49, 255]
        self.green = [5, 190, 30, 255]
        self.add_source('red', self.red, [[1, 1, -2], [15, 11, 3]], [33, 0], 4)
        # The independent registered back is intentionally a contrasting color.
        self.add_source('green', self.green, [[1, 12, -2], [11, 20, 3]], [17, -10], 1)

    def add_source(self, name, rgba, bounds, principal, scale):
        picture = self.root / (name + '.png')
        labels = self.root / (name + '.npy')
        Image.fromarray(np.full((40, 22, 4), rgba, dtype=np.uint8)).save(picture)
        np.save(labels, np.full((40, 22), 4, dtype=np.uint8))
        self.records[name] = dict(self.front, id=name, sha256=sha256(picture), path=picture.name,
                                  origin='generated', role='surface', references=['original'], review='passed')
        self.entries.append(dict(referenceId=name, ownerIds=[4], ownersPath=labels.name,
                                 ownersSha256=sha256(labels), bounds=bounds, targetFrontLayer=self.target,
                                 camera=dict(right=[-1, 0, 0], down=[0, 1, 0], toward=[0, 0, -1],
                                             center=[0, 0, 0], principalPoint=principal, pixelsPerUnit=scale)))

    def bind(self, entries=None):
        materials = load_back_materials(self.root, self.records, self.entries if entries is None else entries,
                                        self.root, self.front, ['original'], front_view=self.front_view)
        return bind_back_materials(self.hull, self.front_atlas, self.front_uv, materials)

    def test_reviewed_plain_reverse_reuses_exact_registered_tile(self):
        self.records['red']['review'] = 'unrun'
        _, _, old, _ = self.bind()
        self.records['red']['review'] = 'passed'
        front, uv, body, report = self.bind()
        self.assertIs(front, self.front_atlas)
        self.assertIs(uv, self.front_uv)
        np.testing.assert_array_equal(old['inferred_back_material_available'], [1, 0, 1])
        np.testing.assert_array_equal(body['inferred_back_material_available'], [1, 1, 1])
        np.testing.assert_array_equal(body['back_face_uv'][[0, 2]], old['back_face_uv'][[0, 2]])
        np.testing.assert_array_equal(body['back_material_atlas'], old['back_material_atlas'])
        np.testing.assert_array_equal(body['back_material_evidence'], old['back_material_evidence'])
        h, w = body['back_material_atlas'].shape[:2]
        x, y = np.floor(body['back_face_uv'].mean(axis=1) * [w, h]).astype(int).T
        np.testing.assert_array_equal(body['back_material_atlas'][y, x], [self.red, self.red, self.green])
        self.assertEqual(report[0]['inferredSwatchReuse'], {'4': [1]})
        self.assertNotIn('inferredSwatchReuse', report[1])

    def test_plain_exterior_without_registered_reverse_stays_unassessed(self):
        _, _, body, report = self.bind([])
        self.assertEqual(body, {})
        self.assertEqual(report, [])

    def test_detailed_reverse_keeps_its_original_projection(self):
        path = self.root / self.records['red']['path']
        with Image.open(path) as image:
            tile = np.array(image)
        tile[2:8, 2:8] = [255, 240, 10, 255]
        Image.fromarray(tile).save(path)
        self.records['red']['sha256'] = sha256(path)
        _, _, body, report = self.bind()
        np.testing.assert_array_equal(body['inferred_back_material_available'], [1, 0, 1])
        self.assertNotIn('inferredSwatchReuse', report[0])

    def test_without_the_layer_registration_reverse_scope_does_not_expand(self):
        del self.entries[0]['targetFrontLayer']
        _, _, body, report = self.bind()
        np.testing.assert_array_equal(body['inferred_back_material_available'], [1, 0, 1])
        self.assertNotIn('inferredSwatchReuse', report[0])

    def test_near_opaque_swatch_preserves_its_registered_alpha(self):
        path = self.root / self.records['red']['path']
        with Image.open(path) as image:
            tile = np.array(image)
        tile[:, :, 3] = 253
        tile[:, 11:, 3] = 254
        Image.fromarray(tile).save(path)
        self.records['red']['sha256'] = sha256(path)
        _, _, body, report = self.bind()
        np.testing.assert_array_equal(body['inferred_back_material_available'], [1, 1, 1])
        self.assertEqual(report[0]['swatchAlpha'], 'near-opaque')
        np.testing.assert_array_equal(body['back_material_atlas'][:40], tile)
        h, w = body['back_material_atlas'].shape[:2]
        x, y = np.floor(body['back_face_uv'][1].mean(axis=0) * [w, h]).astype(int)
        self.assertEqual(body['back_material_atlas'][y, x, 3], tile[y, x, 3])

    def test_transparency_pattern_and_local_holes_preserve_direct_projection(self):
        path = self.root / self.records['red']['path']
        labels_path = self.root / self.entries[0]['ownersPath']
        for alpha, masked in [(0, False), (0, True), (250, False), (253, False)]:
            with self.subTest(alpha=alpha, masked=masked):
                tile = np.full((40, 22, 4), self.red, dtype=np.uint8)
                labels = np.full((40, 22), 4, dtype=np.uint8)
                tile[35, 19, 3] = alpha
                if masked:
                    labels[35, 19] = 0
                Image.fromarray(tile).save(path)
                np.save(labels_path, labels)
                self.records['red']['sha256'] = sha256(path)
                self.entries[0]['ownersSha256'] = sha256(labels_path)
                _, _, body, report = self.bind()
                np.testing.assert_array_equal(body['inferred_back_material_available'], [1, 0, 1])
                self.assertNotIn('inferredSwatchReuse', report[0])

    def test_two_registered_reverses_keep_the_contested_face_unknown_in_both_orders(self):
        self.hull['positions'][5] = [13, 8, 1]
        self.hull['triangles'][2] = [3, 5, 2]
        red, green = self.entries
        green['bounds'] = red['bounds']
        diagonal = np.sqrt(.5)
        green['camera'].update(right=[-diagonal, -diagonal, 0], down=[-diagonal, diagonal, 0],
                               principalPoint=[21 * 4 * diagonal + .5, 30], pixelsPerUnit=4)
        for entry in self.entries:
            with self.subTest(single=entry['referenceId']):
                _, _, _, report = self.bind([entry])
                self.assertIn(1, report[0]['inferredSwatchReuse']['4'])
        for entries in ([red, green], [green, red]):
            with self.subTest(order=[entry['referenceId'] for entry in entries]):
                _, _, body, report = self.bind(entries)
                np.testing.assert_array_equal(body['inferred_back_material_available'], [1, 0, 1])
                self.assertTrue(all('inferredSwatchReuse' not in entry for entry in report))
                h, w = body['back_material_atlas'].shape[:2]
                x, y = np.floor(body['back_face_uv'][[0, 2]].mean(axis=1) * [w, h]).astype(int).T
                np.testing.assert_array_equal(body['back_material_atlas'][y, x], [self.red, self.green])

    def test_unowned_transparent_border_preserves_source_footprint(self):
        path = self.root / self.records['red']['path']
        labels_path = self.root / self.entries[0]['ownersPath']
        tile = np.full((40, 22, 4), [185, 18, 49, 253], dtype=np.uint8)
        tile[-3:, :, :] = 0
        labels = np.full((40, 22), 4, dtype=np.uint8)
        labels[-3:, :] = 0
        Image.fromarray(tile).save(path)
        np.save(labels_path, labels)
        self.records['red']['sha256'] = sha256(path)
        self.entries[0]['ownersSha256'] = sha256(labels_path)
        _, _, body, report = self.bind()
        self.assertEqual(report[0]['inferredSwatchReuse'], {'4': [1]})
        np.testing.assert_array_equal(body['back_material_atlas'][:37], tile[:37])
