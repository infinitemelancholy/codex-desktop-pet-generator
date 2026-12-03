from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.back_material import bind_back_materials, load_back_materials
from petgen.project import sha256


class BackMaterialFrontLayerTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.front = dict(id='front', sha256='front-hash', characterId='person', outfitId='maid')
        paint = self.root / 'lining.png'
        Image.fromarray(np.full((14, 14, 4), 255, np.uint8)).save(paint)
        owners = self.root / 'owners.npy'
        np.save(owners, np.full((14, 14), 3, np.uint8))
        self.donor = dict(self.front, id='lining', sha256=sha256(paint), path=paint.name,
                          role='surface', origin='generated', references=['front'])
        self.front_view = dict(rgba=np.full((14, 14, 4), 255, np.uint8),
                               owner_mask=np.full((14, 14), 3, np.uint8),
                               camera=dict(right=[1, 0, 0], down=[0, 1, 0], toward=[0, 0, 1],
                                           center=[0, 0, 0], principalPoint=[0, 0], pixelsPerUnit=1))
        layers = self.root / 'front-layers.npy'
        labels = np.ones((14, 14), dtype=np.uint8)
        labels[:, 4:7] = 2
        labels[:, 12:] = 0
        np.save(layers, labels)
        self.target = dict(referenceId='front', sourceSha256='front-hash', label=1,
                           maskPath=layers.name, maskSha256=sha256(layers))
        self.entry = dict(referenceId='lining', ownersPath=owners.name, ownersSha256=sha256(owners),
                          ownerIds=[3], bounds=[[0, 0, -1], [13, 13, 3]],
                          camera=dict(right=[-1, 0, 0], down=[0, 1, 0], toward=[0, 0, -1],
                                      center=[0, 0, 0], principalPoint=[13, 0], pixelsPerUnit=1))
        # Same parent owner, separate material footprints. A different parent
        # hides face two in the front camera, and face three crosses a boundary.
        triangles = np.asarray([[[x, 2, z], [x + 2, 2, z], [x, 4, z]]
                                for x, z in [(1, 0), (4, 0), (7, 0), (11, 0), (7, 2)]], dtype=float)
        self.hull = dict(positions=triangles.reshape(-1, 3), triangles=np.arange(15).reshape(-1, 3),
                         face_normals=np.tile([0, 0, 1], (5, 1)), face_owners=np.array([3, 3, 3, 3, 7]))

    def load(self, target=None):
        entry = self.entry if target is None else dict(self.entry, targetFrontLayer=target)
        return load_back_materials(self.root, {'front': self.front, 'lining': self.donor}, [entry],
                                   self.root, self.front, ['front'], front_view=self.front_view)

    def test_target_witness_blocks_other_layer_occlusion_and_missing_border(self):
        front_uv = np.ones((5, 3, 2))
        front_atlas = np.zeros((14, 14, 4), dtype=np.uint8)
        _, _, broad, _ = bind_back_materials(self.hull, front_atlas, front_uv, self.load())
        atlas, uv, scoped, report = bind_back_materials(self.hull, front_atlas, front_uv,
                                                        self.load(self.target))
        np.testing.assert_array_equal(broad['inferred_back_material_available'], [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(scoped['inferred_back_material_available'], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(scoped['back_face_uv'][1:], front_uv[1:])
        self.assertIs(atlas, front_atlas)
        self.assertIs(uv, front_uv)
        self.assertEqual(report[0]['frontLayerWitnessFaces'], 1)

    def test_target_rejects_wrong_source_hash_changed_mask_and_cross_owner_claim(self):
        for target in [dict(self.target, referenceId='other'),
                       dict(self.target, sourceSha256='wrong'),
                       dict(self.target, maskSha256='wrong')]:
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, 'targetFrontLayer'):
                self.load(target)
        self.front_view['owner_mask'][1, 1] = 7
        with self.assertRaisesRegex(ValueError, 'visible front owner'):
            self.load(self.target)
