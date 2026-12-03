from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.back_material import bind_back_materials, load_back_materials
from petgen.project import sha256


class BackMaterialTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.paint = np.full((5, 5, 4), [210, 100, 81, 133], dtype=np.uint8)
        self.paint[2, 2] = [34, 168, 219, 0]
        self.source = self.root / 'lining.png'
        Image.fromarray(self.paint).save(self.source)
        self.mask = self.root / 'owners.npy'
        np.save(self.mask, np.full((5, 5), 3, dtype=np.uint8))
        self.front = {'id': 'front', 'sha256': 'front-hash', 'characterId': 'character', 'outfitId': 'outfit'}
        self.donor = dict(self.front, role='surface', sha256=sha256(self.source), path=self.source.name,
                          id='lining', origin='generated', references=['intermediate'])
        self.entry = dict(referenceId='lining', ownersPath=self.mask.name,
                          ownersSha256=sha256(self.mask), ownerIds=[3],
                          bounds=[[0, 0, -3], [4, 4, 3]],
                          camera=dict(right=[1,0,0], down=[0,1,0], toward=[0,0,1],
                                      center=[0,0,0], principalPoint=[0,0], pixelsPerUnit=1))
        top = [[1,1,1],[3,1,1],[1,3,1]]
        rear = [[x,y,z-1] for x,y,z in top]
        far = [[x+5,y,z] for x,y,z in top]
        self.hull = {
            'positions': np.asarray([top,rear,top,top,far], dtype=float).reshape(-1,3),
            'triangles': np.arange(15).reshape(5,3),
            'face_normals': np.array([[0,0,-1]]*3 + [[0,0,1],[0,0,-1]]),
            'face_owners': np.array([3,3,4,3,3]),
        }
        self.atlas = np.arange(4*2*3, dtype=np.uint8).reshape((2,3,4))
        self.front_uv = np.tile([[.17,.24],[.49,.24],[.83,.74]],(5,1,1))

    def load(self, entry=None, donor=None):
        return load_back_materials(self.root,
                    {'lining':self.donor if donor is None else donor,
                     'front':self.front, 'intermediate':{'references':['front']}},
                    [self.entry if entry is None else entry], self.root, self.front, ['front'])

    def test_reprojects_only_visible_back_facing_target_and_preserves_rgba(self):
        atlas, front, fields, report = bind_back_materials(self.hull, self.atlas, self.front_uv, self.load())
        self.assertIs(atlas, self.atlas)
        self.assertIs(front, self.front_uv)
        np.testing.assert_array_equal(fields['back_material_atlas'], self.paint)
        np.testing.assert_allclose(fields['back_face_uv'][0]*[5,5], [[1.5,1.5],[3.5,1.5],[1.5,3.5]])
        np.testing.assert_array_equal(fields['back_face_uv'][1:], front[1:])
        np.testing.assert_array_equal(fields['back_known_faces'], [False]*5)
        np.testing.assert_array_equal(fields['inferred_back_material_available'], [True,False,False,False,False])
        self.assertEqual(report[0]['materialKind'], 'generated')
        self.assertEqual(report[0]['facesByOwner'], {'3':1})
        self.assertEqual(report[0]['sourceSha256'], self.donor['sha256'])

    def test_owned_footprint_without_source_support_stays_unknown(self):
        labels = np.zeros((5,5), np.uint8)
        labels[1:4,1:4] = 3
        labels[2,2] = 0
        np.save(self.mask, labels)
        bindings = self.load(dict(self.entry, ownersSha256=sha256(self.mask)))
        atlas, front, fields, report = bind_back_materials(self.hull, self.atlas, self.front_uv, bindings)
        self.assertIs(atlas, self.atlas)
        self.assertIs(front, self.front_uv)
        self.assertFalse(fields)
        self.assertEqual(report[0]['boundFaces'], 0)

    def test_registered_capture_sets_observed_back_flags(self):
        observed = dict(self.donor, origin='uploaded', references=[])
        entry = dict(self.entry, materialKind='observed')
        _, _, fields, report = bind_back_materials(self.hull, self.atlas, self.front_uv, self.load(entry, observed))
        np.testing.assert_array_equal(fields['back_known_faces'], [True,False,False,False,False])
        self.assertFalse(fields['inferred_back_material_available'].any())
        self.assertEqual(report[0]['materialKind'], 'observed')
        _, _, unobserved, detail = bind_back_materials(self.hull, self.atlas, self.front_uv, self.load(donor=observed))
        self.assertFalse(unobserved['back_known_faces'].any())
        self.assertTrue(unobserved['inferred_back_material_available'][0])
        self.assertEqual(detail[0]['origin'], 'uploaded')
        with self.assertRaisesRegex(ValueError, 'observed registration'):
            self.load(entry)

    def test_front_facing_fold_keeps_an_occluded_back_surface_unknown(self):
        positions = self.hull['positions'].copy()
        positions[9:12,2] = 2
        mesh = dict(self.hull, positions=positions)
        _, _, fields, report = bind_back_materials(mesh, self.atlas, self.front_uv, self.load())
        self.assertFalse(fields)
        self.assertEqual(report[0]['boundFaces'], 0)
        isolated = dict(self.entry, bounds=[[0,0,-3],[4,4,1.5]])
        _, _, fields, report = bind_back_materials(mesh, self.atlas, self.front_uv, self.load(isolated))
        np.testing.assert_array_equal(fields['inferred_back_material_available'], [True,False,False,False,False])
        self.assertEqual(report[0]['boundFaces'], 1)

    def test_source_identity_projection_lineage_and_mask_hash(self):
        for supplied, expected in (
            (dict(self.donor, outfitId='other'), 'same-character and outfit'),
            (dict(self.donor, references=[]), 'registered lineage'),
            (dict(self.donor, sha256='front-hash'), 'distinct from exterior'),
        ):
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                self.load(donor=supplied)
        with self.assertRaisesRegex(ValueError, 'orthographic camera'):
            self.load(dict(self.entry, camera=dict(self.entry['camera'], toward=[0,1,0])))
        with self.assertRaisesRegex(ValueError, 'registered hash'):
            self.load(dict(self.entry, ownersSha256='stale-hash'))
