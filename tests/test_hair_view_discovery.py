import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from test_hair_volume_registration import cylindrical_volume
from petgen.hair_view_discovery import discover_hair_volumes
from petgen.project import sha256


class HairViewDiscoveryTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.mesh, self.rig, _ = cylindrical_volume()
        shift = [14., 4., 0.]
        self.mesh['positions'] += shift
        self.rig['joint_rest'] += shift
        self.rig['joint_names'] = np.array(['neck', 'skull'])
        self.parts = [dict(id='hair', kind='hair', owner=1), dict(id='face', kind='face', owner=2)]
        self.refs, self.entries, self.registered, self.proposals = [], [], [], []
        for i, direction in enumerate(('front', 'side')):
            image = self.root / f'{direction}.png'
            Image.new('RGBA', (40, 40), (30 * i, 100, 130, 255)).save(image)
            ref = dict(id=f'{direction}-image', path=image.name, role='character' if i == 0 else 'surface',
                       sha256=sha256(image), imageSize=[40, 40], characterId='subject', outfitId='default')
            self.refs.append(ref)
            owner = 7 if i == 0 else 12
            mask = self.root / f'{direction}-owners.npy'
            np.save(mask, np.full((40, 40), owner, np.int32), allow_pickle=False)
            proof = dict(schema='petgen-owner-proposal-v1', sourceReferenceId=ref['id'],
                         sourceSha256=ref['sha256'], maskSha256=sha256(mask),
                         parts=[dict(id=f'{direction}-lock', kind='hair', owner=owner,
                                     assignedPixels=1600, strandId='side-lock')])
            self.proposals.append((mask.with_suffix('.json'), proof))
            self.entries.append(dict(referenceId=ref['id'], ownersPath=mask.name, ownersRemap={str(owner): 1}))
            self.registered.append(dict(referenceId=ref['id'], sourceSha256=ref['sha256'],
                                        ownersSha256=sha256(mask), camera=dict(
                                            right=[1, 0, 0] if i == 0 else [0, 0, 1], down=[0, 1, 0],
                                            center=[0, 0, 0], principalPoint=[14, 4], pixelsPerUnit=1.)))

    def discover(self):
        for path, value in self.proposals:
            path.write_text(json.dumps(value), encoding='utf-8')
        spec = self.root / 'views.json'
        spec.write_text(json.dumps(dict(views=self.entries)), encoding='utf-8')
        return discover_hair_volumes(self.root, dict(references=self.refs), self.refs[0], spec,
                                     self.parts, self.mesh, self.rig,
                                     dict(views=self.registered, frontSourceIndex=0))

    def test_independent_labels_follow_remap_and_the_registered_head_root(self):
        binding, recipe, dependencies, report = self.discover()
        strand, = binding['strands']
        self.assertEqual((strand['name'], strand['owner'], strand['rootJoint']), ('side-lock', 1, 'skull'))
        self.assertEqual([view['maskOwner'] for view in recipe['strands'][0]['views']], [7, 12])
        self.assertEqual(len(dependencies), 4)
        self.assertTrue(report[0]['fitted'])

    def test_unnamed_accessory_wrong_mapping_or_stale_segmentation_cannot_bind(self):
        _, proof = self.proposals[1]
        part = proof['parts'][0]
        part.pop('strandId')
        self.assertIsNone(self.discover()[0])
        part.update(strandId='side-lock', kind='headwear')
        self.assertIsNone(self.discover()[0])
        part['kind'] = 'hair'
        self.entries[1]['ownersRemap']['12'] = 2
        self.assertIsNone(self.discover()[0])
        self.entries[1]['ownersRemap']['12'] = 1
        proof['maskSha256'] = 'stale'
        self.assertIsNone(self.discover()[0])


if __name__ == '__main__':
    unittest.main()
