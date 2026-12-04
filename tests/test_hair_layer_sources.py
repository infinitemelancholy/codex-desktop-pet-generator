from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.hair_layer_sources import freeze_hair_volumes, load_hair_volumes
from petgen.project import sha256
from test_hair_volume_registration import cylindrical_volume


class HairLayerSourcesTest(unittest.TestCase):
    def test_registered_cameras_and_cropped_masks_survive_freezing(self):
        mesh, rig, _ = cylindrical_volume()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records, images = [], []
            for i, role in enumerate(('character', 'surface')):
                image = root / f'original{i}.png'
                Image.new('RGBA', (40, 40), (64 + i, 32, 18, 255)).save(image)
                images.append(image)
                records.append(dict(id=role, role=role, path=image.name, sha256=sha256(image),
                                    characterId='actor', outfitId='outfit', imageSize=[40, 40]))
            view_report = dict(frontSourceIndex=0, views=[
                dict(referenceId='character', camera=dict(
                    right=[1, 0, 0], down=[0, 1, 0], center=[4, 2, 0],
                    principalPoint=[18, 7], pixelsPerUnit=1.)),
                dict(referenceId='surface', camera=dict(
                    right=[0, 0, 1], down=[0, 1, 0], center=[4, 0, 0],
                    principalPoint=[14, 9], pixelsPerUnit=1.))])
            image_mask = root / 'front-matte.png'
            Image.new('L', (38, 40), 255).save(image_mask)
            owner_map = root / 'side-owner.npy'
            np.save(owner_map, np.full((40, 40), 7, dtype=np.int32))
            views = [dict(referenceId='character', sourceSha256=records[0]['sha256'],
                          chartIndex=0, sourceRect=[2, 0, 40, 40], maskPath=image_mask.name,
                          maskSha256=sha256(image_mask)),
                     dict(referenceId='surface', sourceSha256=records[1]['sha256'],
                          chartIndex=1, maskPath=owner_map.name, maskOwner=7,
                          maskSha256=sha256(owner_map))]
            request = dict(schema='petgen-hair-volume-v1',
                           strands=[dict(name='curl', rootJoint='head', owner=1, views=views)])
            owner = dict(references=records)
            registered, frozen, dependencies, report = load_hair_volumes(
                root, owner, records[0], root / 'descriptor.json', request, mesh, rig, view_report=view_report)
            self.assertTrue(report[0]['fitted'])
            self.assertEqual(len(dependencies), 4)
            recipe = root / 'portable'
            freeze_hair_volumes(recipe, dependencies)
            for row in frozen['strands'][0]['views']:
                self.assertEqual(sha256(recipe / row['sourcePath']), row['sourceSha256'])
                self.assertEqual(sha256(recipe / row['maskPath']), row['maskSha256'])
            repeated, _, _, _ = load_hair_volumes(
                root, owner, records[0], recipe / 'descriptor.json', frozen, mesh, rig)
            self.assertEqual(registered, repeated)

            bad = frozen['strands'][0]['views'][0]
            (recipe / bad['maskPath']).write_bytes(b'edited')
            with self.assertRaisesRegex(ValueError, 'matte hash changed'):
                load_hair_volumes(root, owner, records[0], recipe / 'descriptor.json', frozen, mesh, rig)


if __name__ == '__main__':
    unittest.main()
