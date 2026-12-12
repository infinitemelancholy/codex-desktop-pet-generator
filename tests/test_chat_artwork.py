import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen import project
from petgen.chat import _previous_artwork
from petgen.face_landmarks import locate


class ChatArtworkTest(unittest.TestCase):
    def test_face_is_local_to_the_registered_surface_and_requires_a_lip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'sheet.png'
            for name, height, y in [('head', 240, 152), ('body', 480, 54)]:
                with self.subTest(surface=name):
                    crop = [64, 20, 304, height+20]
                    recipe = dict(front=path, parts=[dict(id=name, crop=crop)])
                    sheet = np.zeros((height+50, 384, 4), dtype=np.uint8)
                    patch = sheet[20:height+20, 64:304]
                    patch[:] = (240, 212, 174, 255)
                    v, u = np.ogrid[:height, :240]
                    for x in (84, 156):
                        patch[(u-x)**2+(v-y)**2 < 14**2, :3] = 35
                    Image.fromarray(sheet).save(path)
                    self.assertIsNone(locate(recipe, name == 'body'))
                    patch[y+35:y+38, 108:132, :3] = 40
                    Image.fromarray(sheet).save(path)
                    face = locate(recipe, name == 'body')
                    np.testing.assert_allclose(face[:6], [84, y, 156, y, 120, y+36], atol=7)
                    self.assertAlmostEqual(face[8], 12, delta=3)

    def test_new_dance_matches_only_one_consistent_character_design(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name, colour in [('source', 'white'), ('parts', 'green'), ('face', 'blue')]:
                Image.new('RGB', (32, 32), colour).save(base/(name+'.png'))
            digest = project.sha256(base/'source.png')

            def completed(suffix, shape, review=False):
                root = base/(digest[:16]+'-'+suffix)
                project.create_project(root)
                src = project.import_reference(root, base/'source.png')
                sheet = project.import_reference(root, base/'parts.png', role='surface', origin='generated',
                                                 references=[src['id']], receipt='chat-cutouts-v1')
                paint = project.import_reference(root, base/'face.png', role='surface', origin='generated',
                                                 references=[sheet['id']], receipt='chat-expressions-v1')
                project.write_json(root/'chat.json', dict(sheet=sheet['id'], paint=paint['id'], body='compact',
                                   proportions=shape, face=None, revision='one', actor='previous-video'))
                project.write_json(root/'renders/one/render.json', dict(checks=dict(needsReview=review)))

            original = [.3, .72, .4]
            completed('first', original)
            completed('repeat', original)
            completed('flagged', [.32, .8, .5], review=True)
            design, _, parts, paint = _previous_artwork(base, digest, None)
            self.assertEqual(design['proportions'], original)
            self.assertEqual(design['body'], 'compact')
            self.assertEqual(project.sha256(parts), project.sha256(base/'parts.png'))
            self.assertEqual(project.sha256(paint), project.sha256(base/'face.png'))
            self.assertIsNone(_previous_artwork(base, digest, 'humanoid'))
            self.assertIsNone(_previous_artwork(base, digest[:16]+'0'*48, None))
            completed('different', [.31, .72, .42])
            self.assertIsNone(_previous_artwork(base, digest, 'compact'))
