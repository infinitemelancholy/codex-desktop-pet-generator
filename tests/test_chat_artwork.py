import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen import project
from petgen.chat import _previous_artwork


class ChatArtworkTest(unittest.TestCase):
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
