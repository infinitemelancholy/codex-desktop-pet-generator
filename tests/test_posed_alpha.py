from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.posed_alpha import registered_surface_alpha
from petgen.project import sha256


class RegisteredSurfaceAlphaTest(unittest.TestCase):
    def test_only_frozen_verified_registration_can_authorize_surface_alpha(self):
        mesh = dict(positions=np.zeros((3, 3)), triangles=np.array([[0, 1, 2]]),
                    uv=np.zeros((3, 2)), face_owners=np.ones(1, np.int32),
                    known_faces=np.array([True]), face_source_index=np.array([1]),
                    material_atlas=np.full((2, 2, 4), 255, np.uint8))
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            refs = []
            for view in ('front', 'side'):
                paint = root / (view + '.png')
                paint.write_bytes(view.encode())
                refs.append(dict(id=view, path=paint.name, sha256=sha256(paint), characterId='actor', outfitId='dress'))
            front = refs[0]
            project = dict(references=refs)
            report = dict(views=[dict(referenceId=row['id'], sourceSha256=row['sha256'], ownersSha256='f'*64)
                                 for row in refs])

            self.assertIsNone(registered_surface_alpha(mesh, front, None, {}, project, root))
            registration = registered_surface_alpha(mesh, front, report, None, project, root)
            self.assertIsNotNone(registration)
            header = dict(registeredSurfaceAlpha=registration)
            self.assertEqual(registered_surface_alpha(mesh, front, None, header, project, root), registration)
            moved_uv = {**mesh, 'uv': np.full((3, 2), .5)}
            self.assertIsNone(registered_surface_alpha(moved_uv, front, None, header, project, root))
            (root / 'side.png').write_bytes(b'wrong')
            self.assertIsNone(registered_surface_alpha(mesh, front, None, header, project, root))


if __name__ == '__main__':
    unittest.main()
