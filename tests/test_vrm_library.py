import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen import vrm_library


def glb(extension, extras):
    document = {'asset': {'version': '2.0'}, 'extensions': {extension: {'specVersion': '1.0'}}, **extras}
    data = json.dumps(document).encode()
    data += b' ' * (-len(data) % 4)
    return struct.pack('<4sIIII', b'glTF', 2, 20 + len(data), len(data), 0x4e4f534a) + data


class VrmActivationTests(unittest.TestCase):
    def test_resource_change_activation_and_rollback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dist = root / 'dist'
            dist.mkdir()
            (dist/'index.html').write_text('preview')
            (dist/'host.js').write_text('host')
            outfit = root/'actor.vrm'
            motion = root/'dance.vrma'
            outfit.write_bytes(glb('VRMC_vrm', {'extras': {'appearance': 'a'}}))
            motion.write_bytes(glb('VRMC_vrm_animation', {'animations': [{'channels': []}]}))
            library = root/'library'
            def build():
                return vrm_library.build(library, [('look', outfit)], [('dance', 'Dance', motion)], dist)['revision']
            a = build()
            vrm_library.select(library, a)
            outfit.write_bytes(glb('VRMC_vrm', {'extras': {'appearance': 'b'}}))
            b = build()
            self.assertNotEqual(a, b)
            self.assertEqual(b, build())
            self.assertEqual(vrm_library.select(library, b)['previous'], a)
            self.assertEqual(vrm_library.select(library, b)['previous'], a)
            self.assertEqual(vrm_library.select(library)['revision'], a)
            base, manifest = vrm_library.release(library, b)
            (base / manifest['outfits']['look']['model']['url']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'resource changed'):
                vrm_library.select(library, b)
            self.assertEqual(json.loads((library/'active.json').read_bytes())['revision'], a)
