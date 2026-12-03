from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from PIL import Image


SKILL_ROOT = Path(__file__).resolve().parents[1] / 'skills' / 'codex-anime-pet'
sys.path.insert(0, str(SKILL_ROOT / 'scripts'))

from petgen.assembly import assemble_builds
from petgen.export import MODEL_RUNTIME_FILES, export_codex
from petgen.project import create_project, sha256, write_json
from petgen.quality import create_ledger


class AssemblyRegressionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.project, document = create_project(self.output / 'project')
        self.build = self.project / 'builds' / 'frozen'
        self.build.mkdir(parents=True)
        for name in MODEL_RUNTIME_FILES:
            shutil.copyfile(SKILL_ROOT / 'assets' / 'runtime' / name, self.build / name)
        self.manifest = dict(
            version=2, assets={'sample': 'classic.png'}, modelScene='model-scene.json',
            outfitScenes={'classic': 'model-scene.json', 'travel': 'travel.json'},
            defaultOutfit='classic', outfits={'classic': {'clips': {}}, 'travel': {'clips': {}}},
        )
        self.character = dict(
            schemaVersion=1, characterId='main', displayName='Fixture', revision='frozen',
            runtimeKind='local-model-v1', runtimeManifest='runtime.json',
            outfits={'classic': {}, 'travel': {}},
            **{key: self.manifest[key] for key in ('modelScene', 'outfitScenes', 'defaultOutfit')},
            runtimeModules={name: sha256(self.build / name) for name in MODEL_RUNTIME_FILES if name.endswith('.js')},
        )
        for outfit in self.character['outfits']:
            Image.new('RGBA', (1, 1), 'white').save(self.build / (outfit+'.png'))
        write_json(self.build / 'model-scene.json', {'textureURL': 'classic.png'})
        write_json(self.build / 'travel.json', {'textureURL': 'travel.png'})
        write_json(self.build / 'build-report.json', {})
        ledger = create_ledger(self.character['outfits'], revision='frozen', actions=['idle'], reachable_edges=[])
        write_json(self.project / 'evidence' / 'frozen' / 'quality.json', ledger)
        document['builds'] = [{'revision': 'frozen', 'path': 'builds/frozen'}]
        write_json(self.project / 'project.json', document)

    def freeze(self):
        write_json(self.build / 'runtime.json', self.manifest)
        self.character['resources'] = [
            {'path': path.name, 'sha256': sha256(path), 'kind': path.suffix[1:]}
            for path in self.build.iterdir() if path.name not in (*MODEL_RUNTIME_FILES, 'character.json')
        ]
        write_json(self.build / 'character.json', self.character)

    def test_export_rejects_undeclared_nondefault_texture(self):
        cases = [
            {'textureURL': 'missing.png'},
            {'textureURL': 'travel.png', 'directionalCutout': {'textureURL': 'missing.png'}},
            {'textureURL': 'travel.png', 'backTextureURL': 'missing.png',
             'backTextureSha256': '0'*64, 'backTextureSize': [1, 1]},
        ]
        for scene in cases:
            with self.subTest(scene=scene):
                write_json(self.build / 'travel.json', scene)
                self.freeze()
                destination = self.output / 'export'
                with self.assertRaisesRegex(ValueError, 'Scene dependency is not declared: travel.json: missing.png'):
                    export_codex(self.build, destination, SKILL_ROOT / 'assets' / 'runtime', 'fixture-host')
                self.assertFalse(destination.exists())
                self.assertFalse(destination.with_suffix('.zip').exists())

    def test_export_requires_the_independent_reverse_texture_hash(self):
        scene = {'textureURL': 'travel.png', 'backTextureURL': 'travel.png',
                 'backTextureSha256': '0'*64, 'backTextureSize': [1, 1]}
        write_json(self.build / 'travel.json', scene)
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'Scene dependency SHA-256 mismatch: travel.json: travel.png'):
            export_codex(self.build, self.output / 'wrong-digest', SKILL_ROOT / 'assets/runtime', 'fixture-host')
        scene.pop('backTextureSha256')
        write_json(self.build / 'travel.json', scene)
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'Independent back texture needs a URL, SHA-256 and size'):
            export_codex(self.build, self.output / 'missing-digest', SKILL_ROOT / 'assets/runtime', 'fixture-host')

    def test_assembly_rejects_frozen_manifest_with_undeclared_asset(self):
        self.manifest['assets']['invalid'] = 'missing.png'
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'Runtime asset is not a declared resource: missing.png'):
            assemble_builds(self.project, {'classic': 'frozen'}, revision='candidate')
        self.assertEqual([path.name for path in (self.project / 'builds').iterdir()], ['frozen'])
        self.assertEqual([path.name for path in (self.project / 'evidence').iterdir()], ['frozen'])
