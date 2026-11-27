import json
from pathlib import Path
import unittest
import zipfile

import test_assembly_regression as assembly_fixture

from petgen.assembly import assemble_builds
from petgen.compilation import check_build
from petgen.deployment import package_build
from petgen.export import export_codex
from petgen.project import load_project, sha256, write_json


class ReleaseWorkflowTest(unittest.TestCase):
    def test_fresh_assembly_locks_packaged_support_files(self):
        fixture = assembly_fixture.AssemblyRegressionTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.freeze()
        historical = check_build(fixture.project, revision='frozen')
        self.assertTrue(historical['resourceHashesPassed'])
        self.assertFalse(historical['frozenRuntimeSupportFilesValidated'])
        old_package = package_build(fixture.project, 'frozen', 'isolated-fixture')
        self.assertFalse(old_package['frozenRuntimeSupportFilesValidated'])

        result = assemble_builds(fixture.project, {'classic': 'frozen', 'travel': 'frozen'}, revision='new')
        _, document = load_project(fixture.project)
        document['builds'].append(result['buildRecord'])
        write_json(fixture.project / 'project.json', document)
        built = Path(result['buildRoot'])
        support = json.loads((built / 'character.json').read_text('utf8'))['runtimeSupportFiles']
        expected = {'model-preview.html', 'native_transport.py', 'lazy_assets.py'}
        self.assertEqual(set(support), expected)
        self.assertEqual(support, {name: sha256(built / name) for name in expected})
        self.assertTrue(check_build(fixture.project, revision='new')['frozenRuntimeSupportFilesValidated'])
        fresh_package = package_build(fixture.project, 'new', 'isolated-fixture')
        self.assertTrue(fresh_package['frozenRuntimeSupportFilesValidated'])
        with zipfile.ZipFile(fresh_package['archive']) as archive:
            for name, digest in support.items():
                self.assertEqual(fresh_package['files'][name], digest)
                self.assertEqual(archive.read(name), (built / name).read_bytes())

        transport = built / 'native_transport.py'
        transport.write_bytes(transport.read_bytes() + b'\n# Repacked byte difference.\n')
        (built / 'lazy_assets.py').unlink()
        checked = check_build(fixture.project, revision='new')
        self.assertFalse(checked['frozenRuntimeSupportFilesValidated'])
        self.assertFalse(checked['resourceHashesPassed'])
        self.assertEqual(checked['mismatches'], ['lazy_assets.py', 'native_transport.py'])
        with self.assertRaisesRegex(ValueError, 'Frozen build resources changed'):
            package_build(fixture.project, 'new', 'isolated-fixture')
        with self.assertRaisesRegex(ValueError, 'Missing or escaping package file: lazy_assets.py'):
            export_codex(built, fixture.output / 'missing', assembly_fixture.SKILL_ROOT / 'assets/runtime',
                         'isolated-fixture')
        (built / 'lazy_assets.py').write_bytes((fixture.build / 'lazy_assets.py').read_bytes())
        with self.assertRaisesRegex(ValueError, 'runtimeSupportFiles differ'):
            export_codex(built, fixture.output / 'changed', assembly_fixture.SKILL_ROOT / 'assets/runtime',
                         'isolated-fixture')
        with self.assertRaisesRegex(ValueError, 'Source build runtime support file changed: native_transport.py'):
            assemble_builds(fixture.project, {'classic': 'new'}, revision='rejected')
