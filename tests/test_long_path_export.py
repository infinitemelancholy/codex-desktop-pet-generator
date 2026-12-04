import hashlib
from pathlib import Path
import unittest
import zipfile

import test_assembly_regression as assembly_fixture

from petgen.export import export_codex
from petgen.project import sha256, write_json
from petgen.windows_paths import copyfile, makedirs, open_path, walk_files


class LongPathExportTest(unittest.TestCase):
    def test_frozen_long_source_exports_all_bytes_to_short_destination(self):
        fixture = assembly_fixture.AssemblyRegressionTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.freeze()

        package = fixture.output.joinpath(*('private-build-' + 'x' * 57 for _ in range(4)))
        for source in walk_files(fixture.build):
            target = package / source.relative_to(fixture.build)
            makedirs(target.parent, exist_ok=True)
            copyfile(source, target)

        resource = (Path('recipe/hair-volume') / ('evidence-' + 'y' * 94)
                    / ('registered-' + 'z' * 89) / ('a' * 64 + '.npy'))
        name = resource.as_posix()
        content = b'\x00\x80\xff' * 1853
        source = package / resource
        makedirs(source.parent)
        with open_path(source, 'wb') as stream:
            stream.write(content)
        fixture.character['resources'].append(dict(path=name, kind='npy', sha256=sha256(source)))
        write_json(package / 'character.json', fixture.character)

        destination = fixture.output / 'export'
        self.assertLess(len(str(destination)), 248)
        self.assertGreater(len(str(source)), 260)
        self.assertGreater(len(str(destination / resource)), 260)
        result = export_codex(package, destination, assembly_fixture.SKILL_ROOT / 'assets/runtime', 'isolated-fixture')
        self.assertEqual(result['files'][name], hashlib.sha256(content).hexdigest())
        self.assertEqual(sha256(destination / resource), result['files'][name])
        with zipfile.ZipFile(result['archive']) as archive:
            self.assertIsNone(archive.testzip())
            self.assertCountEqual(archive.namelist(), (*result['files'], 'export-report.json'))
            for member, digest in result['files'].items():
                self.assertEqual(hashlib.sha256(archive.read(member)).hexdigest(), digest, member)
