import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image


SCRIPTS = Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'


class ProjectConcurrencyTest(unittest.TestCase):
    def cli(self, *args, expected=0):
        result = subprocess.run([sys.executable, '-X', 'utf8', str(SCRIPTS / 'pet.py'),
                                 *map(str, args)], capture_output=True, text=True,
                                encoding='utf8', timeout=15)
        self.assertEqual(result.returncode, expected, result.stderr)
        return result

    def test_writer_contention_leaves_project_and_other_commands_available(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            project, other = directory / 'project', directory / 'other'
            self.cli('init', '--workspace', project)
            self.cli('init', '--workspace', other)
            image = directory / 'image.png'
            Image.new('RGBA', (8, 8), (50, 120, 175, 255)).save(image)
            manifest = project / 'project.json'
            before = manifest.read_bytes()

            lock_program = '''
from petgen.project_lock import project_write_lock
import sys
with project_write_lock(sys.argv[1]):
    print('ready', flush=True)
    sys.stdin.read()
'''
            argv = [sys.executable, '-c', lock_program, str(project)]
            with subprocess.Popen(argv, cwd=SCRIPTS, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, encoding='utf8') as holder:
                try:
                    self.assertEqual(holder.stdout.readline().strip(), 'ready')
                    alias = project / '..' / project.name
                    blocked = self.cli('import', '--project', alias, '--file', image, expected=1)
                    self.assertIn('Retry when it finishes', blocked.stderr)
                    init = self.cli('init', '--workspace', project, expected=1)
                    self.assertIn('Retry when it finishes', init.stderr)
                    self.assertEqual(manifest.read_bytes(), before)
                    self.assertFalse((project / 'inputs').exists())
                    self.cli('status', '--project', project)
                    self.cli('import', '--project', other, '--file', image)
                finally:
                    holder.kill()

            self.cli('import', '--project', project, '--file', directory / 'missing.png', expected=1)
            self.assertEqual(manifest.read_bytes(), before)
            imported = self.cli('import', '--project', project, '--file', image)
            self.assertEqual(json.loads(imported.stdout)['id'],
                             json.loads(manifest.read_bytes())['references'][0]['id'])
