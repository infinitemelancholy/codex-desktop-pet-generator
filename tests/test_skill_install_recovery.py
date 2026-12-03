from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SKILL_SOURCE = Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet'
sys.path.insert(0, str(SKILL_SOURCE / 'scripts'))
import install_skill


class SkillInstallRecoveryTest(unittest.TestCase):
    def test_interrupted_upgrade_restores_previous_skill(self):
        for point in ('after-displacement', 'before-activation', 'after-activation'):
            with self.subTest(point=point), TemporaryDirectory() as directory:
                home, backups = (Path(directory).resolve() / name for name in ('codex', 'backups'))
                installed = install_skill.install(SKILL_SOURCE, home, backups)
                target = Path(installed['target'])
                (target / 'local-note.txt').write_text('previous local contents', encoding='utf8')
                original = install_skill.inventory(target)
                rename = install_skill.fs.rename

                def interrupt(source, destination):
                    if point == 'before-activation' and source.name == 'candidate':
                        raise KeyboardInterrupt
                    rename(source, destination)
                    if (point == 'after-displacement' and source == target and destination.name == 'previous'
                            or point == 'after-activation' and source.name == 'candidate'):
                        raise KeyboardInterrupt

                with patch.object(install_skill.fs, 'rename', interrupt), self.assertRaises(KeyboardInterrupt):
                    install_skill.install(SKILL_SOURCE, home, backups)
                self.assertEqual(install_skill.inventory(target), original)
                backup, = backups.iterdir()
                self.assertEqual(install_skill.inventory(backup), original)

    def test_second_install_cannot_enter_active_swap(self):
        with TemporaryDirectory() as directory:
            home, backups = (Path(directory).resolve() / name for name in ('codex', 'backups'))
            installed = install_skill.install(SKILL_SOURCE, home, backups)
            target = Path(installed['target'])
            audit_script = Path('assets/audit/stream_appearance.js')
            self.assertEqual((target / audit_script).read_bytes(), (SKILL_SOURCE / audit_script).read_bytes())
            rename = install_skill.fs.rename

            def overlap(source, destination):
                if source.name == 'candidate' and destination == target:
                    self.assertFalse(target.exists())
                    with self.assertRaisesRegex(RuntimeError, 'Another command is updating codex-anime-pet'):
                        install_skill.install(SKILL_SOURCE, home, backups)
                rename(source, destination)

            with patch.object(install_skill.fs, 'rename', overlap):
                upgraded = install_skill.install(SKILL_SOURCE, home, backups)
            self.assertEqual(install_skill.inventory(target), installed['inventory'])
            self.assertEqual(install_skill.inventory(Path(upgraded['backup'])), installed['inventory'])
