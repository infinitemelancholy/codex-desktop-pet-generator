import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import Timer
import unittest
from unittest.mock import patch

import test_assembly_regression as assembly_fixture

from petgen import assembly, deployment, project
from petgen.cli import main


HOST_ID = 'isolated-test-host'
TARGET_ID = 'isolated-test-sprite'


class FixtureRuntimeBridge:
    """Physical host substitute used by the actual watcher child process."""

    def __init__(self, package_root, host_id, character_id, *, runtime_root, package_version):
        self.state_root = Path(os.environ['PETGEN_TEST_FIXTURE_STATE'])
        self.active = self.state_root / 'visible-fixture.json'
        self.identity = dict(hostId=host_id, characterId=character_id, packageVersion=package_version)
        self.connected = False
        self.bindings = self.state_root / 'fixture-lifecycle.jsonl'
        self.dependencies = None

    def record(self, operation):
        with self.bindings.open('a', encoding='utf8') as log:
            print(json.dumps(dict(operation=operation, revision=self.identity['packageVersion'])), file=log)

    def connect(self, adapter, *, native_sprite_target=None):
        if native_sprite_target not in (TARGET_ID, None) or self.identity['hostId'] != HOST_ID:
            raise ValueError('Fixture must use its sole isolated host')
        failure = self.state_root / 'fail-next-connect'
        if failure.is_file() and failure.read_text('utf8') == self.identity['packageVersion']:
            failure.unlink()
            self.record('rejected')
            raise RuntimeError('Fixture rejected connection')
        if self.active.exists():
            raise RuntimeError('Another fixture watcher owns the host')
        project.write_json(self.active, self.identity)
        self.connected = True
        self.dependencies = dict(root=str(adapter), transport=project.sha256(adapter / 'native_transport.py'),
                                 lazyAssets=project.sha256(adapter / 'lazy_assets.py'))
        self.record('opened')

    def pulse(self):
        return dict(**self.identity, modelVisible=True, motionReady=True, fixtureDependencies=self.dependencies)

    def native_window_bounds(self):
        return dict(targetId=TARGET_ID, source='isolated fixture')

    def close(self):
        if self.connected:
            self.active.unlink()
            self.connected = False
            self.record('closed')


class InstallTransactionTest(unittest.TestCase):
    def setUp(self):
        fixture = assembly_fixture.AssemblyRegressionTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.freeze()
        self.project = fixture.project
        self.state = fixture.output / 'isolated-local-state'
        self.state.mkdir()
        self.registry = self.state / 'registry.json'
        self.active = self.state / 'visible-fixture.json'
        self.processes = []
        self.addCleanup(self.close_children)
        self.skill = fixture.output / 'current-skill'
        runtime = self.skill / 'assets/runtime'
        shutil.copytree(assembly_fixture.SKILL_ROOT / 'assets/runtime', runtime)
        self.support = {name: (runtime / name).read_bytes() for name in ('native_transport.py', 'lazy_assets.py')}
        _, document = project.load_project(self.project)
        with patch.object(assembly, 'SKILL_ROOT', self.skill):
            for revision in ('first', 'second'):
                self.version_support(revision)
                result = assembly.assemble_builds(self.project, {'classic': 'frozen'}, revision=revision)
                document['builds'].append(result['buildRecord'])
        self.version_support('current-skill')
        project.write_json(self.project / 'project.json', document)
        self.initial_project = (self.project / 'project.json').read_bytes()
        self.review = fixture.output / 'fixture-review-only.txt'
        self.review.write_text('Diagnostic fixture evidence for isolated installation tests.\n', encoding='utf8')
        self.context = contextlib.ExitStack()
        self.addCleanup(self.context.close)
        self.context.enter_context(patch.object(project, 'DATA_ROOT', self.state))
        self.context.enter_context(patch.object(deployment, 'DATA_ROOT', self.state))
        self.context.enter_context(patch.object(deployment, 'SKILL_ROOT', self.skill))
        self.context.enter_context(patch.object(deployment, 'inspect_host', self.inspect_fixture))
        self.real_popen = subprocess.Popen
        self.context.enter_context(patch.object(deployment.subprocess, 'Popen', self.launch_fixture))
        for revision in ('first', 'second'):
            ledger = self.ledger(revision)
            gates = [gate for gate, row in ledger['gates'].items() if row['gate'] != 'installed']
            self.record_evidence(revision, gates, self.review)

    def version_support(self, version):
        for name, content in self.support.items():
            (self.skill / 'assets/runtime' / name).write_bytes(content + f'\n# Fixture version {version}.\n'.encode())

    @staticmethod
    def load(path):
        return json.loads(path.read_text('utf8'))

    def ledger(self, revision):
        return self.load(self.project / 'evidence' / revision / 'quality.json')

    def execute(self, command, revision, *flags, expected=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = main([command, '--project', str(self.project), '--revision', revision, *flags])
        self.assertEqual(status, expected, stderr.getvalue())
        return stderr.getvalue() if status else json.loads(stdout.getvalue())

    def record_evidence(self, revision, gates, path):
        flags = [argument for gate in gates for argument in ('--gate', gate)]
        self.execute('record-evidence', revision, *flags, '--status', 'passed', '--evidence', str(path))

    def inspect_fixture(self, _):
        return dict(hostId=HOST_ID, targetId=TARGET_ID, spriteVisible=not self.active.exists(),
                    owner='local-model' if self.active.exists() else 'native-sprite')

    def launch_fixture(self, arguments, **options):
        args = list(arguments)
        assert args[1:4] == ['-X', 'utf8', '-c'] and 'from petgen.deployment import watch' in args[4]
        prelude = ("import sys;sys.path.insert(0,sys.argv[1]);"
                   f"sys.path.insert(0,{str(Path(__file__).parent)!r});"
                   "from pathlib import Path;"
                   "from petgen import deployment;"
                   "from test_install_transactions import FixtureRuntimeBridge;"
                   "deployment.RuntimeBridge=FixtureRuntimeBridge;"
                   f"deployment.SKILL_ROOT=Path({str(self.skill)!r});")
        args[4] = prelude + args[4]
        env = dict(os.environ, PETGEN_TEST_FIXTURE_STATE=str(self.state),
                   LOCALAPPDATA=str(self.state))
        process = self.real_popen(args, env=env, **options)
        self.processes.append(process)
        return process

    def close_children(self):
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)

    def install(self, revision):
        receipt = self.execute('install', revision, '--host-id', HOST_ID)
        self.assertEqual(receipt['state'], 'installed')
        self.assertEqual(receipt['ready']['initialNativeWindow']['source'], 'isolated fixture')
        self.assert_active(revision, Path(receipt['sessionRoot']))
        package = Path(receipt['packageRoot'])
        for path, expected in receipt['files'].items():
            self.assertEqual(project.sha256(package / path), expected, path)
        self.assertEqual(self.load(package / 'manifest.json')['petId'], HOST_ID)
        dependencies = self.load(Path(receipt['sessionRoot']) / 'status.json')['snapshot']['fixtureDependencies']
        self.assertEqual(dependencies, dict(root=str(package.resolve()),
                                           transport=receipt['files']['native_transport.py'],
                                           lazyAssets=receipt['files']['lazy_assets.py']))
        self.assertNotEqual(dependencies['transport'], project.sha256(self.skill / 'assets/runtime/native_transport.py'))
        return receipt

    def assert_active(self, revision, session):
        self.assertEqual(self.load(self.active)['packageVersion'], revision)
        self.assertEqual(self.load(self.registry)['activeInstallation'], str(session))
        self.assertEqual(self.load(self.project / 'project.json')['installedRevision'], revision)
        self.assertEqual(self.load(session / 'status.json')['state'], 'ready')

    def assert_lifecycle(self, expected):
        entries = (self.state / 'fixture-lifecycle.jsonl').read_text('utf8').splitlines()
        events = [json.loads(entry) for entry in entries]
        self.assertEqual([(event['operation'], event['revision']) for event in events], expected)

    def test_upgrade_and_two_rollbacks_restore_registry_and_previous_receipts(self):
        first = self.install('first')
        first_session = Path(first['sessionRoot'])
        # Recreate the prior installer layout to exercise a real restored legacy session.
        old_dependencies = Path(first['packageRoot']) / 'dependencies'
        old_dependencies.mkdir()
        for name in self.support:
            source = Path(first['packageRoot']) / name
            shutil.copyfile(source, old_dependencies / name)
            first['files'][str(Path('dependencies') / name)] = project.sha256(source)
        project.write_json(first_session / 'receipt.json', first)
        config = self.load(first_session / 'watch.json')
        config['dependencyRoot'] = str(old_dependencies)
        project.write_json(first_session / 'watch.json', config)
        first_receipt = (first_session / 'receipt.json').read_bytes()
        first_registry = self.registry.read_bytes()
        second = self.install('second')
        second_session = Path(second['sessionRoot'])
        self.assertNotEqual(first['files']['native_transport.py'], second['files']['native_transport.py'])
        self.assertEqual(second['registryBefore'], json.loads(first_registry))
        self.assertEqual(self.load(first_session / 'status.json')['state'], 'stopped')
        gate = 'action:classic:idle/installed'
        self.record_evidence('second', [gate], self.review)
        second_receipt = (second_session / 'receipt.json').read_bytes()
        second_registry = self.registry.read_bytes()
        old_transport = old_dependencies / 'native_transport.py'
        raw = old_transport.read_bytes()
        old_transport.write_bytes(raw + b'\n# Unexpected transport text.\n')
        error = self.execute('rollback', 'second', expected=1)
        self.assertIn('Installed dependency differs from its receipt: native_transport.py', error)
        self.assert_active('second', second_session)
        self.assertEqual(self.registry.read_bytes(), second_registry)
        self.assertEqual((second_session / 'receipt.json').read_bytes(), second_receipt)
        self.assertEqual(self.ledger('second')['gates'][gate]['status'], 'passed')
        old_transport.write_bytes(raw)
        self.version_support('current-skill-upgraded')

        rolled_back = self.execute('rollback', 'second')
        self.assertEqual(rolled_back['restoredRevision'], 'first')
        self.assert_active('first', first_session)
        self.assertEqual(first_receipt, (first_session / 'receipt.json').read_bytes())
        self.assertEqual(first_registry, self.registry.read_bytes())
        dependencies = self.load(first_session / 'status.json')['snapshot']['fixtureDependencies']
        self.assertEqual(dependencies, dict(root=str(old_dependencies.resolve()),
                                           transport=first['files']['native_transport.py'],
                                           lazyAssets=first['files']['lazy_assets.py']))
        self.assertNotEqual(dependencies['transport'], project.sha256(self.skill / 'assets/runtime/native_transport.py'))
        self.assertEqual(self.load(second_session / 'status.json')['state'], 'stopped')
        self.assertEqual(self.load(second_session / 'receipt.json')['state'], 'rolled-back')
        rolled_gate = self.ledger('second')['gates'][gate]
        self.assertEqual(rolled_gate['status'], 'unrun')
        self.assertEqual(rolled_gate['history'][-1]['status'], 'passed')

        uninstalled = self.execute('rollback', 'first')
        self.assertIsNone(uninstalled['restoredRevision'])
        self.assertFalse(self.registry.exists())
        self.assertFalse(self.active.exists())
        self.assertEqual((self.project / 'project.json').read_bytes(), self.initial_project)
        self.assertEqual(self.load(first_session / 'status.json')['state'], 'stopped')
        self.assertEqual(self.load(first_session / 'receipt.json')['state'], 'rolled-back')
        self.assertEqual([process.wait(timeout=5) for process in self.processes], [0, 0, 1, 0, 0])
        self.assert_lifecycle([
            ('opened', 'first'), ('closed', 'first'), ('opened', 'second'), ('closed', 'second'),
            ('opened', 'second'), ('closed', 'second'), ('opened', 'first'), ('closed', 'first'),
        ])

    def test_failed_candidate_returns_to_previous_live_installation(self):
        first = self.install('first')
        first_session = Path(first['sessionRoot'])
        first_receipt = (first_session / 'receipt.json').read_bytes()
        first_registry = self.registry.read_bytes()
        first_project = (self.project / 'project.json').read_bytes()
        gate = 'action:classic:idle/installed'
        self.record_evidence('first', [gate], self.review)
        first_ledger = self.ledger('first')
        self.version_support('current-skill-upgraded')

        for revision in ('second', 'first'):
            with self.subTest(revision=revision):
                (self.state / 'fail-next-connect').write_text(revision, encoding='utf8')
                error = self.execute('install', revision, '--host-id', HOST_ID, expected=1)
                self.assertIn('Fixture rejected connection', error)
                self.assert_active('first', first_session)
                dependencies = self.load(first_session / 'status.json')['snapshot']['fixtureDependencies']
                self.assertEqual(dependencies['transport'], first['files']['native_transport.py'])
                self.assertEqual(dependencies['lazyAssets'], first['files']['lazy_assets.py'])
                failed_session = next(path for path in (self.project / 'installs').glob(revision+'-*')
                                      if path != first_session)
                self.assertEqual(self.load(failed_session / 'status.json')['state'], 'failed')
                self.assertEqual(self.load(failed_session / 'receipt.json')['state'], 'failed')
                self.assertEqual(first_receipt, (first_session / 'receipt.json').read_bytes())
                self.assertEqual(first_registry, self.registry.read_bytes())
                self.assertEqual(first_project, (self.project / 'project.json').read_bytes())
                self.assertEqual(first_ledger, self.ledger('first'))
        self.execute('rollback', 'first')
        self.assertEqual([process.wait(timeout=5) for process in self.processes], [0, 1, 0, 1, 0])
        self.assert_lifecycle([
            ('opened', 'first'), ('closed', 'first'), ('rejected', 'second'), ('opened', 'first'),
            ('closed', 'first'), ('rejected', 'first'), ('opened', 'first'), ('closed', 'first'),
        ])

    @unittest.skipUnless(os.name == 'nt', 'Windows file sharing semantics')
    def test_rollback_waits_for_windows_status_handle(self):
        import _winapi

        first = self.install('first')
        session = Path(first['sessionRoot'])
        status = session / 'status.json'
        handle = _winapi.CreateFile(str(status), _winapi.GENERIC_READ, 0, 0,
                                    _winapi.OPEN_EXISTING, 0, 0)
        release = Timer(.22, _winapi.CloseHandle, (handle,))
        release.start()
        try:
            self.execute('rollback', 'first')
        finally:
            release.join()
        self.assertEqual(self.load(status)['state'], 'stopped')
        self.assertFalse(self.registry.exists())
        self.assertEqual((self.project / 'project.json').read_bytes(), self.initial_project)
        self.assertEqual([process.wait(timeout=5) for process in self.processes], [0])
        self.assert_lifecycle([('opened', 'first'), ('closed', 'first')])
