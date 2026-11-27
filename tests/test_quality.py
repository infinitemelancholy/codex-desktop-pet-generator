from pathlib import Path
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / 'skills' / 'codex-anime-pet' / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from petgen.quality import (apply_capabilities, complete_coverage, create_ledger, installation_readiness,
                            record_evidence, refresh_evidence, summarize)


class EvidenceStatusTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.report = Path(folder.name) / 'review.txt'
        self.report.write_text('Original review artifact', encoding='utf8')
        self.ledger = create_ledger(['default'], revision='frozen', actions=['idle'])
        self.ledger['requiredCapabilities'] = {'default': dict(actions=['idle'], reachableEdges=[])}
        self.gate = 'model:default/visual'

    def record(self, ledger, gates, status='passed'):
        return record_evidence(ledger, gates, status, revision='frozen', evidence=[self.report])

    def test_live_report_preserves_failed_decision_then_reports_stale_file(self):
        ledger = self.record(self.ledger, self.gate, 'failed')
        self.assertEqual(summarize(ledger)['coverage']['models']['gates']['visual']['failed'], 1)
        self.report.write_text('Review was replaced', encoding='utf8')
        stale = summarize(ledger)
        self.assertEqual(stale['coverage']['models']['gates']['visual']['blocked'], 1)
        self.assertEqual(stale['evidenceIssues'][self.gate]['paths'], [str(self.report.resolve())])
        self.assertEqual(ledger['gates'][self.gate]['status'], 'failed')
        refreshed = self.record(refresh_evidence(ledger), self.gate)
        self.assertFalse(summarize(refreshed)['evidenceIssues'])
        self.assertEqual(summarize(refreshed)['coverage']['models']['gates']['visual']['passed'], 1)

    def test_deleted_evidence_blocks_consumed_gate_and_acceptance(self):
        preinstall = [key for key, value in self.ledger['gates'].items() if value['gate'] != 'installed']
        ledger = self.record(self.ledger, preinstall)
        ledger = self.record(ledger, 'userAccepted')
        before = summarize(ledger)
        self.assertTrue(before['preInstallGatesPassed'])
        self.assertFalse(before['allRequiredGatesPassed'])
        self.assertEqual(before['userAccepted'], 'passed')
        self.report.unlink()
        after = summarize(ledger)
        self.assertTrue(after['coverageComplete'])
        self.assertFalse(after['preInstallGatesPassed'])
        self.assertEqual(after['userAccepted'], 'blocked')
        self.assertEqual(set(after['evidenceIssues']), set(preinstall) | {'userAccepted'})
        self.assertFalse(installation_readiness(ledger)['installationReady'])

    def test_missing_gate_is_reported_for_declared_assembly(self):
        identity = 'assembly:frozen'
        self.ledger['items'][identity] = dict(category='assemblies', outfit='default', dependencies=['model:default'])
        missing = [f'{identity}/{gate}' for gate in ('installed', 'native', 'structure', 'visual')]
        summary = summarize(self.ledger)
        self.assertFalse(summary['coverageComplete'])
        self.assertEqual(summary['missingGates'], missing)
        completed = complete_coverage(self.ledger)
        self.assertTrue(summarize(completed)['coverageComplete'])
        self.assertEqual([completed['gates'][gate]['status'] for gate in missing], ['unrun'] * 4)

    def test_expired_native_install_receipt_leaves_preinstall_decision_intact(self):
        installed_artifact = self.report.with_name('installed.txt')
        installed_artifact.write_text('Fixture installation receipt', encoding='utf8')
        preinstall = [key for key, value in self.ledger['gates'].items() if value['gate'] != 'installed']
        installed = [key for key, value in self.ledger['gates'].items() if value['gate'] == 'installed']
        ledger = self.record(self.ledger, preinstall)
        ledger = record_evidence(ledger, installed, 'passed', revision='frozen', evidence=[installed_artifact])
        self.assertTrue(summarize(ledger)['allRequiredGatesPassed'])
        installed_artifact.unlink()
        summary = summarize(ledger)
        self.assertTrue(summary['preInstallGatesPassed'])
        self.assertFalse(summary['allRequiredGatesPassed'])
        self.assertEqual(set(summary['evidenceIssues']), set(installed))
        self.assertEqual(summary['userAccepted'], 'unrun')

    def test_historical_decision_with_empty_artifact_list_is_blocked(self):
        self.ledger['gates'][self.gate].update(status='passed')
        summary = summarize(self.ledger)
        self.assertEqual(summary['coverage']['models']['gates']['visual']['blocked'], 1)
        self.assertEqual(summary['evidenceIssues'][self.gate]['paths'], [])

    def test_unavailable_action_rejects_one_pass_batch_and_refreshes_legacy_claim(self):
        gate = 'action:default:idle/visual'
        carried = self.record(self.ledger, gate)['gates'][gate]['evidence']
        ledger = apply_capabilities(
            self.ledger, required=self.ledger['requiredCapabilities'],
            executable={'default': dict(actions=[], reachableEdges=[])})
        with self.assertRaisesRegex(ValueError, 'unavailable action: '+gate):
            self.record(ledger, [self.gate, gate])
        self.assertEqual(ledger['gates'][self.gate]['status'], 'unrun')
        self.assertEqual(ledger['gates'][gate]['status'], 'blocked')
        ledger['gates'][gate].update(status='passed', evidence=carried)
        summary = summarize(ledger)
        self.assertEqual(summary['coverage']['actions']['gates']['visual']['blocked'], 1)
        self.assertFalse(summary['preInstallGatesPassed'])


class TransitionReadinessTest(unittest.TestCase):
    def setUp(self):
        self.actions = ['idle', 'motion.audit']
        self.forward = dict(fromAction='idle', toAction='motion.audit')
        self.reverse = dict(fromAction='motion.audit', toAction='idle')
        self.required = {'default': dict(actions=self.actions, reachableEdges=[self.forward])}
        self.ledger = create_ledger(['default'], revision='frozen', actions=self.actions)
        for gate_id in self.ledger['gates']:
            self.ledger = record_evidence(self.ledger, gate_id, 'passed', evidence=[__file__],
                                          revision='frozen', note='Synthetic gate record')

    def test_missing_directed_edge_blocks_despite_passing_gates(self):
        expected = [dict(item='transition:default:idle->motion.audit', outfit='default',
                         **self.forward)]
        wrong_direction = {'default': dict(actions=self.actions, reachableEdges=[self.reverse])}
        missing_edge = {'default': dict(actions=self.actions, reachableEdges=[]),
                        'other': self.required['default']}
        for executable in (wrong_direction, missing_edge):
            with self.subTest(executable=executable):
                ledger = apply_capabilities(self.ledger, required=self.required, executable=executable)
                readiness = installation_readiness(ledger)
                summary = summarize(ledger)
                self.assertEqual(readiness['pendingGates'], [])
                self.assertEqual(readiness['unavailableRequiredActions'], [])
                self.assertEqual(readiness['unavailableRequiredTransitions'], expected)
                self.assertFalse(readiness['installationReady'])
                self.assertTrue(summary['coverageComplete'])
                self.assertEqual(summary['unavailableRequiredTransitions'], expected)
                self.assertFalse(summary['preInstallGatesPassed'])
                self.assertFalse(summary['allRequiredGatesPassed'])

    def test_matching_directed_edge_preserves_readiness(self):
        executable = {'default': dict(actions=self.actions, reachableEdges=[
            dict(self.forward, triggers=['input']), self.reverse,
        ])}
        ledger = apply_capabilities(self.ledger, required=self.required, executable=executable)
        readiness = installation_readiness(ledger)
        summary = summarize(ledger)
        self.assertEqual(readiness['unavailableRequiredTransitions'], [])
        self.assertTrue(readiness['installationReady'])
        self.assertTrue(summary['preInstallGatesPassed'])
        self.assertTrue(summary['allRequiredGatesPassed'])

    def test_legacy_ledger_without_executable_inventory_preserves_readiness(self):
        for ledger in (self.ledger, dict(self.ledger, requiredCapabilities=self.required)):
            with self.subTest(explicit_requirements='requiredCapabilities' in ledger):
                readiness = installation_readiness(ledger)
                self.assertEqual(readiness['unavailableRequiredTransitions'], [])
                self.assertTrue(readiness['installationReady'])


if __name__ == '__main__':
    unittest.main()
