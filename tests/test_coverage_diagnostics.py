import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.coverage_diagnostics import CoverageRays, RegisteredCoverage, diagnose_transparent_coverage


class CoverageDiagnosticsTest(unittest.TestCase):
    def test_only_same_active_face_side_owner_and_registered_source_can_recover(self):
        base = np.zeros((1, 9, 4), np.uint8)
        base[0, 8, 3] = 7
        active = CoverageRays(np.array([[0, 0, 0, 0, 0, -1, 1, 0, 0]]),
                              np.array([[0, 0, 0, 0, 1, 0, 0, 0, 0]], dtype=bool))
        restored = CoverageRays(np.array([[-1, -1, -1, -1, -1, 0, -1, -1, -1]]),
                                np.zeros((1, 9), bool))
        paint = np.full_like(base, 255)
        donor = RegisteredCoverage(CoverageRays(np.array([[0, 0, 0, 0, 0, 0, 1, 1, 0]]),
                                                np.zeros((1, 9), bool)),
                                   paint, np.array([['source-left', 'source-other', 'source-left',
                                                    'source-left', 'source-left', 'source-left',
                                                    'source-left', 'source-left', 'source-left']]))
        report, labels, names, recovery = diagnose_transparent_coverage(
            base, active, [3, 8], [['source-left', 'source-left'], ['', '']],
            np.zeros((2, 2), bool), restored=restored, donor=donor,
            reference_owner=np.array([[3, 3, 0, -1, 3, 3, 3, 3, 3]]))
        self.assertEqual(recovery.tolist(), [[True] + [False] * 8])
        self.assertEqual(report['sourcesWithRepairPixels'], {'source-left': 1})
        self.assertEqual([names[i] for i in labels[0]], [
            'registeredColorReady', 'activeSurfaceLowCoverage', 'confirmedBackground',
            'activeSurfaceLowCoverage', 'missingRegisteredBacking', 'inactiveSurface',
            'differentPartOnRay', 'activeSurfaceLowCoverage', 'activeSurfaceLowCoverage'])

    def test_unbound_color_can_use_registered_source_without_changing_existing_coverage(self):
        base = np.zeros((1, 4, 4), np.uint8)
        base[0, :3, 3] = 255
        rays = CoverageRays(np.zeros((1, 4), np.int32), np.zeros((1, 4), bool))
        paint = np.full_like(base, 255)
        paint[0, 1, 3] = 254
        source = np.full((1, 4), 'registered')
        result, _, _, repair = diagnose_transparent_coverage(
            base, rays, [2], [['registered'], ['']], [[False], [False]],
            unbound=np.ones((1, 4), bool), donor=RegisteredCoverage(rays, paint, source),
            reference_owner=np.array([[-1, -1, 0, -1]]))
        self.assertEqual(repair.tolist(), [[True, False, False, False]])
        self.assertEqual(result['referenceBackgroundPainted'], 1)
        self.assertEqual(result['pixelCounts']['visibleUnboundColor'], 1)
    def test_shape_evidence_and_proxy_do_not_authorize_art_or_fill_gaps(self):
        base = np.zeros((1, 6, 4), np.uint8)
        base[0, 5, 3] = 255
        active = CoverageRays(np.full((1, 6), -1), np.zeros((1, 6), bool))
        restored = CoverageRays(np.array([[-1, -1, -1, 0, 0, -1]]), np.ones((1, 6), bool))
        report, labels, names, recovery = diagnose_transparent_coverage(
            base, active, [2], [['front-source'], ['']], [[False], [True]], restored=restored,
            proxy=np.array([[False, True, True, True, True, False]]),
            reference_owner=np.array([[8, -1, 0, 2, -1, 0]]),
            wrong_binding=np.array([[False, False, False, False, True, False]]))
        self.assertEqual([names[i] for i in labels[0]], [
            'missingDrawnGeometry', 'proxyOnly', 'confirmedBackground',
            'unregisteredBackSurface', 'wrongBinding', 'visible'])
        self.assertEqual(report['referenceBackgroundPainted'], 1)
        self.assertEqual(report['proxyOnLowCoverage'], 4)
        self.assertFalse(recovery.any())
        inferred_back = next(x for x in report['byPart'] if x['classification'] == 'unregisteredBackSurface')
        self.assertEqual(inferred_back, dict(classification='unregisteredBackSurface', owner=2, side='back',
                                            active=False, sourceEvidence='inferred', pixels=1, box=[3, 0, 1, 1]))


if __name__ == '__main__':
    unittest.main()
