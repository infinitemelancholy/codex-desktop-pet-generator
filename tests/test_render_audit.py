from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.render_audit import RenderedSample, audit_rendered_components


def assemble_capture(*, fragment=False, attribution=True):
    rgba = np.zeros((120, 120, 4), np.uint8)
    ids = np.full((120, 120), -1, np.int32)
    pieces = [
        (slice(24, 97), slice(29, 88), 0),
        (slice(18, 26), slice(8, 17), 1),
        (slice(44, 50), slice(96, 105), 2),
    ]
    if fragment:
        pieces.append((slice(90, 94), slice(94, 97), 0))
    for y, x, face in pieces:
        rgba[y, x] = [155, 170, 220, 255]
        ids[y, x] = face
    return RenderedSample('frame-0', rgba, ids if attribution else None)


class RenderAuditTest(unittest.TestCase):
    def audit(self, sample, **requirements):
        return audit_rendered_components([sample], [5, 7, 5], body_owners=[5],
                                         protected_faces=[2], detached_owners=[7], **requirements)

    def test_registered_prop_and_occluded_palm_remain_valid(self):
        clean = self.audit(assemble_capture(), required_ids=['frame-0'])
        self.assertEqual(clean['status'], 'pass')
        self.assertEqual(clean['totals'], {'declared_detached': 1, 'protected_anatomy': 1})
        fragment = self.audit(assemble_capture(fragment=True), required_ids=['frame-0'])
        self.assertEqual(fragment['status'], 'review_required')
        self.assertEqual(fragment['totals'], {'declared_detached': 1, 'protected_anatomy': 1,
                                              'suspected_body_fragment': 1})

    def test_limited_or_missing_coverage_has_no_pass(self):
        sample = assemble_capture()
        self.assertEqual(self.audit(sample)['status'], 'unassessed')
        result = self.audit(sample, required_ids=['frame-0', 'frame-1'])
        self.assertEqual(result['status'], 'unassessed')
        self.assertEqual(result['missingCaptures'], ['frame-1'])

    def test_unattributed_rgba_is_a_review_lead_only(self):
        result = self.audit(assemble_capture(attribution=False), required_ids=['frame-0'])
        self.assertEqual(result['status'], 'review_required')
        self.assertEqual(result['totals'], {'unattributed': 2})
        self.assertFalse(result['coverageComplete'])
        rgba = np.zeros((80, 80, 4), np.uint8)
        rgba[20:60, 20:60] = 255
        opaque = RenderedSample('frame-0', rgba, np.full((80, 80), -1, np.int32))
        self.assertEqual(self.audit(opaque, required_ids=['frame-0'])['status'], 'unassessed')

    def test_rejects_foreign_face_ids(self):
        sample = assemble_capture()
        sample.face_ids[25, 30] = 3
        with self.assertRaisesRegex(ValueError, 'Face IDs must'):
            self.audit(sample)


if __name__ == '__main__':
    unittest.main()
