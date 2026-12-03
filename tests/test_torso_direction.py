from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.torso_direction import summarize_torso_direction


class TorsoDirectionTest(unittest.TestCase):
    def setUp(self):
        self.rig = dict(joint_names=['pelvis_pivot', 'shirt', 'femur'], joint_parents=[-1, 0, 0])
        self.mapping = {'pelvis_pivot': ['right_hip', 'left_hip'],
                        'shirt': ['left_shoulder', 'right_shoulder'], 'femur': 'right_knee'}
        self.aim = dict(pelvis_pivot='shirt')
        self.frames = [dict(index=i, sourceFrameId=f'video:{i}', ptsMs=1001.5 + (i-25)*33.125,
                            durationMs=33.125, shotId=0) for i in range(25, 32)]
        rows = [dict(sourceFrameId=row['sourceFrameId'], sourcePtsMs=row['ptsMs'],
                     detectionState='detected', inferenceKind='detected-person',
                     jointObservations=[]) for row in self.frames]
        rows[0].update(inferenceKind='held-first-pose', heldFromSourceFrameId='video:26')
        rows[1]['directionResiduals'] = [dict(parent='pelvis_pivot', child='shirt')]
        rows[2]['interpolatedParentRotations'] = ['pelvis_pivot']
        rows[3].update(jointObservations=[dict(joint='shirt', state='low-confidence')])
        rows[4].update(jointObservations=[dict(joint='shirt', state='low-confidence')])
        rows[5].update(inferenceKind='held-last-pose', heldFromSourceFrameId='video:29')
        rows[6].update(inferenceKind='full-frame-inferred', directionResiduals=rows[1]['directionResiduals'])
        self.clip = dict(sampleMode='source-continuous', sourceStartPtsMs=1001.5, observationEvidence=rows,
                         frames=[*self.frames, self.frames[-1]])

    def coverage(self, **kwargs):
        return summarize_torso_direction(self.clip, self.frames, self.rig, self.mapping, **kwargs)

    def test_groups_frozen_exposures_with_raw_and_action_clocks(self):
        out = self.coverage(aim_children=self.aim)
        self.assertEqual(out['counts'], dict(observed=1, bridged=1, unmeasured=5))
        self.assertEqual(out['frameCount'], 7)
        self.assertEqual([(r['state'], r['reason'], r['first']['index'], r['last']['index'])
                          for r in out['intervals']],
                         [('unmeasured', 'held-first-pose', 25, 25),
                          ('observed', 'direct-torso-direction', 26, 26),
                          ('bridged', 'interpolated-torso-direction', 27, 27),
                          ('unmeasured', 'low-confidence', 28, 29),
                          ('unmeasured', 'held-last-pose', 30, 30),
                          ('unmeasured', 'unverified-subject', 31, 31)])
        low = out['intervals'][3]
        self.assertEqual(low['first'], dict(index=28, sourceFrameId='video:28', sourcePtsMs=1100.875, actionTimeMs=99.375))
        self.assertEqual(low['last']['actionTimeMs'], 132.5)
        self.assertEqual(out['intervals'][4]['heldFromSourceFrameId'], 'video:29')

    def test_does_not_join_a_camera_cut_or_guess_an_ambiguous_rotation(self):
        self.assertEqual(self.coverage()['reason'], 'no-explicit-torso-direction')
        self.assertEqual(self.coverage(aim_children=self.aim,
                                       aim_spans={'pelvis_pivot': ['shirt', 'femur']})['status'], 'not-assessable')
        self.frames[4]['shotId'] = 1
        out = self.coverage(aim_children=self.aim)
        self.assertEqual([r['last']['index'] for r in out['intervals'] if r['reason'] == 'low-confidence'], [28, 29])
        self.clip['sampleMode'] = 'hold'
        self.assertEqual(self.coverage(aim_children=self.aim)['reason'], 'no-continuous-source')


if __name__ == '__main__':
    unittest.main()
