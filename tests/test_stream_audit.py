import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.stream_audit import _analyze, _check_source


def draw(*, core_face=0, extra=False, unbound=False):
    rgba = np.zeros((80,80,4), np.uint8)
    labels = rgba.copy()
    for y,x,face in ((slice(22,70),slice(24,61),core_face),
                     (slice(6,18),slice(4,15),2)):
        rgba[y,x] = [192,40,165,255]
        labels[y,x] = [face+1,0,96,255]
    if extra:
        rgba[70:74,67:71] = [192,40,165,255]
        labels[70:74,67:71] = [2,0,96,255]
    if unbound:
        labels[28:30,31:33,2] = 32
    return rgba.tobytes()+labels.tobytes()


def plan():
    return dict(width=80,height=80, owners=[5,5,7], hasFaceIds=True, hasMaterialIds=True,
        protectedRanges=[], detachedOwners=[7],durationMs=80,loop=False,clocked=True,
        plan=[dict(timeMs=0,sourcePtsMs=1000,sourceFrameId='frame:4'),
              dict(timeMs=40,sourcePtsMs=1040,sourceFrameId='frame:5'),
              dict(timeMs=80,sourcePtsMs=1040,sourceFrameId='frame:5')])


def analyze(directory, *draws):
    messages=[]
    for angle, batch in enumerate(draws):
        messages.extend([(f'batch/{angle}/0', b''.join(batch)),(f'angle/{angle}',b'{}')])
    messages.append(('done',b''))
    return _analyze(iter(messages).__next__,plan(),tuple(22.5*i for i in range(len(draws))),directory)


class SourceExposureAuditTest(unittest.TestCase):
    def test_legal_prop_and_pink_texture_do_not_trigger_failure(self):
        with TemporaryDirectory() as output:
            directory = Path(output)
            angles, summary = analyze(directory,[draw()]*3,[draw()]*3)
            self.assertEqual(summary['status'], 'pass')
            self.assertEqual(summary['totals'], {'declared_detached':6})
            self.assertEqual(angles[0]['materialPixels']['unbound'],0)
            self.assertEqual(list(directory.iterdir()),[])

    def test_single_exposure_keeps_failure_and_face_attribution_from_another_angle(self):
        with TemporaryDirectory() as output:
            angles, summary = analyze(Path(output),
                [draw(),draw(extra=True,unbound=True),draw()], [draw(core_face=1)]*3)
            self.assertEqual(summary['observedCaptures'],6)
            self.assertEqual(summary['totals'],{'declared_detached':6,'suspected_body_fragment':1})
            self.assertEqual(angles[0]['materialPixels']['unbound'],4)
            self.assertEqual(angles[0]['materialAffectedCaptures']['unbound'],1)
            self.assertEqual(angles[1]['materialPixels']['unbound'],0)
            witnesses = angles[0]['witnesses']
            self.assertEqual({record['key'] for record in witnesses.values()},{1})
            self.assertEqual(witnesses['mostDistantDetached']['components'][0]['box'],[67,70,4,4])
            self.assertTrue((Path(output)/witnesses['largestMissingMaterial']['ids']).is_file())
            self.assertEqual(angles[1]['witnesses'],{})

    def test_independent_source_record_checks_held_and_terminal_frames(self):
        with TemporaryDirectory() as output:
            directory = Path(output)
            source_dir = directory/'recipe/motion-references'
            source_dir.mkdir(parents=True)
            (directory/'motion-reference-report.json').write_text(json.dumps({'motionOverrideReport':[
                dict(actionId='action', observationReferenceId='source', sourceFrameCount=2,
                    actorSelection={'sourceSegments':[dict(firstFrame=5,lastFrame=5,mode='hold-last')]})]}))
            (source_dir/'source.json').write_text(json.dumps({'frames':[
                dict(index=4,ptsMs=1000,durationMs=40,sourceFrameId='frame:4'),
                dict(index=5,ptsMs=1040,durationMs=40,sourceFrameId='frame:5')]}))
            metadata = plan()
            result = _check_source(directory,'action',metadata)
            self.assertEqual(result['status'],'verified')
            self.assertTrue(result['distinctTerminalKey'])
            self.assertEqual(result['declaredHeldExposures'],1)
            metadata['plan'][1]['sourcePtsMs'] -= 1
            self.assertEqual(_check_source(directory,'action',metadata)['status'],'mismatch')


if __name__ == '__main__':
    unittest.main()
