from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.reference_views import additional_reference_views


def test_source_view_plan_does_not_count_hidden_or_already_covered_faces():
    # The large cube surrounds face 12. Face 13 is mounted outside its right wall.
    positions = [[-2,-2,-2], [2,-2,-2], [2,2,-2], [-2,2,-2],
                 [-2,-2,2], [2,-2,2], [2,2,2], [-2,2,2],
                 [0,0,0], [1,0,0], [0,1,0], [3,0,0], [3,1,0], [3,0,1]]
    triangles = [[0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                 [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7],
                 [8,9,10],[11,12,13]]
    scene = dict(positions=positions, triangles=triangles)
    report = additional_reference_views(scene, [[0,0,1]], {12:150, 13:17}, back_pixels=211)
    assert len(report['views']) == 1
    assert report['views'][0]['newlyExposedFaces'] == 1
    assert report['views'][0]['sampledPixelsOnFaces'] == 17
    assert report['views'][0]['surfaceTarget'].startswith('Orthographic full body')
    assert report['sampledPixelsOnAffectedFaces'] == 378
    assert report['sampledBackPixelsRequiringReversePaint'] == 211
    assert report['sampledPixelsWithoutSelectedView'] == 361

    registered = []
    for pitch in (0, 36, -36):
        for yaw in range(-135, 225, 45):
            a, b = np.radians([yaw,pitch])
            registered.append([np.sin(a)*np.cos(b), -np.sin(b), np.cos(a)*np.cos(b)])
    report = additional_reference_views(scene, registered, {13:17})
    assert report['views'] == []
    assert report['sampledPixelsWithoutSelectedView'] == 17


def test_reverse_only_failures_report_uncovered_without_scoring_cameras():
    report = additional_reference_views({}, [[0,0,1]], {}, back_pixels=123)
    assert report['views'] == []
    assert report['sampledPixelsOnAffectedFaces'] == 123
    assert report['sampledPixelsWithoutSelectedView'] == 123
