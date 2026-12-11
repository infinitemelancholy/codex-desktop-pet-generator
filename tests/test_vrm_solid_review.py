from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.vrm_solid_review import solid_depth


def test_wholly_enclosed_vertices_have_depth_with_no_surface_crossing():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    faces = points[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
    probes = np.array([[.1, .1, .1], [.2, .2, .2], [0., .1, .1], [1., 1., 1.]])
    measured = solid_depth(faces, probes)
    assert measured['insideVertices'] == 2
    assert measured['maxPenetrationMm'] == pytest.approx(200.)
    assert measured['medianInsideDepthMm'] == pytest.approx(150.)
    with pytest.raises(ValueError, match='closed'):
        solid_depth(faces[:-1], probes)
