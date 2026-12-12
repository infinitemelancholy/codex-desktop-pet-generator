from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.image_sweep import build_sweep


def test_rounded_appendage_closes_and_turns_in_depth():
    paint = np.full((64, 64, 4), 255, dtype=np.uint8)
    stations = [[10, 20, 0, 3, 2], [24, 26, -12, 5, 4], [39, 14, -20, 2, 1]]
    result = build_sweep(stations, paint)
    vertices, triangles = result['positions'], result['triangles']
    edges = np.concatenate((triangles[:, [0, 1]],triangles[:, [1, 2]],triangles[:, [2, 0]]))
    _, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert (count == 2).all()
    assert np.allclose(vertices[-2:], np.array(stations)[[0, -1], :3])
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    assert np.einsum('ij,ij->i', a, np.cross(b, c)).sum() > 0
    assert np.isfinite(result['normals']).all()
    with pytest.raises(ValueError, match='different centers'):
        build_sweep([stations[0], stations[0]], paint)
