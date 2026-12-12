from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.image_model import fit_neck_height


def test_neck_band_preserves_face_size_and_holds_the_collar_in_place():
    points = np.array([[4., y, 1.] for y in (0, 6, 10, 14, 20, 25)])
    fitted, slope = fit_neck_height(points, (10., 20., 5.))
    np.testing.assert_array_equal(fitted[:, [0, 2]], points[:, [0, 2]])
    np.testing.assert_allclose(fitted[:3, 1], [5, 11, 15])
    np.testing.assert_allclose(fitted[-2:, 1], [20, 25])
    assert np.all(np.diff(fitted[:, 1]) > 0) and np.all(slope > 0)
