from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.image_fabric import build_fabric


def test_garment_and_lining_keep_independent_texels_after_packing():
    grid = [[[0, 0, 1], [1, 0, 0]], [[0, 1, 1], [1, 1, 0]]]
    atlas = np.arange(21 * 15 * 4, dtype=np.uint16).reshape(15, 21, 4)
    front = [[[2, 1], [6, 2]], [[1, 4], [5, 4]]]
    lining = [[[20, 14], [17, 14]], [[20, 11], [17, 10]]]
    cloth = build_fabric(grid, [0, 0, 1], atlas, atlas, None, fabric_pixels=front, lining_pixels=lining)
    for uv, label, pixels in zip(np.split(cloth['uv'], 2), ('front', 'back'), (front, lining)):
        image = cloth[label + '_rgba']
        assert image.size < atlas.size
        x, y = np.rint(uv * image.shape[1::-1] - .5).astype(int).T
        u, v = np.array(pixels).reshape(-1, 2).T
        np.testing.assert_array_equal(image[y, x], atlas[v, u])
    with pytest.raises(ValueError, match='outside'):
        build_fabric(grid, [0, 0, 1], atlas, atlas, None, lining_pixels=np.array(lining) + 1)
