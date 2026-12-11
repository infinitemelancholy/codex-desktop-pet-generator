from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.image_sections import build_sections


def test_frontal_opening_gives_way_to_observed_hair_on_each_profile():
    front = np.zeros((32, 32, 4), np.uint8)
    front[4:28, 6:26, 3] = 255
    wrap = np.full((32, 160, 4), 255, np.uint8)
    first = np.full_like(front, (10, 120, 90, 255))
    second = np.full_like(front, (140, 55, 50, 255))
    section = build_sections(
        front, 0.0, 0.4, wrap_texture=wrap, side_origin_x=16,
        observed_front=front, cut_front=True, cutout_front=np.zeros((32, 32), np.uint8),
        cutout_side=first[:, :, 3], side_paint=first, opposite_side_paint=second,
    )
    pixels = section['front_rgba'][16]
    assert pixels[len(pixels)//2, 3] == 0
    np.testing.assert_array_equal(pixels[1], second[16, 16])
    np.testing.assert_array_equal(pixels[-2], first[16, 16])
