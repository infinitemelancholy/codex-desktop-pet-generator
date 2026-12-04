from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.wrist_clearance import projected_hand_visibility


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_registered_depth_order_at_each_source_resolution(factor):
    # A real front-facing gap of 3 model units is erroneously hidden by
    # the authored six-unit policy until the underlying art is enlarged.
    head = np.full((5, 7), 10. * factor)
    hands = np.array([[[2., 2., 13.], [2., 2., 10.], [2., 2., 9.]]]) * factor
    scale = np.full(2, 1. / factor)
    offset = np.zeros(2)

    outside, visible = projected_hand_visibility(hands, head, scale, offset, raster_depth=True)
    assert outside.tolist() == [0.]
    assert visible.tolist() == [1. / 3.]
    assert projected_hand_visibility(hands, head, scale, offset)[1].tolist() == [
        0. if factor < 4 else 1. / 3.]


def test_only_a_complete_consistent_footprint_can_adjust_nearest_depth():
    scale, offset = np.ones(2), np.zeros(2)
    hand = np.array([[[.25, .25, 11.]]])
    planar = np.array([[10, 14], [12, 16]])
    assert projected_hand_visibility(hand, planar, scale, offset, raster_depth=True)[1].item() == 0.

    discontinuity = np.array([[10., 14.], [12., 19.]])
    gap = np.array([[10., -np.inf], [12., 16.]])
    for observed in (discontinuity, gap):
        assert projected_hand_visibility(hand, observed, scale, offset, raster_depth=True)[1].item() == 1.


def test_clear_pixel_outside_frame_invalid_depth_and_ties_keep_their_meaning():
    hand = np.array([[[-1., 0., 50.]], [[0., 0., 50.]], [[2., 0., 50.]],
                     [[1., 0., 7.]], [[1., 0., np.nan]], [[3., 0., 50.]]])
    head = np.array([[-np.inf, 7., np.nan, np.inf]])
    scale, offset = np.ones(2), np.zeros(2)
    for raster_depth in (False, True):
        outside, visible = projected_hand_visibility(hand, head, scale, offset, raster_depth=raster_depth)
        assert outside.tolist() == visible.tolist() == [0., 1., 0., 0., 0., 0.]
