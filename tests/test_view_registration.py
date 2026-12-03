import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.view_registration import audit_view_registration


def view(name, angle, *, width=33, principal_x=16, half_x=6, half_z=4):
    yaw = np.radians(angle)
    right = [np.cos(yaw), 0., -np.sin(yaw)]
    toward = [np.sin(yaw), 0., np.cos(yaw)]
    camera = dict(right=right, down=[0, 1, 0], toward=toward, center=[0, 0, 0],
                  principalPoint=[principal_x, 16], pixelsPerUnit=1)
    y, x = np.indices((33, width))
    span = abs(right[0]) * half_x + abs(right[2]) * half_z
    image = np.zeros((33, width, 4), np.uint8)
    image[:, :, 3] = 255 * ((np.abs(x - principal_x) <= span + 1e-6) & (np.abs(y - 16) <= 7))
    return dict(view=name, sourceId=name, rgba=image, camera=camera)


BOUNDS = [[-12, -12, -12], [12, 12, 12]]
RESOLUTION = [25, 25, 25]


class ViewRegistrationTest(unittest.TestCase):
    def test_back_view_solely_vetoes_the_documented_front_region(self):
        front, side, back = view("front", 0), view("side", 90), view("back", 180)
        back["rgba"][13:20, 13:20, 3] = 0
        report = audit_view_registration([front, side, back], BOUNDS, RESOLUTION, max_witnesses=3)
        assert report["frontForegroundPixels"] == 13 * 15
        assert report["unresolvedFrontPixels"] == 49
        assert report["unresolvedFrontPixelsBeyondTolerance"] == 9
        first, second = report["views"]
        assert first["soleVetoPixels"] == 0
        assert second["soleVetoPixels"] == 49
        assert second["soleVetoBeyondTolerancePixels"] == 9
        assert second["soleVetoFrontBounds"] == [13, 13, 19, 19]
        assert len(second["witnesses"]) == 3
        for witness in second["witnesses"]:
            x, y = witness["frontPixel"]
            assert witness["viewPixel"] == [32 - x, y]
            assert witness["signedDistancePx"] < 0
        json.dumps(report, allow_nan=False)


    def test_oblique_symmetric_views_and_tight_transparent_crops_can_be_valid(self):
        front = view("front", 0)
        # The source's own transparent crop is less than one box pixel beyond
        # the extremal projection. Camera coordinates include that crop offset.
        side, other = view("side", 60, width=14, principal_x=6), view("right", -60)
        back = view("back", 180)
        report = audit_view_registration([front, side, back, other], BOUNDS, RESOLUTION)
        assert report["frontPixelsOutsideReconstructionBounds"] == 0
        assert report["unresolvedFrontPixelsBeyondTolerance"] == 0
        assert report["views"][0]["foregroundTouchesImageBorder"]
        assert report["views"][0]["cameraAxisToFrontDegrees"] == 60.
        assert report["views"][2]["cameraAxisToFrontDegrees"] == 60.


    def test_outside_camera_crop_is_finite_and_distinct_from_reconstruction_bounds(self):
        front = view("front", 0)
        side = view("side", 90)
        back = view("back", 180, width=10, principal_x=2)
        report = audit_view_registration([front, side, back], BOUNDS, RESOLUTION)
        assert report["frontPixelsOutsideReconstructionBounds"] == 0
        assert report["unresolvedFrontPixelsBeyondTolerance"] >= 4 * 15
        assert report["views"][1]["soleVetoBeyondTolerancePixels"] >= 4 * 15
        json.dumps(report, allow_nan=False)

    def test_sampling_is_bounded_repeatable_and_reports_measured_denominator(self):
        front, side, back = view("front", 0), view("side", 90), view("back", 180)
        back["rgba"][13:20, 13:20, 3] = 0
        options = dict(max_front_samples=32)
        measured = audit_view_registration([front, side, back], BOUNDS, RESOLUTION, **options)
        assert measured == audit_view_registration([front, side, back], BOUNDS, RESOLUTION, **options)
        assert measured["frontForegroundPixels"] == 195
        assert measured["frontSampledPixels"] == 32
        assert measured["sampling"] == "equal-mass-foreground-strata"
        assert 0 < measured["unresolvedFrontPixels"] <= 32
