import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.render_audit import _transparent_sample
from petgen.stream_audit import _analyze


def full_body():
    rgba = np.zeros((32, 24, 4), dtype=np.uint8)
    rgba[4:11, 8:17, 3] = 255
    rgba[11:21, 6:19, 3] = 255
    rgba[21:30, 7:11, 3] = 255
    rgba[21:30, 14:18, 3] = 255
    coverage = np.zeros_like(rgba)
    # The left leg is closed around a two-pixel matte hole. The two legs
    # have a clean geometric gap to the exterior and no witness there.
    rgba[24:26, 8, 3] = 0
    coverage[24:26, 8] = [1, 0, 0, 164]
    coverage[24, 9] = [1, 0, 0, 164]  # Same rejected layer, opaque color underneath.
    coverage[6, 4] = [2, 0, 0, 17]  # The source supplies zero alpha by design.
    coverage[22, 6] = [1, 0, 0, 164]  # Matte at the open edge, not a closed hole.
    return rgba, coverage


def test_transparent_witness_uses_final_coverage_and_real_reject_reason():
    rgba, coverage = full_body()
    counts, groups = _transparent_sample(rgba, coverage.tobytes(), [6, 1])
    assert counts['confirmedInteriorMatte'] == 2
    assert counts['confirmedOpenBoundaryMatte'] == 1
    assert counts['coveredRejection'] == 1
    assert counts['sourceAlphaZero'] == 1
    assert counts['unresolvedRejection'] == 0
    assert sum(counts.values()) + np.count_nonzero(rgba[..., 3]) - counts['coveredRejection'] == rgba.shape[0]*rgba.shape[1]
    assert dict(groups) == {(6, 0, 4, 0): 2, (6, 0, 4, 1): 1, (1, 0, 1, 2): 1, (6, 0, 4, 4): 1}


def test_stream_retains_transparent_witness_without_changing_color_label_digest(tmp_path):
    rgba, coverage = full_body()
    visible = rgba[..., 3] != 0
    ids = np.zeros_like(rgba)
    ids[visible] = [1, 0, 0, 255]
    color_and_ids = rgba.tobytes()+ids.tobytes()
    plan = dict(width=24, height=32, owners=[6, 1], hasFaceIds=True, hasMaterialIds=False,
                hasTransparentCoverage=True, protectedRanges=[], detachedOwners=[], plan=[dict(timeMs=0)])
    receive = iter([('batch/0/0', color_and_ids+coverage.tobytes()), ('angle/0', b'{}'), ('done', b'')]).__next__
    angles, _ = _analyze(receive, plan, (0,), tmp_path)
    row = angles[0]
    assert row['rgbaThenIdsSha256'] == hashlib.sha256(color_and_ids).hexdigest()
    assert row['transparentCoverage']['affectedCaptures'] == 1
    assert row['transparentCoverage']['pixelCounts']['confirmedInteriorMatte'] == 2
    assert (tmp_path/row['witnesses']['largestTransparentMatteHole']['coverage']).read_bytes() == coverage.tobytes()


def test_stream_accepts_older_package_without_transparent_witness(tmp_path):
    rgba, _ = full_body()
    plan = dict(width=24, height=32, owners=[], hasFaceIds=False, hasMaterialIds=False,
                protectedRanges=[], detachedOwners=[], plan=[dict(timeMs=0)])
    receive = iter([('batch/0/0', rgba.tobytes()), ('angle/0', b'{}'), ('done', b'')]).__next__
    angles, _ = _analyze(receive, plan, (0,), tmp_path)
    assert angles[0]['transparentCoverage'] == dict(status='unavailable', observedCaptures=0)
