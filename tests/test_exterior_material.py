from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.exterior_material import _pack_chart_crops, bind_exterior_material


def fixture():
    triangle = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0]], dtype=float)
    corners = np.stack([triangle + [i * 6, 0, 0] for i in range(6)] + [triangle + [30, 0, 1]])
    hull = dict(positions=corners.reshape(-1, 3), triangles=np.arange(21).reshape(-1, 3),
                face_normals=np.tile([0, 0, 1], (7, 1)), face_owners=np.array([2, 0, 0, 2, 2, 2, 2]),
                known_faces=np.array([False] * 4 + [True, False, True]),
                face_source_index=np.array([-1, -1, -1, -1, 0, -1, 0]))
    originals = np.zeros((32, 64, 4), np.uint8)
    originals[:8, :16] = 123
    evidence = np.zeros_like(originals)
    evidence[..., 3] = 255
    evidence[:8, :16] = 255
    uv = np.broadcast_to([4.5 / 64, 4.5 / 32], (7, 3, 2)).copy()
    supplemental = []
    for angle in (0, 22):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        camera = dict(right=[c, 0, -s], down=[0, 1, 0], toward=[s, 0, c],
                      center=[0, 0, 0], pixelsPerUnit=1, principalPoint=[2, 2])
        image = np.full((10, 40, 4), [41, 143, 81, 255], np.uint8)
        labels = np.full((10, 40), 2, np.int32)
        if angle:
            labels[:, 13:18] = 3
        supplemental.append(dict(camera=camera, rgba=image, owner_mask=labels, sourceId=str(angle)))
    inferred = np.array([False, False, False, True, False, False, False])
    base = [dict(view='front', rgba=originals[:8, :16])]
    return hull, inferred, base, supplemental, originals, evidence, uv


def test_visible_opaque_views_confirm_exterior_color_without_rebinding_the_mesh():
    hull, inferred, base, supplemental, originals, evidence, uv = fixture()
    atlas, marks, chart, counts = bind_exterior_material(
        hull, inferred, base, supplemental, originals, evidence, uv)
    assert counts == {'0': 2, '22': 0}
    np.testing.assert_array_equal(hull['face_source_index'], [1, 1, -1, -1, 0, -1, 0])
    np.testing.assert_array_equal(hull['face_owners'], [2, 0, 0, 2, 2, 2, 2])
    assert atlas.shape == originals.shape
    np.testing.assert_array_equal(atlas[:10, :18], originals[:10, :18])
    np.testing.assert_array_equal(marks[:10, :18], evidence[:10, :18])
    size = np.array(atlas.shape[1::-1])
    np.testing.assert_array_equal(chart[2:], uv[2:])
    x, y = np.floor(chart[:2].mean(axis=1) * size).astype(int).T
    assert (atlas[y, x] == [41, 143, 81, 255]).all()
    assert (marks[y, x] == [0, 255, 0, 255]).all()


def test_full_atlas_does_not_move_old_sampling_or_mark_unplaced_faces_known():
    hull, inferred, base, supplemental, originals, evidence, uv = fixture()
    originals[..., 3] = 255
    old_known = hull['known_faces'].copy()
    old_sources = hull['face_source_index'].copy()
    atlas, marks, chart, counts = bind_exterior_material(
        hull, inferred, base, supplemental, originals, evidence, uv)
    np.testing.assert_array_equal(atlas, originals)
    np.testing.assert_array_equal(marks, evidence)
    np.testing.assert_array_equal(chart, uv)
    np.testing.assert_array_equal(hull['known_faces'], old_known)
    np.testing.assert_array_equal(hull['face_source_index'], old_sources)
    assert counts == {'0': 0, '22': 0}


def test_separated_donor_charts_fill_small_regions_of_the_existing_atlas():
    corners = np.array([[3.2, 4.1], [6.3, 4.2], [3.1, 7.2]])
    charts = np.stack((corners, corners + [57, 0]))
    reserved = np.zeros((20, 24), dtype=bool)
    reserved[:, 10:14] = True
    views = [dict(rgba=np.zeros((20, 70, 4), dtype=np.uint8))]
    placements = _pack_chart_crops(reserved, np.array([0, 1]), np.array([0, 0]), charts, views)
    assert sorted(placement[1] for placement in placements) == [[0], [1]]
    assert all(np.prod(high-low) < 90 for _, _, low, high, _ in placements)


def test_extra_view_paints_only_opaque_same_part_first_hits_in_partial_chart():
    from petgen.multiview import _bake_partial_charts

    corners = np.array([[[2, 2, 0], [10, 2, 0], [2, 10, 0]],
                        [[5.75, 3.75, 1], [6.75, 3.75, 1], [5.75, 4.75, 1]]])
    hull = dict(positions=corners.reshape(-1, 3), triangles=np.arange(6).reshape(2, 3),
                face_normals=np.tile([0, 0, 1], (2, 1)), face_owners=np.array([2, 3]),
                known_faces=np.array([False, True]))
    camera = dict(right=[1, 0, 0], down=[0, 1, 0], toward=[0, 0, 1],
                  center=[0, 0, 0], pixelsPerUnit=1, principalPoint=[0, 0])
    base = np.zeros((18, 32, 4), np.uint8)
    base[:, :5] = [89, 30, 51, 255]
    base_labels = np.zeros(base.shape[:2], np.int32)
    base_labels[:, :5] = 2
    donor = np.full_like(base, [40, 140, 80, 255])
    donor[:, 8, 3] = 254
    extra_labels = np.full(base.shape[:2], 2, np.int32)
    extra_labels[:, 9:] = 3
    originals = base.copy()
    originals[0, -1] = [255, 0, 255, 255]
    uv = np.broadcast_to([31.5 / 32, .5 / 18], (2, 3, 2)).copy()
    photos = [dict(sourceId='front', camera=camera, rgba=base, owner_mask=base_labels)]
    extra = [dict(sourceId='extra', camera=camera, rgba=donor, owner_mask=extra_labels)]

    old, old_uv, old_faces, old_counts, _, old_marks = _bake_partial_charts(
        hull, photos, originals, uv.copy(), 0)
    new, new_uv, new_faces, new_counts, _, new_marks = _bake_partial_charts(
        hull, photos, originals, uv.copy(), 0, material_views=extra)
    np.testing.assert_array_equal(old_uv, new_uv)
    np.testing.assert_array_equal(old_faces, new_faces)
    np.testing.assert_array_equal(old[..., 3], new[..., 3])
    changed = (old != new).any(axis=2)
    assert new_counts['front'] == old_counts['front']
    assert new_counts['extra'] == changed.sum() > 0
    np.testing.assert_array_equal(old_marks[~changed], new_marks[~changed])
    assert (old[changed] == [255, 0, 255, 255]).all()
    assert (new[changed] == [40, 140, 80, 255]).all()
    assert (new_marks[changed] == [0, 255, 0, 255]).all()
    assert changed[19, 9]  # Visible opaque source at (6.5, 2.5).
    assert not changed[19, 11]  # A contributing source texel has alpha 254.
    assert not changed[19, 13]  # The sampling footprint crosses a part boundary.
    assert not changed[22, 8]  # Nearer geometry hides the chart at (6, 4).
