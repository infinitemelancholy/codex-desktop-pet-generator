import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.contact_occlusion import contact_depth_faces, freeze_contact_layer


HAIR_OWNER = 4
SLEEVE_OWNER = 9
PARTS = [{'kind': 'hair', 'owner': HAIR_OWNER}, {'kind': 'sleeve', 'owner': SLEEVE_OWNER}]
SLOT_X, SLOT_Y = 15, 3


@pytest.fixture
def registered_chart():
    source = np.full((10, 12, 4), [51, 145, 73, 255], dtype=np.uint8)
    owners = np.full(source.shape[:2], HAIR_OWNER, dtype=np.int32)
    atlas = np.zeros((16, 30, 4), dtype=np.uint8)
    atlas[:10, :12] = [186, 37, 62, 255]  # An earlier, unrelated atlas slot.
    atlas[SLOT_Y:SLOT_Y + 10, SLOT_X:SLOT_X + 12] = source
    chart = np.array([[2.25, 2.25], [7.25, 2.25], [2.25, 7.25]])
    mesh = dict(
        triangles=np.array([[0, 1, 2]]),
        known_faces=np.array([True]),
        semantic_known_faces=np.array([True]),
        face_source_index=np.array([3]),
        face_owners=np.array([HAIR_OWNER]),
        source_uv=chart,
        uv=((chart + [SLOT_X, SLOT_Y] + .5) / atlas.shape[1::-1]).astype(np.float32),
        texture=source,
        material_atlas=atlas,
    )
    return mesh, owners, source


def selected(mesh, owners, source, base_range=(0, 1)):
    layer = np.ones(source.shape[:2], dtype=bool)
    return contact_depth_faces(mesh, PARTS, owners, source, base_range,
                               layers=[(HAIR_OWNER, layer)])


def test_later_atlas_slot_is_preserved_when_fill_is_outside_the_triangle_footprint(registered_chart):
    mesh, owners, source = registered_chart
    atlas = mesh['material_atlas']
    # This transparent texel is inside the chart's bounding box and too far
    # from the triangle's diagonal edge to contribute to bilinear sampling.
    source[7, 7] = 0
    owners[7, 7] = 0
    atlas[SLOT_Y + 7, SLOT_X + 7] = 0
    assert selected(mesh, owners, source) == [0]

    atlas[SLOT_Y + 7, SLOT_X + 7] = [133, 88, 42, 255]
    atlas[0, SLOT_X + 1] = [97, 40, 121, 255]
    assert selected(mesh, owners, source) == [0]


@pytest.mark.parametrize('damage', ['atlas-repaint', 'source-translucency', 'wrong-texel-owner'])
def test_one_invalid_bilinear_neighbor_disqualifies_the_face(registered_chart, damage):
    mesh, owners, source = registered_chart
    # The triangle's right tip is at x=7.25. The x=8 texel is outside the
    # triangle itself and still contributes through linear filtering.
    x, y = 8, 2
    texel = mesh['material_atlas'][SLOT_Y + y, SLOT_X + x]
    assert selected(mesh, owners, source) == [0]
    if damage == 'atlas-repaint':
        texel[0] += 1
    elif damage == 'source-translucency':
        source[y, x, 3] = texel[3] = 251
    else:
        owners[y, x] = SLEEVE_OWNER
    assert selected(mesh, owners, source) == []


@pytest.mark.parametrize(('field', 'value'), [
    ('face_owners', SLEEVE_OWNER),
    ('known_faces', False),
    ('semantic_known_faces', False),
    ('face_source_index', -1),
])
def test_only_registered_hair_faces_are_eligible(registered_chart, field, value):
    mesh, owners, source = registered_chart
    mesh[field][0] = value
    assert selected(mesh, owners, source) == []


@pytest.mark.parametrize('damage', ['source-edge', 'atlas-edge', 'distorted-chart'])
def test_rejects_charts_that_are_out_of_bounds_or_not_translated(registered_chart, damage):
    mesh, owners, source = registered_chart
    atlas_size = np.array(mesh['material_atlas'].shape[1::-1])
    if damage == 'source-edge':
        mesh['source_uv'] += [-2.5, 0]
        mesh['uv'] += [-2.5 / atlas_size[0], 0]
    elif damage == 'atlas-edge':
        mesh['uv'] += [4 / atlas_size[0], 0]
    else:
        mesh['uv'][0] += [0.25 / atlas_size[0], 0]
    assert selected(mesh, owners, source) == []


def test_face_outside_base_partition_is_excluded(registered_chart):
    mesh, owners, source = registered_chart
    mesh['triangles'] = np.array([[0, 1, 2], [0, 1, 2]])
    for field in ('known_faces', 'semantic_known_faces', 'face_source_index', 'face_owners'):
        mesh[field] = mesh[field].repeat(2)
    assert selected(mesh, owners, source, (1, 2)) == [1]

def test_a_chart_cannot_combine_footprints_from_two_strands_of_one_owner(registered_chart):
    mesh, owners, source = registered_chart
    slices = np.array([
        [[1.25, 2.25], [3.25, 2.25], [1.25, 4.25]],
        [[6.25, 2.25], [8.25, 2.25], [6.25, 4.25]],
    ]).reshape(-1, 2)
    mesh['source_uv'] = np.concatenate([mesh['source_uv'], slices])
    mesh['uv'] = (mesh['source_uv'] + [SLOT_X, SLOT_Y] + .5) / mesh['material_atlas'].shape[1::-1]
    mesh['triangles'] = np.arange(9).reshape(-1, 3)
    for field in ('known_faces', 'semantic_known_faces', 'face_source_index', 'face_owners'):
        mesh[field] = mesh[field].repeat(3)
    left = np.indices(owners.shape)[1] < 5
    layers = [(HAIR_OWNER, left), (HAIR_OWNER, ~left)]
    assert selected(mesh, owners, source, (0, 3)) == [0, 1, 2]
    assert contact_depth_faces(mesh, PARTS, owners, source, (0, 3), layers=layers) == [1, 2]


def test_previous_recipe_without_strands_retains_ordinary_contact(registered_chart, tmp_path):
    mesh, owners, source = registered_chart
    descriptor = {'parts': PARTS}
    assert freeze_contact_layer(descriptor, tmp_path / 'descriptor.json', tmp_path / 'owners.npy',
                                {'sha256': hashlib.sha256(source.tobytes()).hexdigest()}, source,
                                owners, tmp_path / 'build') is None
    assert 'frontContactLayer' not in descriptor
    assert not (tmp_path / 'build').exists()
    assert contact_depth_faces(mesh, PARTS, owners, source, (0, 1)) == []


def test_independent_strands_are_frozen_with_their_original_registered_source(registered_chart, tmp_path):
    _, owners, source = registered_chart
    left = np.indices(owners.shape)[1] < 5
    masks = np.stack([left, ~left])
    source_hash = hashlib.sha256(source.tobytes()).hexdigest()
    mask_path = tmp_path / 'part-strands.npz'
    np.savez(mask_path, owners=np.array([HAIR_OWNER, HAIR_OWNER], dtype=np.int32), masks=masks)
    registered = mask_path.read_bytes()
    mask_hash = hashlib.sha256(registered).hexdigest()
    entry = {'sourceSha256': source_hash, 'maskPath': mask_path.name, 'maskSha256': mask_hash}
    descriptor = {'parts': PARTS, 'frontContactLayer': entry.copy()}
    build = tmp_path / 'build'
    args = (tmp_path / 'descriptor.json', tmp_path / 'owners.npy')
    layers = freeze_contact_layer(descriptor, *args, {'sha256': source_hash}, source, owners, build)
    assert [owner for owner, _ in layers] == [HAIR_OWNER, HAIR_OWNER]
    np.testing.assert_array_equal(np.stack([mask for _, mask in layers]), masks)
    frozen_entry = descriptor['frontContactLayer']
    assert frozen_entry['sourceSha256'] == source_hash
    assert frozen_entry['maskSha256'] == mask_hash
    assert (build / 'recipe' / frozen_entry['maskPath']).read_bytes() == registered

    with pytest.raises(ValueError, match='original front image'):
        freeze_contact_layer({'parts': PARTS, 'frontContactLayer': entry.copy()},
                             *args, {'sha256': 'f' * 64}, source, owners, tmp_path / 'wrong-source')
    mask_path.write_bytes(registered + b'changed')
    with pytest.raises(ValueError, match='registered hash'):
        freeze_contact_layer({'parts': PARTS, 'frontContactLayer': entry.copy()},
                             *args, {'sha256': source_hash}, source, owners, tmp_path / 'wrong-mask')
