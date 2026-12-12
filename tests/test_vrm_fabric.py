from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.image_fabric import build_fabric, sleeve_clearance
from petgen.sheet_model import register, volume


def test_front_panel_uses_each_sleeves_flare_and_excludes_the_hand():
    rest = {'chest': np.array([10., 0., 0.])}
    parts = [{'bones': ['chest']}]
    regions = [{'positions': np.array([[7., 0., 4.], [12., 0., 0.]])}]
    for side, width in [('left', 2.), ('right', 1.)]:
        lower, wrist = side+'LowerArm', side+'Hand'
        rest[lower], rest[wrist] = np.zeros(3), np.array([0., 10., 0.])
        parts.extend([{'bones': [side+'UpperArm', lower]}, {'bones': [lower, wrist]}])
        regions.extend([{'positions': np.array([[width, 2., 0.], [.25, 10., 0.]])},
                        {'positions': np.array([[4., 10., 0.]])}])
    assert sleeve_clearance(parts, regions, rest, .01) is None
    parts[0]['sleeveClearance'] = True
    fit = sleeve_clearance(parts, regions, rest, .01)
    assert fit['radius'] == pytest.approx(.05)
    left, right = fit['arms']
    assert max(left) == pytest.approx(.025)
    assert max(right) == pytest.approx(.015)
    assert left[-1] == right[-1] == pytest.approx(.0075)


def test_sheet_clearance_uses_chest_depth_and_ignores_tail_and_hem():
    rest = {'chest': np.array([0., 0., 0.])}
    parts = [{'surface': 'cutout', 'bones': ['chest'], 'sleeveClearance': True}]
    regions = [{'positions': np.array([[0., 1., 4.], [11., 1., -2.], [0., 9., 8.]])}]
    for side, x in [('left', 3.), ('right', -3.)]:
        bones = [side+name for name in ('UpperArm', 'LowerArm', 'Hand')]
        for name, y in zip(bones, [-1., 2., 5.]):
            rest[name] = np.array([x, y, 0.])
        parts.append({'surface': 'cutout', 'bones': bones})
        regions.append({'positions': np.array([[x, 2., 1.], [x, 5., .6]])})
    fit = sleeve_clearance(parts, regions, rest, .1)
    assert fit['radius'] == pytest.approx(.4)
    assert fit['arms'][0] == fit['arms'][1]


def test_flared_skirt_leaves_room_for_hanging_arms_but_a_side_attachment_does_not(tmp_path):
    import json
    from PIL import Image

    sheet = np.zeros((200, 400, 4), dtype=np.uint8)
    for x in (50, 150, 250, 350):
        sheet[5:95, x-12:x+12, 3] = 255
        sheet[110:190, x-6:x+6, 3] = 255

    def arm():
        image, output = tmp_path/'sheet.png', tmp_path/'parts.json'
        Image.fromarray(sheet).save(image)
        register(image, output)
        recipe = json.loads(output.read_bytes())
        points = [recipe['joints']['left'+bone] for bone in ('UpperArm', 'LowerArm', 'Hand')]
        part = next(p for p in recipe['parts'] if p['id']=='leftArm')
        assert part['centerDepth'] == pytest.approx(points[0][2]/1000)
        return np.asarray(points)

    straight = arm()
    sheet[50:92, 250:292, 3] = 255
    np.testing.assert_allclose(arm(), straight)
    sheet[50:92, 208:250, 3] = 255
    flared = arm()
    assert flared[0, 2] > straight[0, 2]
    np.testing.assert_allclose(np.diff(flared, axis=0), np.diff(straight, axis=0))


def test_a_flare_above_the_cuff_yields_to_the_forearm_without_changing_the_outline():
    # The sleeve ends at y=600. A single measurement there misses the cape.
    cloth = np.zeros((200, 200, 4), dtype=np.uint8)
    cloth[:, 50:150, 3] = 255
    cloth[80:135, 10:190, 3] = 255
    panel = dict(id='outfit', crop=[0, 0, 200, 200], placement=[300, 300, 400, 400],
                 centerDepth=0, thickness=.19, sleeveClearance=True)
    joints = {}
    for side, sign in [('left', 1), ('right', -1)]:
        joints[side+'UpperArm'] = np.array([500+sign*100, 340, 20])
        joints[side+'Hand'] = np.array([500+sign*100, 600, 20])
    original = volume(cloth, panel, 1000)['positions']
    fitted = volume(cloth, panel, 1000, joints)['positions']
    np.testing.assert_array_equal(original[:, :2], fitted[:, :2])
    x, y, z = original.T
    delta = z - fitted[:, 2]
    for sign in (1, -1):
        edge = (sign*(x-500) > 158) & (y > 510) & (y < 545)
        assert delta[edge].min() > 0
    # The centre of the bodice and the skirt below the wrist stay fixed.
    np.testing.assert_array_equal(delta[(abs(x-500)<50) | (y>610)], 0)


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


def test_outer_panels_expose_cuffs_without_opening_the_seam():
    grid = np.array([[[x, y, 0] for x in range(0, 101, 5)] for y in range(0, 81, 10)])
    joints = {side+name: np.array([x, y, 0]) for side, x in [('left', 75), ('right', 25)]
              for name, y in [('LowerArm', 60), ('Hand', 80)]}

    def open_panel(panel):
        cloth = build_fabric(panel, [0, 0, 1], None, None, None, cuff_reveal=.5, joints=joints)
        return np.split(cloth['positions'], 2)[0].reshape(panel.shape)

    first, second = open_panel(grid[:, :7]), open_panel(grid[:, 6:])
    np.testing.assert_array_equal(first[:, -1], second[:, 0])
    assert first[-1, 5, 1] == second[-1, 9, 1] == 70
    assert second[-1, 4, 1] == 80
    assert np.all(np.diff(second[:, :, 1], axis=0) > 0)
    np.testing.assert_array_equal(first[0], grid[0, :7])
    with pytest.raises(ValueError, match='cuffReveal'):
        open_panel(grid[::-1])
