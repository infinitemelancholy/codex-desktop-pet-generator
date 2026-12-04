from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.hair_binding import prepare_hair_strands
from petgen.hair_volume_registration import derive_hair_volume


def cylindrical_volume(scale=1.):
    rows, around = 22, 36
    angles = np.arange(around) * (2 * np.pi / around)
    positions = scale * np.array([(8. * np.sin(a), y, 8. * np.cos(a))
                                  for y in range(rows) for a in angles])
    faces, owners, provenance = [], [], []
    for y in range(rows - 1):
        for a in range(around):
            first, next_ = y * around + a, y * around + (a + 1) % around
            faces.extend([(first, next_, first + around), (next_, next_ + around, first + around)])
            owners.extend([2 if y == 0 else 1] * 2)
            provenance.extend([a % 2] * 2)
    mesh = dict(positions=positions, triangles=np.array(faces), face_owners=np.array(owners),
                known_faces=np.ones(len(faces), dtype=bool), face_source_index=np.array(provenance))
    rest = scale * np.array([[0., 2., 0.], [0., 0., 0.]])
    rig = dict(joint_names=np.array(['neck', 'head']), joint_parents=np.array([-1, 0]),
               joint_rest=rest, joint_offsets=np.stack([rest[0], rest[1] - rest[0]]),
               bone_lengths=np.linalg.norm(rest, axis=1),
               skin_joints=np.ones((len(positions), 4), dtype=int),
               skin_weights=np.tile([1., 0., 0., 0.], (len(positions), 1)))
    mask = np.ones((40, 40), dtype=bool)
    views = [dict(sourceId='native-front', chartIndex=0, mask=mask,
                  projection=[[1. / scale, 0., 0., 14.], [0., 1. / scale, 0., 4.]]),
             dict(sourceId='native-side', chartIndex=1, mask=mask,
                  projection=[[0., 0., 1. / scale, 14.], [0., 1. / scale, 0., 4.]])]
    return mesh, rig, views


class HairVolumeRegistrationTest(unittest.TestCase):
    def test_projection_deduplicates_mirrored_or_repeated_evidence(self):
        mesh, rig, views = cylindrical_volume()
        views[1]['sourceId'] = views[0]['sourceId']
        self.assertIsNone(derive_hair_volume(mesh, rig, 'curl', 'head', 1, views))
        views[1]['sourceId'] = 'different-image-same-direction'
        views[1]['projection'] = views[0]['projection']
        self.assertIsNone(derive_hair_volume(mesh, rig, 'curl', 'head', 1, views))

    def test_boundary_clearance_and_volume_apply_at_two_model_scales(self):
        first = None
        for scale in (1., 4.):
            mesh, rig, views = cylindrical_volume(scale)
            recipe = derive_hair_volume(mesh, rig, 'curl', 'head', 1, views)
            self.assertIsNotNone(recipe)
            updated, _ = prepare_hair_strands(mesh, rig, recipe)
            np.testing.assert_array_equal(updated['skin_weights'][:72], rig['skin_weights'][:72])
            strand = recipe['strands'][0]
            self.assertGreater(len(strand['vertexInfluences']), 32)
            if first is None:
                first = strand
            else:
                np.testing.assert_array_equal(strand['sourceFaces'], first['sourceFaces'])
                np.testing.assert_allclose(strand['vertexInfluences'], first['vertexInfluences'], atol=1e-10)
                np.testing.assert_allclose(np.array(strand['guide']) / scale, first['guide'], atol=1e-10)

    def test_thin_observed_volume_uses_sampling_spacing_along_the_depth_axis(self):
        mesh, rig, views = cylindrical_volume()
        mesh['positions'][:, 2] *= .25
        self.assertIsNotNone(derive_hair_volume(mesh, rig, 'curl', 'head', 1, views))
        mesh['positions'][:, 2] = 0.
        self.assertIsNone(derive_hair_volume(mesh, rig, 'curl', 'head', 1, views))


if __name__ == '__main__':
    unittest.main()
