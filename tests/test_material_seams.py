from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts'))
from petgen.compilation import build_project, check_build
from petgen.mesh import load_npz
from petgen.project import create_project, import_reference, sha256, write_json
from petgen.rig import forward_kinematics, reconcile_material_seams, skin_positions


def registered_fixture(directory, scale):
    workspace = directory / 'project'
    create_project(workspace)
    width, height = 30 * scale, 36 * scale
    views = []
    bases = [('front', [1,0,0], [0,0,1]), ('side', [0,0,-1], [1,0,0]), ('back', [-1,0,0], [0,0,-1])]
    for index, (view, right, toward) in enumerate(bases):
        owners = np.zeros((height, width), dtype=np.uint8)
        owners[6*scale:30*scale, 6*scale:24*scale] = index + 1
        mask = directory / (view+'.npy')
        np.save(mask, owners)
        pixels = np.zeros((height,width,4), dtype=np.uint8)
        pixels[owners > 0] = (28 + index*32, 100, 150, 255)
        source = directory / (view+'.png')
        Image.fromarray(pixels).save(source)
        reference = import_reference(workspace, source, role='character' if view == 'front' else 'surface')
        views.append(dict(view=view, referenceId=reference['id'], ownersPath=mask.name, ownersSha256=sha256(mask),
                          camera=dict(right=right,down=[0,1,0],toward=toward,center=[0,0,0],
                                      pixelsPerUnit=scale,principalPoint=[(width-1)/2,(height-1)/2])))
    specification = directory / 'views.json'
    write_json(specification, dict(views=views,bounds=[[-14,-18,-14],[14,18,14]],resolution=[25,31,25]))
    names = ['root','chest','hem']
    descriptor = dict(imageSize=[width,height],
        parts=[dict(id=name,name=name,owner=i+1,kind='garment',box=[.2,.15+i*.22,.8,.38+i*.22],
                    positivePoints=[[.5,.26+i*.22]]) for i,name in enumerate(names)],
        joints=[dict(name=name,parent=names[i-1] if i else None,position=[.5,.26+i*.22,0])
                for i,name in enumerate(names)],
        surfacePartBindings=dict(owners={str(i+1):dict(joint=name) for i,name in enumerate(names)}))
    return workspace, views[0]['referenceId'], directory / 'front.npy', specification, descriptor


def seam_endpoints(model):
    edges = {}
    grid = model['shared_grid_ids']
    for face, owner in zip(model['triangles'], model['face_owners']):
        for a, b in zip(face, np.roll(face,-1)):
            edges.setdefault(tuple(sorted((grid[a], grid[b]))), []).append((owner, a, b))
    seams = []
    for edge in edges.values():
        if len(edge) == 2 and {row[0] for row in edge} == {1,2}:
            (_,a,b),(_,c,d) = edge
            if grid[a] == grid[d] and grid[b] == grid[c]:
                seams.extend(((a,d),(b,c)))
    return np.asarray(seams)


class MaterialSeamsTest(unittest.TestCase):
    def test_normal_registered_build_closes_registered_seam_at_two_scales(self):
        for scale in (1,3):
            with self.subTest(scale=scale), TemporaryDirectory() as temp:
                directory = Path(temp)
                project, source, mask, views, descriptor = registered_fixture(directory, scale)
                original_path = directory / 'unbound.json'
                fixed_path = directory / 'sewn.json'
                write_json(original_path, descriptor)
                write_json(fixed_path, {**descriptor,'materialSkinSeams':[{'owners':[1,2]}]})

                def model(path, **options):
                    record = build_project(project, source, path, mask, **options)
                    self.assertTrue(check_build(project, record['revision'])['resourceHashesPassed'])
                    saved = project / 'builds'/record['revision']/'models/default.npz'
                    return saved, load_npz(saved)[0]

                baseline_path, baseline = model(original_path, view_specification=views)
                _, repaired = model(fixed_path, view_specification=views)
                rows = seam_endpoints(baseline)
                self.assertGreater(len(rows), 10)
                local = np.tile(np.eye(3),(3,1,1))
                local[1] = [[.6,-.8,0],[.8,.6,0],[0,0,1]]
                posed = []
                for mesh in (baseline,repaired):
                    positions, rotations = forward_kinematics(mesh,local)
                    posed.append(skin_positions(mesh,mesh,positions,rotations))
                separation = [np.linalg.norm(points[rows[:,0]]-points[rows[:,1]],axis=1) for points in posed]
                self.assertGreater(separation[0].max(), scale)
                self.assertEqual(float(separation[1].max()), 0.)
                for key in ('positions','triangles','face_owners','vertex_owners','shared_grid_ids','uv','texture'):
                    np.testing.assert_array_equal(repaired[key], baseline[key])
                excluded = baseline['triangles'][np.isin(baseline['face_owners'], [0,3])].ravel()
                np.testing.assert_array_equal(repaired['skin_weights'][excluded], baseline['skin_weights'][excluded])
                np.testing.assert_array_equal(repaired['skin_joints'][excluded], baseline['skin_joints'][excluded])
                # An older archive with no seam declaration retains its original weights.
                legacy_path = directory / 'legacy.json'
                legacy_descriptor = {key:value for key,value in descriptor.items() if key != 'surfacePartBindings'}
                write_json(legacy_path, legacy_descriptor)
                _, legacy = model(legacy_path, frozen_model=baseline_path)
                np.testing.assert_array_equal(legacy['skin_joints'], baseline['skin_joints'])
                np.testing.assert_array_equal(legacy['skin_weights'], baseline['skin_weights'])
                write_json(legacy_path, {**legacy_descriptor,'materialSkinSeams':[{'owners':[1,2]}]})
                _, rebound = model(legacy_path, frozen_model=baseline_path)
                np.testing.assert_array_equal(rebound['skin_joints'], repaired['skin_joints'])
                np.testing.assert_array_equal(rebound['skin_weights'], repaired['skin_weights'])

    def test_shared_edge_requires_topology_and_owner_scope(self):
        positions = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,-1.,0.],[2.,0.,0.],[2.,1.,0.],
                              [0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        grid = np.array([0,1,2, 1,0,3, 0,4,5, 6,7,8])
        mesh = dict(positions=positions[grid], triangles=np.arange(12).reshape(4,3),
                    face_owners=np.array([1,2,2,2]), shared_grid_ids=grid)
        rig = dict(joint_names=['root','chest'], skin_joints=np.tile([0,1],(12,1)),
                   skin_weights=np.array([[1.,0.]]*3+[[0.,1.]]*9))
        self.assertIs(reconcile_material_seams(mesh, rig, same_owner=True),rig)
        bound = reconcile_material_seams(mesh,rig,[{'owners':[1,2]}],same_owner=True)
        selected = [0,1,3,4]
        np.testing.assert_array_equal(bound['skin_weights'][selected], np.full((4,2),.5))
        excluded = [2,5,6,7,8,9,10,11]
        np.testing.assert_array_equal(bound['skin_weights'][excluded],rig['skin_weights'][excluded])
        self.assertIs(reconcile_material_seams(mesh,bound,[{'owners':[1,2]}]),bound)

        known = dict(mesh,face_owners=np.ones(4,int))
        automatic = reconcile_material_seams(known,rig,same_owner=True)
        np.testing.assert_array_equal(automatic['skin_weights'],bound['skin_weights'])
        unknown = dict(mesh,face_owners=np.array([0,2,2,2]))
        with self.assertRaisesRegex(ValueError,'owner 0 requires rest XYZ bounds'):
            reconcile_material_seams(unknown,rig,[{'owners':[0,2]}])
        limited = reconcile_material_seams(unknown,rig,[{'owners':[0,2],'bounds':[[0,-1,0],[0,1,0]]}])
        np.testing.assert_array_equal(limited['skin_weights'][[0,4]],np.full((2,2),.5))
        np.testing.assert_array_equal(limited['skin_weights'][[1,3]],rig['skin_weights'][[1,3]])

    def test_non_manifold_and_duplicate_faces_remain_independent(self):
        physical = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,-1.,0.],[0.,0.,1.]])
        for grid in ([0,1,2, 1,0,3, 0,1,4], [0,1,2, 2,1,0]):
            with self.subTest(grid=grid):
                triangles = np.arange(len(grid)).reshape(-1,3)
                mesh = dict(positions=physical[grid], triangles=triangles,
                            face_owners=np.ones(len(triangles),int),shared_grid_ids=np.array(grid))
                rig = dict(joint_names=['root','chest'],skin_joints=np.tile([0,1],(len(grid),1)),
                           skin_weights=np.array([[1.,0.]]*3+[[0.,1.]]*(len(grid)-3)))
                self.assertIs(reconcile_material_seams(mesh,rig,same_owner=True),rig)
                mesh['face_owners'][0] = 2
                with self.assertRaisesRegex(ValueError,'do not share edges'):
                    reconcile_material_seams(mesh,rig,[{'owners':[1,2]}])

    def test_already_shared_material_vertices_need_no_rebinding(self):
        mesh = dict(positions=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,-1.,0.]]),
                    triangles=np.array([[0,1,2],[1,0,3]]),face_owners=np.array([1,2]),
                    shared_grid_ids=np.arange(4))
        rig = dict(joint_names=['root','chest'],skin_joints=np.tile([0,1],(4,1)),
                   skin_weights=np.array([[1.,0.],[0.,1.],[1.,0.],[0.,1.]]))
        self.assertIs(reconcile_material_seams(mesh,rig,[{'owners':[1,2]}]),rig)
