"""3D static IPC mesh adapter; evaluates every candidate with the exact predicate.

Caller supplies the already-loaded IPC module. Its collision adjacency and
can_collide policy are retained. No use of native narrow-phase booleans.
"""
import numpy as np
from .static_geometry import _classify_integer

def exact_has_intersections(ipc,mesh,vertices,broad_phase=None):
    vertices=np.asfortranarray(vertices,dtype=np.float64)
    if vertices.shape!=(mesh.num_vertices,3) or not np.isfinite(vertices).all():
        raise ValueError('Expected one finite 3D binary64 position per collision-mesh vertex')
    ratios=[[float(v).as_integer_ratio() for v in row] for row in vertices]
    scale=max(d for row in ratios for _,d in row)
    integer_positions=[tuple(n*(scale//d) for n,d in row) for row in ratios]
    bp=ipc.LBVH() if broad_phase is None else broad_phase
    bp.can_vertices_collide=mesh.can_collide
    edges,faces=mesh.edges,mesh.faces
    radius=1e-6*np.linalg.norm(np.ptp(vertices,axis=0))
    bp.build(vertices,edges,faces,radius)
    candidates=bp.detect_edge_face_candidates()
    bp.clear()
    for pair in candidates:
        ids=[*edges[pair.edge_id],*faces[pair.face_id]]
        if _classify_integer([integer_positions[k] for k in ids])['closed']:
            return True
    return False
