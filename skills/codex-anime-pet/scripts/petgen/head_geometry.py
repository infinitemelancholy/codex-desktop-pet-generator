"""Character-independent head surface binding and explicit seam assembly.

Positions use source units. Character proportions, joint names, material claims,
and accessory design belong to the caller's source/rest specification.
"""
import numpy as np
from scipy.spatial import cKDTree

def face_frames(points, faces):
    triangle = points[faces]
    u = triangle[:, 1]-triangle[:, 0]
    u /= np.linalg.norm(u, axis=1)[:, None]
    normal = np.cross(u, triangle[:, 2]-triangle[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return np.stack([u, np.cross(normal, u), normal], axis=2)


def attach(points, point_parts, positions, triangles, face_parts):
    triangle = np.full(len(points), -1, np.int32)
    bary = np.zeros((len(points), 3))
    local = np.zeros_like(points)
    frames = face_frames(positions, triangles)
    for part in np.unique(point_parts[point_parts > 0]):
        selected = np.flatnonzero(point_parts == part)
        available = np.flatnonzero(face_parts == part)
        _, nearby = cKDTree(positions[triangles[available]].mean(1)).query(points[selected], k=min(20, len(available)))
        candidate = available[np.asarray(nearby).reshape(len(selected), -1)]
        tri = positions[triangles[candidate]]
        a, b, q = tri[:, :, 1]-tri[:, :, 0], tri[:, :, 2]-tri[:, :, 0], points[selected, None]-tri[:, :, 0]
        aa, ab, bb = (a*a).sum(2), (a*b).sum(2), (b*b).sum(2)
        qa, qb = (q*a).sum(2), (q*b).sum(2)
        det = aa*bb-ab*ab
        v, w = (bb*qa-ab*qb)/det, (aa*qb-ab*qa)/det
        weights = np.maximum(np.stack([1-v-w, v, w], axis=2), 0)
        weights /= weights.sum(2, keepdims=True)
        base = (tri*weights[:, :, :, None]).sum(2)
        choice = ((base-points[selected, None])**2).sum(2).argmin(1)
        row = np.arange(len(selected))
        triangle[selected], bary[selected] = candidate[row, choice], weights[row, choice]
        local[selected] = np.einsum('nij,nj->ni', frames[triangle[selected]].transpose(0, 2, 1), points[selected]-base[row, choice])
    return triangle, bary, local


def transport(points, faces, triangle, bary, offset):
    selected = triangle >= 0
    result = np.zeros((len(triangle), 3))
    result[selected] = np.einsum('ni,nij->nj', bary[selected], points[faces[triangle[selected]]])
    result[selected] += np.einsum('nij,nj->ni', face_frames(points, faces)[triangle[selected]], offset[selected])
    return result


def project_front_z(points, point_parts, cage, triangles, face_parts):
    """Project only depth to the actual same-part front facets, preserving XY."""
    missed = {}
    for part in np.unique(point_parts[point_parts > 0]):
        selected = np.flatnonzero(point_parts == part)
        tri = cage[triangles[face_parts == part]]
        a, b, c = tri[:, 0, :2], tri[:, 1, :2], tri[:, 2, :2]
        cross = lambda u, v: u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]
        det = cross(b-a, c-a)
        tri = tri[det > 1e-10]
        a, b, c = tri[:, 0, :2], tri[:, 1, :2], tri[:, 2, :2]
        det = cross(b-a, c-a)
        missed[str(part)] = []
        for start in range(0, len(selected), 128):
            ids = selected[start:start+128]
            xy = points[ids, None, :2]
            u, v = cross(b-xy, c-xy)/det, cross(c-xy, a-xy)/det
            weights = np.stack([u, v, 1-u-v], axis=2)
            depth = np.einsum('nfi,fi->nf', weights, tri[:, :, 2])
            depth[(weights < -1e-9).any(2)] = -np.inf
            best = depth.max(1)
            valid = np.isfinite(best)
            points[ids[valid], 2] = best[valid]+.1
            edge_ids = ids[~valid]
            missed[str(part)].extend(edge_ids.tolist())
            if len(edge_ids):
                # Source coverage can extend beyond a physical edge. Preserve
                # that XY coverage, but take depth from this part's nearest
                # projected front facet instead of an unrelated flat plane.
                _, near = cKDTree(tri[:, :, :2].mean(1)).query(points[edge_ids, :2], k=min(20, len(tri)))
                candidate = tri[np.asarray(near).reshape(len(edge_ids), -1)]
                u, v = candidate[:, :, 1, :2]-candidate[:, :, 0, :2], candidate[:, :, 2, :2]-candidate[:, :, 0, :2]
                q = points[edge_ids, None, :2]-candidate[:, :, 0, :2]
                edge_det = cross(u, v)
                v1, v2 = cross(q, v)/edge_det, cross(u, q)/edge_det
                weights = np.maximum(np.stack([1-v1-v2, v1, v2], axis=2), 0)
                weights /= weights.sum(2, keepdims=True)
                base = np.einsum('nki,nkij->nkj', weights, candidate)
                choice = ((base[:, :, :2]-points[edge_ids, None, :2])**2).sum(2).argmin(1)
                points[edge_ids, 2] = base[np.arange(len(edge_ids)), choice, 2]+.1
    return missed


def topology(points, faces):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    sign = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    balance = np.bincount(inverse, weights=sign)
    tri = points[faces]
    return dict(vertices=len(points), faces=len(faces), boundaryEdges=int((counts == 1).sum()), nonmanifoldEdges=int((counts > 2).sum()), windingConflicts=int((balance != 0).sum()), signedVolume=float(np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()/6), minimumArea=float(np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).min()/2))



def closed_scalp(center, radius, interface_ring, transition_rings, *, latitude=24, longitude=48, interface_center=None):
    # Complete scalp profile, with an explicit anatomical transition to the
    # agreed neck seam. The removable cap closes the standalone candidate.
    neck=np.mean(interface_ring,axis=0) if interface_center is None else np.asarray(interface_center);ring_count=len(interface_ring)
    points = [center+[0, -radius[1], 0]]
    phi_end = np.arccos(-(transition_rings[0][0]-center[1])/radius[1])
    for phi in np.linspace(0, phi_end, latitude+1)[1:]:
        for k in range(longitude):
            theta = 2*np.pi*k/longitude
            points.append(center+radius*[np.sin(phi)*np.cos(theta), -np.cos(phi), np.sin(phi)*np.sin(theta)])
    faces=[]
    for k in range(longitude):
        nxt=(k+1)%longitude
        faces.append([0,1+nxt,1+k])
        for j in range(latitude-1):
            a,b=1+j*longitude+k,1+j*longitude+nxt
            faces.extend([[a,b,a+longitude],[b,b+longitude,a+longitude]])
    previous=1+(latitude-1)*longitude
    for y,rx,rz in transition_rings[1:]:
        start=len(points)
        for k in range(longitude):
            theta=2*np.pi*k/longitude
            points.append([neck[0]+rx*np.cos(theta),y,neck[2]+rz*np.sin(theta)])
        for k in range(longitude):
            nxt=(k+1)%longitude;a,b=previous+k,previous+nxt
            faces.extend([[a,b,start+k],[b,start+nxt,start+k]])
        previous=start
    neck_ring=[]
    for k in range(ring_count):
        theta=2*np.pi*k/ring_count;neck_ring.append(len(points))
        points.append(interface_ring[k].copy())
    for k in range(ring_count):
        a,b=neck_ring[k],neck_ring[(k+1)%ring_count]
        step=longitude//ring_count;fine=[previous+(step*k+j)%longitude for j in range(step+1)]
        faces.extend([[a,fine[j],fine[j+1]]for j in range(step-1)]);faces.extend([[a,fine[-2],b],[b,fine[-2],fine[-1]]])
    cap_center=len(points);points.append(neck.tolist());cap=[]
    for k in range(ring_count):
        cap.append(len(faces));faces.append([cap_center,neck_ring[k],neck_ring[(k+1)%ring_count]])
    points,faces=np.asarray(points),np.asarray(faces,np.int32)
    volume=np.einsum('ij,ij->i',points[faces[:,0]],np.cross(points[faces[:,1]],points[faces[:,2]])).sum()/6
    if volume<0:faces=faces[:,::-1]
    return points,faces,np.array(neck_ring,np.int32),np.array(cap,np.int32)


def extrude_mask(mask, front_depth, thickness):
    """Closed cell surface of an opaque physical part; alpha is caller policy."""
    y,x=np.where(mask);keys=np.stack([np.c_[x,y],np.c_[x+1,y],np.c_[x+1,y+1],np.c_[x,y+1]],axis=1);xy,inv=np.unique(keys.reshape(-1,2),axis=0,return_inverse=True);quads=inv.reshape(-1,4)
    z=front_depth(xy[:,0]-.5,xy[:,1]-.5);front=np.c_[xy-.5,z];positions=np.r_[front,front-[0,0,thickness]];n=len(front)
    faces=np.r_[quads[:,[0,1,2]],quads[:,[0,2,3]]];edges=np.r_[faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]];_,first,count=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True);walls=[]
    for a,b in edges[first[count==1]]:walls.extend([[b,a,a+n],[b,a+n,b+n]])
    return positions,np.r_[faces,faces[:,::-1]+n,np.array(walls,np.int32)]


def weld_neck(body, head, compact_surface):
    """Weld the caller's explicit ordered common ring after removing both caps."""
    bi,hi=body['neck_ring_vertex_ids'],head['neck_ring_vertex_ids']
    for key in ['positions','skin_joints','skin_weights']:
        if not np.array_equal(body[key][bi],head[key][hi]):raise ValueError('Head/body ring '+key+' differs')
    rig_keys=['joint_names','joint_parents','joint_rest','joint_offsets','bone_lengths']
    for key in rig_keys:
        if not np.array_equal(body[key],head[key]):raise ValueError('Head/body rig '+key+' differs')
    mapping=np.arange(len(head['positions']))+len(body['positions']);mapping[hi]=bi
    bm=np.ones(len(body['triangles']),bool);bm[body['neck_cap_face_ids']]=False;hm=np.ones(len(head['triangles']),bool);hm[head['neck_cap_face_ids']]=False
    result={key:body[key]for key in rig_keys}
    for key in ['positions','skin_joints','skin_weights','vertex_parts']:result[key]=np.r_[body[key],head[key]]
    result.update(triangles=np.r_[body['triangles'][bm],mapping[head['triangles'][hm]]],face_parts=np.r_[body['face_parts'][bm],head['face_parts'][hm]],head_vertex_remap=mapping,neck_ring_vertex_ids=bi,body_source_face_ids=np.flatnonzero(bm),head_source_face_ids=np.flatnonzero(hm))
    return compact_surface(result,vertex_fields=['positions','skin_joints','skin_weights','vertex_parts'],vertex_index_fields=['head_vertex_remap','neck_ring_vertex_ids'])



def conforming_source_cells(vertices,faces,parts,mask,part_mask,*,projection=None,visible=None,view_toward=(0.,0.,1.)):
 """Clip the source texel cells against actual parent facets; no chord alias."""
 h,w=mask.shape;projected=vertices if projection is None else projection;points=[];parents=[];weights=[];fine_parts=[];triangles=[];lookup={};source_uv=[];covered=np.zeros((h,w),float)
 for fi,face in enumerate(faces):
  tri=vertices[face];part=int(parts[fi])
  # Visibility belongs to this source view, independent of a material label.
  normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])
  if (np.dot(normal,view_toward)<=1e-12 if visible is None else not visible[fi]):continue
  xy=projected[face,:2];xmin=max(0,int(np.floor(xy[:,0].min()+.5)));xmax=min(w-1,int(np.floor(xy[:,0].max()+.5)));ymin=max(0,int(np.floor(xy[:,1].min()+.5)));ymax=min(h-1,int(np.floor(xy[:,1].max()+.5)))
  for yy in range(ymin,ymax+1):
   for xx in range(xmin,xmax+1):
    if not mask[yy,xx] or int(part_mask[yy,xx])!=part:continue
    poly=[np.r_[xy[k],np.eye(3)[k]] for k in range(3)]
    for axis,bound,sign in [(0,xx-.5,1),(0,xx+.5,-1),(1,yy-.5,1),(1,yy+.5,-1)]:
     out=[]
     for k,b in enumerate(poly):
      a=poly[k-1];da=(a[axis]-bound)*sign;db=(b[axis]-bound)*sign
      if (da>=0)!=(db>=0):out.append(a+(b-a)*(da/(da-db)))
      if db>=0:out.append(b)
     poly=out
     if len(poly)<3:break
    if len(poly)<3:continue
    poly=np.array(poly);area=abs(np.dot(poly[:,0],np.roll(poly[:,1],1))-np.dot(poly[:,1],np.roll(poly[:,0],1)))*.5
    if area<1e-12:continue
    covered[yy,xx]+=area;indices=[]
    for v in poly:
     point=v[2:]@tri;key=(part,*np.round(point,9))
     if key not in lookup:
      lookup[key]=len(points);points.append(point);parents.append(fi);weights.append(v[2:]);fine_parts.append(part);source_uv.append(np.round(v[:2],9))
     indices.append(lookup[key])
    for k in range(1,len(indices)-1):
     t=[indices[0],indices[k],indices[k+1]]
     if len(set(t))==3:triangles.append(t)
 source=np.array(points);bind_ids=np.array(parents);bary=np.array(weights);fine_faces=np.array(triangles,int);fine_parts=np.array(fine_parts,np.uint8);offset=source-np.einsum('ni,nij->nj',bary,vertices[faces[bind_ids]]);frames=face_frames(vertices,faces);local=np.einsum('nji,nj->ni',frames[bind_ids],offset)
 return dict(positions=source,triangles=fine_faces,triangle=bind_ids,barycentric=bary,offset_local=local,parts=fine_parts,source_uv=np.array(source_uv),coverage=covered)
