"""Array-only closed distal-part reconstruction from source/rest contracts.

No character paths, pixel coordinates, part numbers or skeleton size are built
into this module. Source silhouette is physical support supplied by the caller;
AA coverage belongs to the separate fine representation.
"""
import numpy as np
from scipy.spatial import cKDTree


def rebuild_distal_parts(cage, source_parts, physical_support, specs):
    """Cut actual cage loops and sew source-profile shells to those same loops.

    specs: list of {partId, cutY, soleY, ringsY, depthProfile:[[y,rz]],
    angularSamples, skinTransitions:[{proximalJoint, distalJoint, startY, endY}]}.
    Transitions follow the joint chain in startY order and may overlap.
    Returns the same cage schema, vertex provenance and an explicit report.
    """
    positions=cage['positions'].tolist();parts=cage['vertex_parts'].tolist();regions=cage['vertex_skin_regions'].tolist();faces=cage['triangles'].tolist();face_parts=cage['face_parts'].tolist()
    joint_count=len(cage['joint_names']);dense=np.zeros((len(positions),joint_count));np.put_along_axis(dense,cage['skin_joints'],cage['skin_weights'],axis=1);weights=dense.tolist();original_count=len(positions);provenance=list(range(original_count));face_provenance=list(range(len(faces)));reports=[]
    for spec in specs:
        part=int(spec['partId']);cut=float(spec['cutY']);sole=float(spec['soleY']);result=[];result_parts=[];result_source=[];crossings={}
        for old_face,label,source in zip(faces,face_parts,face_provenance):
            if label!=part:result.append(old_face);result_parts.append(label);result_source.append(source);continue
            polygon=[]
            for a,b in zip(old_face,np.roll(old_face,-1)):
                pa=np.asarray(positions[a]);pb=np.asarray(positions[b]);ia=pa[1]<=cut;ib=pb[1]<=cut
                if ia:polygon.append(int(a))
                if ia!=ib:
                    t=(cut-pa[1])/(pb[1]-pa[1]);key=tuple(sorted((int(a),int(b))))
                    if t<=1e-12:vertex=int(a)
                    elif t>=1-1e-12:vertex=int(b)
                    else:
                        if key not in crossings:
                            crossings[key]=len(positions);positions.append((pa+t*(pb-pa)).tolist());parts.append(part);regions.append(regions[a]);weights.append(((1-t)*np.asarray(weights[a])+t*np.asarray(weights[b])).tolist());provenance.append(-1)
                        vertex=crossings[key]
                    polygon.append(vertex)
            polygon=list(dict.fromkeys(polygon))
            for k in range(1,len(polygon)-1):result.append([polygon[0],polygon[k],polygon[k+1]]);result_parts.append(label);result_source.append(source)
        faces=result;face_parts=result_parts;face_provenance=result_source
        f=np.asarray(faces,np.int32);edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);keys,count=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True);boundary=keys[count==1];p=np.asarray(positions);boundary=boundary[np.all(abs(p[boundary,1]-cut)<1e-8,axis=1)];boundary=boundary[np.all(np.asarray(parts)[boundary]==part,axis=1)];loop=np.unique(boundary)
        if len(loop)<3:raise ValueError('Distal cut has no actual source interface loop for part '+str(part))
        center=p[loop][:,[0,2]].mean(0);theta=np.mod(np.arctan2(p[loop,2]-center[1],p[loop,0]-center[0]),2*np.pi);upper=loop[np.argsort(theta)];upper_angles=np.sort(theta);region=int(np.bincount(np.asarray(regions)[loop]).argmax());names=list(cage['joint_names']);transitions=spec['skinTransitions']
        support=(source_parts==part)&physical_support;available=np.flatnonzero(support.any(1));row_bounds={int(y):(float(np.flatnonzero(support[y]).min())-.5,float(np.flatnonzero(support[y]).max())+.5)for y in available}
        depth=np.asarray(spec['depthProfile'],float);angles=np.arange(int(spec['angularSamples']))*2*np.pi/int(spec['angularSamples']);created=[]
        for y in spec['ringsY']:
            y=float(y);adjacent=[int(row)for row in (np.floor(y-.5),np.ceil(y+.5))if int(row)in row_bounds]
            if not adjacent:raise ValueError('Source support has no distal silhouette row at '+str(y))
            left=min(row_bounds[row][0]for row in adjacent);right=max(row_bounds[row][1]for row in adjacent);cx=(left+right)*.5;rx=(right-left)*.5;rz=float(np.interp(y,depth[:,0],depth[:,1]));ring=np.c_[cx+rx*np.cos(angles),np.full(len(angles),y),rz*np.sin(angles)];lower=np.arange(len(positions),len(positions)+len(ring));positions.extend(ring.tolist());parts.extend([part]*len(ring));regions.extend([region]*len(ring));provenance.extend([-1]*len(ring));skin=np.zeros(joint_count);skin[names.index(transitions[0]['proximalJoint'])]=1
            for transition in transitions:
                if y<float(transition['startY']):break
                blend=np.clip((y-float(transition['startY']))/(float(transition['endY'])-float(transition['startY'])),0,1);blend=blend*blend*(3-2*blend)
                proximal=names.index(transition['proximalJoint']);distal=names.index(transition['distalJoint']);mass=skin[proximal]
                # Overlapping bands transfer only the mass that reached this joint.
                skin[proximal]=mass*(1-blend);skin[distal]+=mass*blend
            weights.extend([skin.tolist()for _ in ring]);created.extend(lower.tolist())
            i=j=0
            while i<len(upper)or j<len(lower):
                a=int(upper[i%len(upper)]);b=int(lower[j%len(lower)])
                if i<len(upper)and(j==len(lower)or (upper_angles[(i+1)%len(upper)]if i+1<len(upper)else 2*np.pi)<=(angles[(j+1)%len(lower)]if j+1<len(lower)else 2*np.pi)):
                    face=[a,b,int(upper[(i+1)%len(upper)])];i+=1
                else:face=[a,b,int(lower[(j+1)%len(lower)])];j+=1
                faces.append(face);face_parts.append(part);face_provenance.append(-1)
            upper=lower;upper_angles=angles
        cap_center=len(positions);positions.append([float(np.asarray(positions)[upper,0].mean()),sole,0.]);parts.append(part);regions.append(region);weights.append(skin.tolist());provenance.append(-1)
        for k in range(len(upper)):faces.append([cap_center,int(upper[(k+1)%len(upper)]),int(upper[k])]);face_parts.append(part);face_provenance.append(-1)
        reports.append(dict(partId=part,cutY=cut,soleY=sole,actualCutRingVertices=len(loop),newShellVertices=len(created)+1,sourceSilhouetteRows=[int(available.min()),int(available.max())],depthMeasured=False))
    positions=np.asarray(positions);faces=np.asarray(faces,np.int32);used=np.unique(faces);lookup=np.full(len(positions),-1,np.int32);lookup[used]=np.arange(len(used));weights=np.asarray(weights)[used];ids=np.argsort(-weights,axis=1,kind='stable')[:,:4];values=np.take_along_axis(weights,ids,axis=1);values/=values.sum(1,keepdims=True)
    previous=np.asarray(provenance,np.int32)[used];preserved=previous>=0;ids[preserved]=cage['skin_joints'][previous[preserved]];values[preserved]=cage['skin_weights'][previous[preserved]]
    out=dict(cage);out.update(positions=positions[used],triangles=lookup[faces],vertex_parts=np.asarray(parts,np.int32)[used],vertex_skin_regions=np.asarray(regions,np.int32)[used],face_parts=np.asarray(face_parts,np.int32),skin_joints=ids.astype(np.int32),skin_weights=values,source_previous_vertex_ids=previous)
    out['neck_ring_vertex_ids']=lookup[cage['neck_ring_vertex_ids']];previous_caps=set(map(int,cage['neck_cap_face_ids']));out['neck_cap_face_ids']=np.flatnonzero(np.isin(face_provenance,list(previous_caps))).astype(np.int32);out['sole_vertex_ids']=np.flatnonzero(np.isin(out['positions'][:,1],[float(s['soleY'])for s in specs])).astype(np.int32)
    preserved=out['source_previous_vertex_ids']>=0;error=float(abs(out['positions'][preserved]-cage['positions'][out['source_previous_vertex_ids'][preserved]]).max(initial=0))
    return out,dict(parts=reports,preservedVertexPositionMaximumError=error,sourceXYRole='physical profile from caller part/AA contract; original fine XY/UV/RGBA remain separate',fixedRigArraysUnchanged=True)


def bind_front_source_cells(positions,triangles,face_parts,source_rgba,source_parts,coverage_only,part_ids):
    """Exact source-cell subdivisions on actual front parent facets.

    The front source projection is XY/+Z by the layer contract. Every physical
    fine face remains inside one physical parent triangle. AA-only source
    cells retain coverage geometry and never enter physical_face_ids.
    """
    selected=np.isin(source_parts,part_ids)&(source_rgba[:,:,3]>0);physical=selected&~coverage_only;h,w=selected.shape;points=[];parents=[];barycentric=[];local_offsets=[];parts=[];faces=[];physical_faces=[];lookup={};covered=np.zeros(selected.shape)
    tri=positions[triangles];normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);front=np.flatnonzero(np.isin(face_parts,part_ids)&(normals[:,2]>1e-12))
    for fi in front:
        xyz=tri[fi];xy=xyz[:,:2];part=int(face_parts[fi]);low=np.maximum(np.floor(xy.min(0)+.5).astype(int),0);high=np.minimum(np.floor(xy.max(0)+.5).astype(int),[w-1,h-1])
        for yy in range(low[1],high[1]+1):
            for xx in range(low[0],high[0]+1):
                if not physical[yy,xx]or source_parts[yy,xx]!=part:continue
                poly=[np.r_[xy[k],np.eye(3)[k]]for k in range(3)]
                for axis,bound,sign in [(0,xx-.5,1),(0,xx+.5,-1),(1,yy-.5,1),(1,yy+.5,-1)]:
                    out=[]
                    for k,b in enumerate(poly):
                        a=poly[k-1];da=(a[axis]-bound)*sign;db=(b[axis]-bound)*sign
                        if (da>=0)!=(db>=0):out.append(a+(b-a)*(da/(da-db)))
                        if db>=0:out.append(b)
                    poly=out
                    if len(poly)<3:break
                if len(poly)<3:continue
                poly=np.asarray(poly);area=abs(np.dot(poly[:,0],np.roll(poly[:,1],1))-np.dot(poly[:,1],np.roll(poly[:,0],1)))*.5
                if area<1e-12:continue
                covered[yy,xx]+=area;polygon=[]
                for vertex in poly:
                    point=vertex[2:]@xyz;key=(part,*np.round(point,9))
                    if key not in lookup:lookup[key]=len(points);points.append(point);parents.append(fi);barycentric.append(vertex[2:]);local_offsets.append([0.,0.,0.]);parts.append(part)
                    polygon.append(lookup[key])
                for k in range(1,len(polygon)-1):
                    ids=[polygon[0],polygon[k],polygon[k+1]]
                    if len(set(ids))==3:physical_faces.append(len(faces));faces.append(ids)
    # Boundary AA is coverage, not an anatomical volume. Bind these tiny
    # source cells to a real nearby front facet, preserving their source XY.
    for part in part_ids:
        available=front[face_parts[front]==part];tree=cKDTree(tri[available,:,:2].mean(1));y,x=np.nonzero(selected&coverage_only&(source_parts==part))
        for xx,yy in zip(x,y):
            polygon=[]
            for xy in [[xx-.5,yy-.5],[xx+.5,yy-.5],[xx+.5,yy+.5],[xx-.5,yy+.5]]:
                key=('aa',int(part),*xy)
                if key not in lookup:
                    _,near=tree.query(xy,k=min(16,len(available)));candidates=available[np.atleast_1d(near)];t=tri[candidates];a=t[:,1,:2]-t[:,0,:2];b=t[:,2,:2]-t[:,0,:2];delta=np.asarray(xy)-t[:,0,:2];det=a[:,0]*b[:,1]-a[:,1]*b[:,0];v=(delta[:,0]*b[:,1]-delta[:,1]*b[:,0])/det;z=(a[:,0]*delta[:,1]-a[:,1]*delta[:,0])/det;weights=np.maximum(np.c_[1-v-z,v,z],0);weights/=weights.sum(1,keepdims=True);base=np.einsum('ni,nij->nj',weights,t);choice=np.linalg.norm(base[:,:2]-xy,axis=1).argmin();parent=int(candidates[choice]);point=np.r_[xy,base[choice,2]];u=tri[parent,1]-tri[parent,0];u/=np.linalg.norm(u);normal=normals[parent]/np.linalg.norm(normals[parent]);frame=np.stack([u,np.cross(normal,u),normal],axis=1);lookup[key]=len(points);points.append(point);parents.append(parent);barycentric.append(weights[choice]);local_offsets.append(frame.T@(point-base[choice]));parts.append(part)
                polygon.append(lookup[key])
            faces.extend([[polygon[0],polygon[1],polygon[2]],[polygon[0],polygon[2],polygon[3]]]);covered[yy,xx]=1.
    points=np.asarray(points);faces=np.asarray(faces,np.int32);parents=np.asarray(parents,np.int32);weights=np.asarray(barycentric);offset=np.asarray(local_offsets);part=np.asarray(parts,np.int32)
    appearance=dict(positions=points,triangles=faces,source_uv=points[:,:2].copy(),texture=source_rgba.copy(),source_chart_mask=selected,coverage_only_mask=coverage_only.copy(),vertex_parts=part)
    attachment=dict(part=part,triangle=parents,barycentric=weights,offset_local=offset,physical_face_ids=np.asarray(physical_faces,np.int32),shared_vertex_ids=np.arange(len(points),dtype=np.int32),shared_representatives=np.arange(len(points),dtype=np.int32),collision_triangles=faces[physical_faces])
    return appearance,attachment,dict(sourceTexels=int(selected.sum()),physicalSourceTexels=int(physical.sum()),coverageOnlyTexels=int((selected&coverage_only).sum()),maximumPhysicalCoverageError=float(abs(covered[physical]-1).max(initial=0)),uncoveredPhysicalTexels=int((covered[physical]<1-1e-8).sum()),physicalFineOffsetMaximum=0.,physicalFineFaceCount=len(physical_faces),coverageOnlyFineFaceCount=len(faces)-len(physical_faces),originalRGBAUnchanged=True,sourceXYUVUnchanged=True)
