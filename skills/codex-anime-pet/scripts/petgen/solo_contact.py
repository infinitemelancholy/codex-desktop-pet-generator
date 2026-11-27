"""Same-actor clap IK driven by actual visible hand triangle anchors.

Visible flat hand faces are not anatomical palm/side reconstructions. Their
registered anchors and normals are inferred; full hand material and collision
acceptance remain separate from the measured FK/skinning contact residuals.
"""
import numpy as np

from .rig import forward_kinematics, rotation_between, skin_positions, two_bone_ik


def select_visible_palm_anchor(mesh, rig, chain, owner, *, eligible_faces=None):
    """Freeze one actual known same-owner triangle nearest the Palm joint."""
    names=list(rig['joint_names'])
    palm=np.asarray(rig['joint_rest'][names.index(chain[3])],float)
    faces=np.asarray(mesh['triangles'])
    eligible=(np.asarray(mesh['face_owners'])==owner)&np.asarray(mesh['known_faces'])
    if eligible_faces is not None:
        supplied=np.asarray(eligible_faces,bool)
        if supplied.shape!=eligible.shape:raise ValueError('Hand skin face eligibility must match actual mesh faces')
        eligible&=supplied
    selected=np.flatnonzero(eligible)
    tri=np.asarray(mesh['positions'])[faces[selected]]
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    valid=np.linalg.norm(normals,axis=1)>1e-10
    selected,tri,normals=selected[valid],tri[valid],normals[valid]
    if not len(selected):raise ValueError('Visible hand owner has no known nondegenerate triangles')
    nearest=int(np.argmin(np.linalg.norm(tri.mean(axis=1)-palm,axis=1)))
    normal=normals[nearest]/np.linalg.norm(normals[nearest])
    sign=1. if normal[2]>=0 else -1.
    return dict(faceId=int(selected[nearest]),barycentric=[1/3]*3,normalSign=sign,
                sourcePoint=tri[nearest].mean(axis=0).tolist(),owner=int(owner),
                provenance='inferred-visible-skin-triangle-near-palm-joint' if eligible_faces is not None else 'inferred-visible-hand-triangle-near-palm-joint',
                explicitSkinMaterialDomain=eligible_faces is not None,anatomicalPalmConfirmed=False)


def _smooth(value):
    t=min(1.,max(0.,float(value)))
    return t**3*(10+t*(-15+6*t))


def _blend_rotation(first,second,amount):
    relative=first.T@second
    angle=float(np.arccos(np.clip((np.trace(relative)-1)/2,-1.,1.)))
    if angle<1e-10:return first.copy()
    if np.pi-angle<1e-6:
        _,vectors=np.linalg.eigh((relative+relative.T)/2)
        axis=vectors[:,-1]
        dominant=int(np.argmax(np.abs(axis)))
        if axis[dominant]<0:axis=-axis
    else:
        axis=np.array([relative[2,1]-relative[1,2],relative[0,2]-relative[2,0],relative[1,0]-relative[0,1]])/(2*np.sin(angle))
    axis/=np.linalg.norm(axis);x,y,z=axis
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    value=angle*amount
    return first@(np.eye(3)+np.sin(value)*skew+(1-np.cos(value))*(skew@skew))


def clap_contact_phase(time_ms,duration_ms=3200.):
    t=(time_ms%duration_ms)/duration_ms
    knots=[(0.,0.),(.18,.2),(.28,1.),(.34,1.),(.48,.1),(.62,1.),(.68,1.),(.85,0.),(1.,0.)]
    for (a,x),(b,y) in zip(knots,knots[1:]):
        if t<=b:
            strength=x+(y-x)*_smooth((t-a)/(b-a));break
    state='hold' if .28<=t<=.34 or .62<=t<=.68 else 'approach' if .18<t<.28 or .48<t<.62 else 'release' if .34<t<.48 or .68<t<.85 else 'prepare'
    return strength,state


def solve_clap(mesh,rig,arms,time_ms,*,base_local_rotations=None,
               root_translation=(0.,0.,0.),contact_center=None,surface_gap=.8,
               duration_ms=3200.,max_iterations=18):
    """Solve both fixed-length arm chains, wrist orientation, FK and skinning.

    arms[side] = {chain:[shoulder,elbow,wrist,palm],contact:{faceId,
    barycentric,normalSign,owner}}. Palm joints define longitudinal directions;
    contact points/normals always come from actual posed mesh triangles.
    A frozen chest-front center is used for both hands, with separate approach
    offsets and opposed normals. No joint/world vertex is overwritten.
    """
    names=list(rig['joint_names']);parents=np.asarray(rig['joint_parents'],int)
    rest=np.asarray(rig['joint_rest'],float);faces=np.asarray(mesh['triangles'])
    local=np.broadcast_to(np.eye(3),(len(names),3,3)).copy() if base_local_rotations is None else np.asarray(base_local_rotations,float).copy()
    translation=np.asarray(root_translation,float)
    if (set(arms)!={'left','right'} or not np.isfinite(time_ms) or time_ms<0 or duration_ms<=0
            or surface_gap<0 or not isinstance(max_iterations,int) or max_iterations<1):
        raise ValueError('Two registered arms, valid clock/gap and iteration budget required')
    positions,world=forward_kinematics(rig,local,root_translation=translation)
    baseline_vertices=skin_positions(mesh,rig,positions,world)
    configured={}
    for side,spec in arms.items():
        chain=[names.index(name) for name in spec['chain']]
        if len(chain)!=4 or any(parents[chain[i]]!=chain[i-1] for i in (1,2,3)):
            raise ValueError('Clap requires actual shoulder-elbow-wrist-palm hierarchy')
        anchor=spec['contact'];face=int(anchor['faceId']);bary=np.asarray(anchor['barycentric'],float)
        if (face<0 or face>=len(faces) or bary.shape!=(3,) or min(bary)<0 or abs(bary.sum()-1)>1e-9
                or not bool(mesh['known_faces'][face]) or int(mesh['face_owners'][face])!=int(anchor['owner'])):
            raise ValueError('Clap anchor must name an actual known hand triangle and barycentric point')
        tri=np.asarray(mesh['positions'])[faces[face]]
        normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])*float(anchor['normalSign']);normal/=np.linalg.norm(normal)
        long=rest[chain[3]]-rest[chain[2]];long-=normal*(normal@long);long/=np.linalg.norm(long)
        rest_basis=np.column_stack([normal,long,np.cross(normal,long)])
        configured[side]=dict(chain=chain,anchor=anchor,point=bary@tri,rest_basis=rest_basis,
                              shoulder=positions[chain[0]].copy(),pole=positions[chain[1]].copy(),
                              baselineContact=bary@baseline_vertices[faces[face]],baselineWristRotation=world[chain[2]].copy(),
                              handVertexIds=spec.get('handVertexIds'),
                              lengths=[np.linalg.norm(rig['joint_offsets'][chain[i]]) for i in (1,2)])
    shoulders=np.array([configured[side]['shoulder'] for side in ('left','right')])
    arm_length=float(np.mean([sum(value['lengths']) for value in configured.values()]))
    center=shoulders.mean(axis=0)+[0.,.53*arm_length,-.10*arm_length] if contact_center is None else np.asarray(contact_center,float)
    if center.shape!=(3,) or not np.isfinite(center).all():raise ValueError('Finite chest-front XYZ contact center required')
    strength,state=clap_contact_phase(time_ms,duration_ms)
    phase=(time_ms%duration_ms)/duration_ms
    activation=_smooth(phase/.18) if phase<.18 else 1-_smooth((phase-.85)/.15) if phase>.85 else 1.
    if phase>.85:state='recover'
    for side,item in configured.items():
        sign=-1. if side=='left' else 1.
        normal=np.array([-sign,0.,0.]);long=np.array([0.,-1.,0.])
        desired=np.column_stack([normal,long,np.cross(normal,long)])@item['rest_basis'].T
        # Approach is spatial, not a jump from rest to a coincident marker.
        opening=(1-strength)*arm_length*(.12 if side=='left' else .14)
        contact_target=center+[sign*(surface_gap/2+opening),0.,0.]
        item['target']=item['baselineContact']*(1-activation)+contact_target*activation
        item['orientation']=_blend_rotation(item['baselineWristRotation'],desired,activation)
        item['normal']=item['orientation']@item['rest_basis'][:,0]
        item['wristTarget']=item['target']-item['orientation']@(item['point']-rest[item['chain'][2]])
    reached={};history=[]
    for iteration in range(max_iterations):
        for side,item in configured.items():
            shoulder,elbow,wrist,palm=item['chain']
            positions,world=forward_kinematics(rig,local,root_translation=translation)
            bend,end,reachable=two_bone_ik(positions[shoulder],item['wristTarget'],*item['lengths'],item['pole'])
            reached[side]=bool(reachable)
            for joint,child,target in ((shoulder,elbow,bend),(elbow,wrist,end)):
                desired=rotation_between(positions[child]-positions[joint],target-positions[joint])@world[joint]
                local[joint]=world[parents[joint]].T@desired if parents[joint]>=0 else desired
                positions,world=forward_kinematics(rig,local,root_translation=translation)
            local[wrist]=world[parents[wrist]].T@item['orientation']
            positions,world=forward_kinematics(rig,local,root_translation=translation)
        vertices=skin_positions(mesh,rig,positions,world)
        maximum=0.;normal_error=0.
        for side,item in configured.items():
            anchor=item['anchor'];tri=vertices[faces[anchor['faceId']]]
            point=np.asarray(anchor['barycentric'])@tri
            normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])*anchor['normalSign'];normal/=np.linalg.norm(normal)
            residual=item['target']-point
            maximum=max(maximum,float(np.linalg.norm(residual)))
            normal_error=max(normal_error,float(np.linalg.norm(normal-item['normal'])))
            item['pointActual']=point;item['normalActual']=normal
            item['wristTarget']+=.8*residual
            item['orientation']=rotation_between(normal,item['normal'])@item['orientation']
        history.append(dict(iteration=iteration+1,anchorResidual=maximum,normalResidual=normal_error))
        if maximum<.02 and normal_error<.002:break
    children=np.flatnonzero(parents>=0)
    bone_error=float(np.max(np.abs(np.linalg.norm(positions[children]-positions[parents[children]],axis=1)-np.linalg.norm(np.asarray(rig['joint_offsets'])[children],axis=1)),initial=0.))
    actual={side:item['pointActual'] for side,item in configured.items()}
    normals={side:item['normalActual'] for side,item in configured.items()}
    halfspace={}
    for side,item in configured.items():
        # Only the Palm neighborhood, not the forearm owner, is a hand check.
        if item['handVertexIds'] is not None:
            hand=np.asarray(item['handVertexIds'],int)
            if hand.ndim!=1 or not len(hand) or hand.min()<0 or hand.max()>=len(vertices):
                raise ValueError('Explicit hand surface vertex domain must index the actual mesh')
        else:
            ids=np.flatnonzero(np.asarray(mesh['vertex_owners'])==item['anchor']['owner'])
            wrist=rest[item['chain'][2]];palm=rest[item['chain'][3]]
            hand=ids[np.linalg.norm(np.asarray(mesh['positions'])[ids]-item['point'],axis=1)<=1.1*np.linalg.norm(palm-wrist)]
        signed=vertices[hand,0]-center[0]
        halfspace[side]=float(max(0.,np.max(signed if side=='left' else -signed,initial=0.)))
    distance=float(np.linalg.norm(actual['left']-actual['right']))
    opposition=float(normals['left']@normals['right'])
    return dict(local_rotations=local,root_translation=translation,joint_positions=positions,
                joint_rotations=world,positions=vertices,evidence=dict(timeMs=float(time_ms),phase=state,strength=strength,
                    contactCenter=center.tolist(),surfaceGap=surface_gap,anchors={side:item['anchor'] for side,item in configured.items()},
                    actualContactPoints={side:value.tolist() for side,value in actual.items()},
                    actualTriangleNormals={side:value.tolist() for side,value in normals.items()},
                    anchorDistance=distance,normalDot=opposition,handHalfspacePenetration=halfspace,
                    wristTargetsReachable=reached,maximumBoneLengthError=bone_error,iterations=history,
                    fkSkinningApplied=True,immutableRestAndUV=True,
                    nearContactPoseReached=bool(state=='hold' and distance<=surface_gap+.1 and opposition<-.98 and max(halfspace.values())<1e-6),
                    anchorContactEstablished=False,
                    contactAnchorsInferred=True,handSideMaterialPassed=False,collisionPassed=False,
                    fullClapPassed=False,fullActionPassed=False,nativePassed=False,installed=False))


def solve_garment_floor(mesh, posed_positions, *, garment_owner, ground_y,
                        seam_binding_ids, membrane_stiffness=8.):
    """Minimum displacement membrane projection with a frozen real seam.

    Operates on shared binding vertices, then scatters to material corners.
    The upper image-Y bound is the actual stage plane. This solves floor
    contact only; body and self collision remain explicit downstream gates.
    """
    from scipy.sparse import coo_matrix, eye
    from scipy.optimize import minimize
    before=np.asarray(posed_positions,float)
    shared=np.asarray(mesh['shared_grid_ids'],int)
    owners=np.asarray(mesh['binding_vertex_owners'],int)
    selected=np.flatnonzero(np.asarray(mesh['vertex_owners'])==garment_owner)
    ids=np.unique(shared[selected])
    supplied_seam=np.asarray(seam_binding_ids,int)
    cross_owner=np.intersect1d(ids,np.unique(shared[np.asarray(mesh['vertex_owners'])!=garment_owner]))
    seam=np.union1d(supplied_seam,cross_owner)
    if (before.shape!=np.asarray(mesh['positions']).shape or not np.isfinite(before).all()
            or not len(ids) or not len(seam) or not np.isin(seam,ids).all()
            or not np.isfinite(ground_y) or membrane_stiffness<0):
        raise ValueError('Actual finite posed mesh, garment seam and stage plane required')
    # A binding point is one physical point, including material/owner seams.
    low=np.full((len(owners),3),np.inf);high=np.full((len(owners),3),-np.inf)
    np.minimum.at(low,shared,before);np.maximum.at(high,shared,before)
    shared_difference=float(np.max(high-low))
    if shared_difference>1e-7:
        return dict(positions=before.copy(),accepted=False,evidence=dict(
            failure='Input splits one binding point into multiple posed corners; binding/geometry solve required',
            sharedPoseDifferenceBefore=shared_difference,sharedPoseDifferenceAfter=shared_difference,
            floorPassed=False,bodyCollisionPassed=False))
    lowest=high[:,1]
    inverse=np.full(len(owners),-1,int);inverse[ids]=np.arange(len(ids))
    faces=np.asarray(mesh['binding_triangles'],int)
    faces=faces[np.asarray(mesh['face_owners'])==garment_owner]
    edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    edges=inverse[edges];n=len(ids)
    rows=np.r_[edges[:,0],edges[:,1],edges[:,0],edges[:,1]]
    cols=np.r_[edges[:,0],edges[:,1],edges[:,1],edges[:,0]]
    vals=np.r_[np.ones(2*len(edges)),-np.ones(2*len(edges))]
    h=eye(n,format='csr')+membrane_stiffness*coo_matrix((vals,(rows,cols)),shape=(n,n)).tocsr()
    upper=np.minimum(0.,ground_y-lowest[ids])
    local_seam=inverse[seam]
    seam_penetration=float(np.maximum(0.,-upper[local_seam]).max(initial=0.))
    if seam_penetration>1e-8:
        return dict(positions=before.copy(),accepted=False,evidence=dict(failure='Pinned garment seam penetrates floor; body solve required',seamPenetration=seam_penetration,crossOwnerSeamCount=len(cross_owner),sharedPoseDifferenceBefore=shared_difference,sharedPoseDifferenceAfter=shared_difference,floorPassed=False,bodyCollisionPassed=False))
    bounds=[(None,float(value)) for value in upper]
    for index in local_seam:bounds[index]=(0.,0.)
    def objective(delta):
        gradient=h@delta
        return .5*float(delta@gradient),gradient
    result=minimize(objective,upper.copy(),jac=True,bounds=bounds,method='L-BFGS-B',
                    options=dict(ftol=1e-12,gtol=1e-7,maxiter=500))
    displacement=np.zeros(len(owners));displacement[ids]=result.x
    after=before.copy();after[:,1]+=displacement[shared]
    penetration=float(np.maximum(0.,after[selected,1]-ground_y).max(initial=0.))
    seam_residual=float(np.abs(result.x[local_seam]).max(initial=0.))
    passed=bool(result.success and penetration<1e-7 and seam_residual<1e-9)
    return dict(positions=after if passed else before.copy(),accepted=passed,evidence=dict(
        optimizerSuccess=bool(result.success),optimizerMessage=str(result.message),iterations=int(result.nit),
        garmentOwner=int(garment_owner),bindingVertices=n,triangles=len(faces),seamBindingIds=seam.tolist(),
        crossOwnerSeamCount=len(cross_owner),sharedPoseDifferenceBefore=shared_difference,sharedPoseDifferenceAfter=shared_difference,
        groundY=float(ground_y),floorPenetrationBefore=float(np.maximum(0.,before[selected,1]-ground_y).max(initial=0.)),
        floorPenetrationAfter=penetration,seamResidual=seam_residual,
        maximumDisplacement=float(np.abs(result.x).max(initial=0.)),membraneEnergy=float(result.fun),
        floorPassed=passed,bodyCollisionPassed=False,selfCollisionPassed=False,
        constraintModel='quasistatic graph membrane; stiffness is authored, not measured fabric',
        otherSemanticOwnersUnchanged=bool(np.array_equal(after[np.asarray(mesh['vertex_owners'])!=garment_owner],before[np.asarray(mesh['vertex_owners'])!=garment_owner])),
        sourceRestChanged=False,sourceUVChanged=False,fullActionPassed=False,installed=False))
