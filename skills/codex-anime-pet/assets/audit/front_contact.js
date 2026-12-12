clearance => {
  const player = reviewPlayer, vrm = player.active.vrm, h = vrm.humanoid
  const bone = name => h.getNormalizedBoneNode(name)
  const chest = bone('chest') || bone('spine')
  const height = player.active.bounds.max.y - player.active.bounds.min.y
  const axes = chest.matrixWorld.clone()
  const point = chest.position.clone()
  // The camera can turn. Measure contact along the torso's forward axis.
  const sides = ['left', 'right']
  const arms = sides.map(s => ['UpperArm','LowerArm','Hand'].map(k => bone(s+k)))
  player.scene.updateMatrixWorld(true)
  const groups = new Map()
  for (const k of ['hips','spine','chest','upperChest','neck','leftShoulder','rightShoulder','head','leftHand','rightHand']) {
    const b = h.getRawBoneNode(k)
    if (b) groups.set(b, k === 'head' ? 1 : k === 'leftHand' ? 2 : k === 'rightHand' ? 3 : 0)
  }
  // Include finger bones on imported humanoids. Generated mitts only use the wrist.
  for (const [b, type] of [...groups]) {
    if (type >= 2) b.traverse(child => groups.set(child, type))
  }
  const surfaces = [[],[],[],[]]
  const seen = surfaces.map(()=>new Set())
  for (const {mesh} of reviewMeshes) {
    if (!mesh.isSkinnedMesh) continue
    const indices = mesh.geometry.attributes.skinIndex, weights = mesh.geometry.attributes.skinWeight
    const role = mesh.skeleton.bones.map(b=>groups.get(b))
    const vertices = mesh.geometry.index?.array || Array.from({length:indices.count}, (_,i)=>i)
    for (const i of vertices) {
      let strength = 0, key
      for (let j=0;j<4;j++) {
        const weight = weights.getComponent(i,j)
        if (weight > strength) { strength = weight; key=role[indices.getComponent(i,j)] }
      }
      if (key === undefined) continue
      const p = mesh.getVertexPosition(i,point).applyMatrix4(mesh.matrixWorld)
      const k = (key < 2 ? 130 : 255)/height
      const id = [p.x,p.y,p.z].map(n=>Math.round(n*k)).join(',')
      if (!seen[key].has(id)) {
        seen[key].add(id)
        surfaces[key].push([mesh,i])
      }
    }
  }
  if (!surfaces[0].length || surfaces.slice(2).some(cloud => !cloud.length))
    throw new Error('Front contact requires skinned torso and hand surfaces')
  const position = b => b.getWorldPosition(point.clone())
  const rotation = b => b.getWorldQuaternion(b.quaternion.clone())
  const tips = arms.map(([,,hand],side)=>{
    const wrist = position(hand)
    const cloud = surfaces[side+2].map(([mesh,i])=>mesh.getVertexPosition(i,point.clone())
        .applyMatrix4(mesh.matrixWorld).sub(wrist))
    cloud.sort((a,b)=>b.lengthSq()-a.lengthSq())
    return cloud.slice(0,Math.ceil(cloud.length*.1)).reduce((a,b)=>a.add(b),point.clone().setScalar(0))
        .normalize().applyQuaternion(rotation(hand).invert())
  })
  const facing = point.clone()
  const n=256, size=height/n
  const depth = new Float32Array(n*n)
  const index = p => {
    const x = Math.floor(p.x/size+n*.5), y = Math.floor(p.y/size+n*.5)
    return x<2 || x>=n-2 || y<2 || y>=n-2 ? -1 : x+n*y
  }
  function measure(){
    axes.copy(chest.matrixWorld).invert()
    depth.fill(-Infinity)
    for (const cloud of surfaces.slice(0,2)) {
      for (const [mesh,i] of cloud) {
        const p=mesh.getVertexPosition(i,point).applyMatrix4(mesh.matrixWorld).applyMatrix4(axes)
        const k=index(p)
        if (k>=0 && p.z>depth[k]) depth[k]=p.z
      }
    }
    return arms.map(([shoulder,elbow,hand],side)=>{
      const w=position(hand).applyMatrix4(axes)
      let delta = 0
      const cloud=surfaces[side+2]
      for (const [mesh,i] of cloud) {
        const p=mesh.getVertexPosition(i,point).applyMatrix4(mesh.matrixWorld).applyMatrix4(axes)
        const k=index(p)
        if (k<0) continue
        let front=-Infinity
        for(let y=-2;y<=2;y++)for(let x=-2;x<=2;x++){
          const d=depth[k+x+y*n]
          if(d>front)front=d
        }
        delta=Math.max(delta,front-p.z+size)
      }
      // A gesture behind the avatar should stay behind it.
      return w.z>=-height*.025 ? delta : 0
    })
  }
  // Project each sleeve section out of the chest in torso-local coordinates.
  // Keep room for the lining behind the elbow. Each pass restores both link
  // lengths, so a wide cuff cannot stretch the skeleton to reach a target.
  function clearSleeve(side, shoulder, joint, end, upperLength, lowerLength) {
    const {radius, arms: profiles} = clearance
    const radii = profiles[side]
    const inv = axes.copy(chest.matrixWorld).invert()
    const origin = shoulder.clone().applyMatrix4(inv)
    const elbow = joint.clone().add(shoulder).applyMatrix4(inv)
    const wrist = end.clone().add(shoulder).applyMatrix4(inv)
    const outward = Math.sign(origin.x)
    const forearm = wrist.clone().sub(elbow).normalize()
    const change = point.clone(), probe = point.clone()
    for (let pass=0; pass<32; pass++) {
      for (let i=0; i<radii.length; i++) {
        const t = i/(radii.length-1)
        probe.lerpVectors(elbow, wrist, t)
        const behind = Math.max(.15*radius, radii[i]-.38*radius) - probe.z
        if (behind>0) {
          elbow.z += behind*(1-t)
          wrist.z += behind*t
          probe.lerpVectors(elbow, wrist, t)
        }
        const gap = radius + radii[i] - Math.hypot(probe.x, probe.z)
        if (gap<=0) continue
        // Slide along the near flank on the outside. Across the centreline
        // preserve the gesture by sending the forearm forward instead.
        const flank = Math.min(1, Math.max(0, outward*probe.x/(.9*radius)))
        change.set(outward*flank, 0, Math.max(.08, 1-flank+probe.z/radius)).normalize()
        const amount = gap/((1-t)**2 + t**2)
        elbow.addScaledVector(change, (1-t)*amount)
        wrist.addScaledVector(change, t*amount)
      }
      // A moving elbow can overtake the wrist during contact. Keep the bend
      // on the source side before restoring length to avoid a sudden flip.
      change.subVectors(wrist, elbow)
      const shortfall = .75*lowerLength - change.dot(forearm)
      if (shortfall>0) {
        wrist.addScaledVector(forearm, shortfall)
        change.subVectors(wrist, elbow)
      }
      change.multiplyScalar(.5*(1-lowerLength/change.length()))
      wrist.sub(change)
      elbow.add(change).sub(origin).setLength(upperLength).add(origin)
    }
    wrist.sub(elbow).setLength(lowerLength).add(elbow)
    joint.copy(elbow.applyMatrix4(chest.matrixWorld)).sub(shoulder)
    end.copy(wrist.applyMatrix4(chest.matrixWorld)).sub(shoulder)
  }
  // Solve two rigid links in the plane transported from the source pose.
  // Spend reach on clearance first, reducing the lateral component if needed.
  function apply(arm, advance, side){
    if (!clearance && advance<1e-6) return
    const [upper,lower,hand]=arm
    const u=position(upper), e=position(lower), w=position(hand)
    const saved=rotation(hand), a=e.distanceTo(u), b=w.distanceTo(e)
    const source=w.clone().sub(u)
    const target=source.clone().addScaledVector(facing,advance)
    const z=Math.min(target.dot(facing),.97*(a+b))
    if (target.length()>a+b) {
      target.addScaledVector(facing,-target.dot(facing))
      target.setLength(Math.sqrt((a+b)**2-z*z)).addScaledVector(facing,z)
    }
    const length=Math.max(Math.abs(a-b)+1e-7,Math.min(a+b,target.length()))
    const axis=target.normalize(), from=source.normalize()
    const swing=hand.quaternion.clone().setFromUnitVectors(from,axis)
    const bend=e.clone().sub(u)
    bend.addScaledVector(from,-bend.dot(from)).applyQuaternion(swing)
    const project=(a*a-b*b+length*length)/(2*length)
    const joint=axis.clone().multiplyScalar(project).addScaledVector(bend.normalize(), Math.sqrt(Math.max(0,a*a-project*project)))
    const end=axis.clone().multiplyScalar(length)
    if (clearance) clearSleeve(side, u, joint, end, a, b)
    const rotate=(node,x,y)=>{
      const change=node.quaternion.clone().setFromUnitVectors(x.normalize(),y.normalize())
      node.quaternion.copy(rotation(node.parent).invert().multiply(change).multiply(rotation(node)))
      node.updateMatrixWorld(true)
    }
    rotate(upper,e.sub(u),joint.clone())
    rotate(lower,position(hand).sub(position(lower)),end.sub(joint))
    hand.quaternion.copy(rotation(hand.parent).invert().multiply(saved))
    hand.updateMatrixWorld(true)
  }
  // A backward-folded mitt can disappear into its own sleeve in an otherwise clear pose.
  function alignHand([,lower,hand],side) {
    const wrist = position(hand)
    const forearm = wrist.sub(position(lower)).normalize()
    const world = rotation(hand)
    const fingers = tips[side].clone().applyQuaternion(world).normalize()
    const bend = fingers.angleTo(forearm)
    const limit = Math.PI/3
    if (bend <= limit) return
    const swing = hand.quaternion.clone().setFromUnitVectors(fingers,forearm)
    swing.slerp(hand.quaternion.clone().identity(),limit/bend)
    hand.quaternion.copy(rotation(hand.parent).invert().multiply(swing).multiply(world))
    hand.updateMatrixWorld(true)
  }
  // A hand cleared against the torso can still land inside the opposite sleeve.
  // Measure the fitted pose, then let the caller ease the correction in time.
  function crossing([upper,lower,hand], side) {
    const wrist = position(hand)
    const reach = wrist.distanceTo(position(lower))
    const palm = wrist.addScaledVector(tips[side].clone().applyQuaternion(rotation(hand)), .16*reach)
    const [otherUpper,otherLower,otherHand] = arms[1-side].map(position)
    const radius = Math.min(.045*height,.43*reach)
    let clearance = 0
    for (const [start,end] of [[otherUpper,otherLower],[otherLower,otherHand]]) {
      const segment = end.clone().sub(start)
      const along = Math.max(0,Math.min(1,
          ((palm.x-start.x)*segment.x+(palm.y-start.y)*segment.y) /
          Math.max(1e-10,segment.x**2+segment.y**2)))
      const nearest = start.clone().addScaledVector(segment,along)
      const distance = Math.hypot(nearest.x-palm.x,nearest.y-palm.y)
      if (distance >= radius) continue
      const extra = nearest.z + Math.sqrt(radius**2-distance**2) - palm.z
      clearance = Math.max(clearance, Math.min(.55*reach,extra))
    }
    return clearance
  }
  const changes = motionFit.stats.changes
  window.frontBatch = ({times,distances,checkCrossing}) => times.map((time,i)=>{
    if (time>motionFit.last) player.step(time-motionFit.last)
    motionFit.last=time
    if (Math.abs(player.snapshot().time-time)>1e-6) throw new Error('Source pose was skipped')
    player.scene.updateMatrixWorld(true)
    if (!distances) {
      const saved=arms.map(chain=>chain[2].quaternion.clone())
      arms.forEach(alignHand)
      vrm.humanoid.update()
      player.scene.updateMatrixWorld(true)
      const probes=measure()
      arms.forEach((chain,i)=>chain[2].quaternion.copy(saved[i]))
      return probes
    }
    facing.set(0,0,1).transformDirection(chest.matrixWorld)
    const saved=arms.map(chain=>chain.map(b=>b.quaternion.clone().normalize()))
    arms.forEach((arm,side)=>apply(arm,distances[i][side],side))
    arms.forEach(alignHand)
    if (checkCrossing) {
      const offsets = arms.map(crossing)
      arms.forEach((chain,side)=>chain.forEach((b,j)=>b.quaternion.copy(saved[side][j])))
      return offsets
    }
    const initial = arms.flatMap((chain,side) => chain.map((bone,j) => [bone,saved[side][j]]))
    const before = new Map(initial)
    const values=motionFit.source.map(entry=>{
      const q=entry.target.quaternion.clone().normalize()
      if (q.angleTo(before.get(entry.target))>1e-5) changes[entry.bone]++
      q.premultiply(entry.inverseParent).multiply(entry.sourceBasis).normalize()
      return q.toArray()
    })
    arms.forEach((chain,side)=>chain.forEach((b,j)=>b.quaternion.copy(saved[side][j])))
    return values
  })
  return {samples:surfaces.map(cloud=>cloud.length),height}
}
