async () => {
  // Instrument this review page only. Keep the player's skinning, alpha discard,
  // camera and depth test, including when a sleeve and hand share a material.
  const player = reviewPlayer
  const rig = player.active.vrm.humanoid
  document.getElementById('stage').style.cssText = 'width:232px;height:252px'
  player.resize()
  const sides = ['left', 'right']
  const hands = sides.map(side => rig.getRawBoneNode(side+'Hand'))
  const forearms = sides.map(side => rig.getRawBoneNode(side+'LowerArm'))
  const isolated = {value: false}
  const cuffs = {value: false}
  const patched = new Set()
  for (const {mesh, material} of reviewSlots) {
    if (patched.has(material)) continue
    patched.add(material)
    const indices = hands.concat(forearms).map(bone => mesh.skeleton?.bones.indexOf(bone) ?? -1)
    const previous = material.onBeforeCompile.bind(material)
    material.customProgramCacheKey = () => 'palm-mask-' + material.uuid
    material.onBeforeCompile = (shader, renderer) => {
      previous(shader, renderer)
      shader.uniforms.isolateLimb = isolated
      shader.uniforms.showCuffs = cuffs
      const weight = indices.map(i => i < 0 ? '0.0' :
        `dot(skinWeight, vec4(equal(skinIndex, vec4(${i}.0))))`)
      const vertex = shader.vertexShader
      const fragment = shader.fragmentShader
      shader.vertexShader = 'varying vec4 limbWeight;\n' +
        vertex.slice(0, vertex.lastIndexOf('}')) + `limbWeight = vec4(${weight.join(',')});\n}`
      shader.fragmentShader = 'uniform bool isolateLimb, showCuffs; varying vec4 limbWeight;\n' +
        fragment.slice(0, fragment.lastIndexOf('}')) + `
          vec2 mask = step(vec2(.58), showCuffs ? limbWeight.zw : limbWeight.xy);
          if (isolateLimb && max(mask.x, mask.y) < .5) discard;
          gl_FragColor = vec4(mask, 0., 1.);
        }`
    }
    material.needsUpdate = true
  }

  const gl = player.renderer.getContext()
  const width = gl.drawingBufferWidth
  const data = new Uint8Array(width * gl.drawingBufferHeight * 4)
  function read() {
    gl.readPixels(0, 0, width, gl.drawingBufferHeight, gl.RGBA, gl.UNSIGNED_BYTE, data)
    let left = 0, right = 0, edge = false
    for (let i = 0; i < data.length; i += 4) {
      if (!data[i+3]) continue
      if (data[i] > 128) left++
      if (data[i+1] > 128) right++
      const x = (i/4) % width
      if (x === 0 || x === width-1 || i < 4*width || i >= data.length-4*width) edge = true
    }
    return [left, right, edge]
  }

  // Independently measure the deformed foot surfaces, including the toes.
  // Projected overlap alone is normal when one foot passes in front of the other.
  const feet = sides.map(side => rig.getRawBoneNode(side+'Foot'))
  const role = new Map()
  feet.forEach((node, side) => node.traverse(child => role.set(child, side)))
  const soles = feet.map(() => [])
  const faces = feet.map(() => [])
  for (const {mesh} of reviewMeshes) {
    if (!mesh.isSkinnedMesh) continue
    const {skinIndex, skinWeight} = mesh.geometry.attributes
    const side = mesh.skeleton.bones.map(bone => role.get(bone))
    const indices = mesh.geometry.index.array
    const vertices = []
    for (const i of new Set(indices)) {
      const weights = [0, 0]
      for (let j=0; j<4; j++) {
        const k = side[skinIndex.getComponent(i,j)]
        if (k !== undefined) weights[k] += skinWeight.getComponent(i,j)
      }
      if (Math.max(...weights) < .5) continue
      const owner = weights[0] > weights[1] ? 0 : 1
      const position = feet[owner].position.clone()
      vertices[i] = {owner, position}
      soles[owner].push([mesh, i, position])
    }
    for (let i=0; i<indices.length; i+=3) {
      const a = vertices[indices[i]], b = vertices[indices[i+1]], c = vertices[indices[i+2]]
      if (a && a.owner === b?.owner && a.owner === c?.owner) {
        faces[a.owner].push({points: [a.position,b.position,c.position], box: player.active.bounds.clone()})
      }
    }
  }
  const boxes = feet.map(() => player.active.bounds.clone())
  const point = feet[0].position.clone()
  function volume(box) {
    box.getSize(point)
    return point.x * point.y * point.z
  }
  // Test just the triangles in the shared volume. Checking edges in
  // both directions catches a narrow toe passing through a broad sole.
  function cuts(a, b) {
    for (let i=0; i<3; i++) {
      segment.subVectors(a[(i+1)%3], a[i])
      if (pierces(a[i], segment, 0, b[0], b[1], b[2])) return true
    }
    return false
  }
  function footContact() {
    boxes.forEach((box, side) => {
      box.makeEmpty()
      for (const [mesh, i, position] of soles[side]) {
        mesh.getVertexPosition(i, position).applyMatrix4(mesh.matrixWorld)
        box.expandByPoint(position)
      }
    })
    const smaller = Math.min(...boxes.map(volume))
    if (!smaller) throw new Error('Expected two modeled foot surfaces for the chat review')
    const shared = boxes[0].intersect(boxes[1])
    const ratio = volume(shared) / smaller
    if (!ratio) return [0, false]
    const [left, right] = faces.map(list => list.filter(
      face => face.box.setFromPoints(face.points).intersectsBox(shared)))
    for (const a of left) for (const b of right) {
      if (a.box.intersectsBox(b.box) && (cuts(a.points,b.points) || cuts(b.points,a.points))) {
        return [ratio, true]
      }
    }
    return [ratio, false]
  }

  // A visible palm can still emerge through a garment. Only test triangles
  // owned by the torso, skipping skin blends at the armhole.
  const torso = new Set(['hips','spine','chest','upperChest'].map(k=>rig.getRawBoneNode(k)))
  const panels = []
  for (const {mesh} of reviewMeshes) {
    if (!mesh.isSkinnedMesh) continue
    const {skinIndex, skinWeight} = mesh.geometry.attributes
    const trunk = mesh.skeleton.bones.map(bone => torso.has(bone))
    const onBody = new Uint8Array(skinIndex.count)
    for (let i=0; i<onBody.length; i++) {
      let weight = 0
      for (let j=0; j<4; j++) {
        if (trunk[skinIndex.getComponent(i,j)]) weight += skinWeight.getComponent(i,j)
      }
      onBody[i] = weight >= .9
    }
    const index = mesh.geometry.index.array, triangles = []
    for (let k=0; k<index.length; k+=3) {
      const a=index[k], b=index[k+1], c=index[k+2]
      if (onBody[a] && onBody[b] && onBody[c]) triangles.push(a,b,c)
    }
    if (!triangles.length) continue
    const vertices = []
    const indices = [...new Set(triangles)]
    for (const i of indices) vertices[i] = point.clone()
    panels.push({mesh, indices, vertices, triangles})
  }

  const start = point.clone(), segment = point.clone()
  const ab = point.clone(), ac = point.clone(), normal = point.clone()
  const offset = point.clone(), cross = point.clone()
  // Two-sided segment/triangle test. Exclude the endpoints and coplanar contact.
  function pierces(origin, direction, from, a, b, c) {
    ab.subVectors(b, a)
    ac.subVectors(c, a)
    normal.crossVectors(ab, ac)
    const denom = normal.dot(direction)
    if (denom === 0) return false
    offset.subVectors(origin, a)
    const t = -normal.dot(offset)/denom
    if (t<=from || t>=1) return false
    cross.crossVectors(offset, direction)
    const u = -ac.dot(cross)/denom, v = ab.dot(cross)/denom
    return u>=0 && v>=0 && u+v<=1
  }
  function pierced(panel, side) {
    const {vertices, triangles} = panel
    forearms[side].getWorldPosition(start)
    hands[side].getWorldPosition(segment).sub(start)
    // The sleeve can be sewn to the body at the elbow.
    for (let i=0; i<triangles.length; i+=3) {
      if (pierces(start, segment, .2, vertices[triangles[i]], vertices[triangles[i+1]], vertices[triangles[i+2]])) return true
    }
    return false
  }
  function sleeveCrossings() {
    for (const {mesh, indices, vertices} of panels) {
      for (const i of indices) mesh.getVertexPosition(i,vertices[i]).applyMatrix4(mesh.matrixWorld)
    }
    return sides.map((_,side)=>panels.some(panel=>pierced(panel,side)))
  }

  const segments = sides.flatMap(side => ['UpperArm', 'LowerArm', 'UpperLeg', 'LowerLeg'].map(
    (bone, i) => [bone, ['LowerArm', 'Hand', 'LowerLeg', 'Foot'][i]]
      .map(key => rig.getNormalizedBoneNode(side+key))))
  const lengths = () => segments.map(([a,b]) =>
    a.getWorldPosition(a.position.clone()).distanceTo(b.getWorldPosition(b.position.clone())))
  const rest = lengths()
  window.reviewHands = async ({action, start, times}) => {
    if (start === 0 && action) await player.play(action)
    return times.map((t, i) => {
      isolated.value = false
      const prev = action ? player.snapshot().time : (start+i-1)/15
      player.step(Math.max(0, t-prev))
      const [left, right, edge] = read()
      const drift = Math.max(...lengths().map((length, j) => Math.abs(length-rest[j])))
      isolated.value = true
      player.renderer.render(player.scene, player.camera)
      const [leftMask, rightMask] = read()
      let sleeves = null
      if (!action) {
        // An overlong outer layer can cover both sleeves while leaving palms visible.
        cuffs.value = true
        player.renderer.render(player.scene, player.camera)
        const [fullL, fullR] = read()
        isolated.value = false
        player.renderer.render(player.scene, player.camera)
        const [l, r] = read()
        cuffs.value = false
        sleeves = [l/Math.max(1, fullL), r/Math.max(1, fullR)]
      }
      return [left, right, leftMask, rightMask, edge, drift, ...footContact(), sleeves, sleeveCrossings()]
    })
  }
  return [width, gl.drawingBufferHeight]
}
