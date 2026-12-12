async () => {
  // Instrument this review page only. Keep the player's skinning, alpha discard,
  // camera and depth test, including when a sleeve and hand share a material.
  const player = reviewPlayer
  const rig = player.active.vrm.humanoid
  document.getElementById('stage').style.cssText = 'width:232px;height:252px'
  player.resize()
  const sides = ['left', 'right']
  const hands = sides.map(side => rig.getRawBoneNode(side+'Hand'))
  const isolated = {value: false}
  const patched = new Set()
  for (const {mesh, material} of reviewSlots) {
    if (patched.has(material)) continue
    patched.add(material)
    const indices = hands.map(bone => mesh.skeleton?.bones.indexOf(bone) ?? -1)
    const previous = material.onBeforeCompile.bind(material)
    material.customProgramCacheKey = () => 'palm-mask-' + material.uuid
    material.onBeforeCompile = (shader, renderer) => {
      previous(shader, renderer)
      shader.uniforms.palmsOnly = isolated
      const weight = indices.map(i => i < 0 ? '0.0' :
        `dot(skinWeight, vec4(equal(skinIndex, vec4(${i}.0))))`)
      const vertex = shader.vertexShader
      const fragment = shader.fragmentShader
      shader.vertexShader = 'varying vec2 palmWeight;\n' +
        vertex.slice(0, vertex.lastIndexOf('}')) + `palmWeight = vec2(${weight.join(',')});\n}`
      shader.fragmentShader = 'uniform bool palmsOnly; varying vec2 palmWeight;\n' +
        fragment.slice(0, fragment.lastIndexOf('}')) + `
          vec2 mask = step(vec2(.58), palmWeight);
          if (palmsOnly && max(mask.x, mask.y) < .5) discard;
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
      return [left, right, leftMask, rightMask, edge, drift]
    })
  }
  return [width, gl.drawingBufferHeight]
}
