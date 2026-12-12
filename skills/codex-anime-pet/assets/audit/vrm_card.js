layout => {
  // The local hatch-pet format has a separate neutral slot. Work Pets
  // reuses the first idle frame and requires the seventh slot to be empty.
  const counts = [layout === 'codex' ? 7 : 6, 8, 8, 4, 5, 8, 6, 6, 6, 8, 8]
  const width = 192, height = 208
  const atlas = document.createElement('canvas')
  atlas.width = 8 * width
  atlas.height = counts.length * height
  const ctx = atlas.getContext('2d')
  ctx.imageSmoothingQuality = 'high'
  const {active, scene, camera, renderer} = reviewPlayer
  const {vrm, relaxedArms} = active
  const node = name => vrm.humanoid.getNormalizedBoneNode(name)
  const source = renderer.domElement
  camera.zoom = 0.80
  camera.updateProjectionMatrix()

  function pose(row, col) {
    vrm.humanoid.resetNormalizedPose()
    const phase = col * Math.PI * 2 / (row === 0 ? 6 : counts[row])
    const swing = Math.sin(phase), sway = Math.cos(phase)
    const head = node('head').rotation
    const spine = node('spine').rotation
    const arms = ['left', 'right']
    arms.forEach((side, i) => {
      if (relaxedArms) {
        node(side + 'UpperArm').quaternion.copy(relaxedArms[i][0])
        node(side + 'LowerArm').quaternion.copy(relaxedArms[i][1])
        // Earlier players only store the two joint rotations.
        node(side + 'Hand').rotation.x = relaxedArms[i][2] ?? 0
      } else {
        // Older releases carry their own immutable player.
        node(side + 'UpperArm').rotation.z = active.upperArmAngles[i]
      }
    })
    let lift = 0
    if (row === 0 && col !== 6) {
      head.z = 0.034 * swing
      spine.x = 0.024 * swing
      lift = 0.9 * swing
    } else if ([1, 2, 7].includes(row)) {
      node('hips').rotation.y = (row === 1 ? 0.62 : row === 2 ? -0.62 : 0) + 0.10 * swing
      spine.x = 0.12
      lift = 5 * swing * swing
      arms.forEach((side, i) => {
        const step = i ? -swing : swing
        node(side + 'UpperLeg').rotation.x = 0.54 * step
        node(side + 'LowerLeg').rotation.x = 0.70 * Math.max(0, i ? sway : -sway)
        node(side + 'UpperArm').rotation.x = -0.52 * step
        node(side + 'LowerArm').rotation.y = (i ? 1 : -1) * 0.42
      })
    } else if (row === 3) {
      node('leftUpperArm').rotation.z += 1.56
      node('leftLowerArm').rotation.z = 0.72 + 0.45 * swing
      head.z = 0.07 + 0.04 * swing
    } else if (row === 4) {
      const jump = Math.sin(Math.PI * col / counts[row])
      lift = 21 * jump
      arms.forEach((side, i) => {
        node(side + 'UpperArm').rotation.z += (i ? -1 : 1) * 1.7 * jump
        node(side + 'LowerLeg').rotation.x = 0.42 * jump
      })
    } else if (row === 5) {
      spine.x = 0.13 * (1 - sway)
      head.x = 0.17
      head.y = 0.16 * Math.sin(phase * 2)
    } else if (row === 6) {
      head.z = 0.10 * swing
      head.y = 0.19 * sway
    } else if (row === 8) {
      head.x = 0.14 + 0.03 * sway
      head.y = 0.21 * swing
      spine.x = 0.07
    } else if (row >= 9) {
      const angle = Math.PI * (row - 9) + phase / 2
      head.x = -0.20 * Math.cos(angle)
      head.y = 0.34 * Math.sin(angle)
    }
    vrm.springBoneManager?.reset()
    vrm.update(0)
    renderer.render(scene, camera)
    return lift
  }

  // Fit a single camera crop to every pose. Feet keep their baseline as the arms move.
  const frames = []
  let left = source.width, right = 0, top = source.height, bottom = 0
  for (const [row, count] of counts.entries()) {
    for (let col = 0; col < count; col++) {
      const lift = pose(row, col)
      const frame = document.createElement('canvas')
      frame.width = source.width
      frame.height = source.height
      const paint = frame.getContext('2d')
      paint.drawImage(source, 0, 0)
      const rgba = paint.getImageData(0, 0, frame.width, frame.height).data
      let visible = false
      for (let i = 3; i < rgba.length; i += 4) {
        if (!rgba[i]) continue
        visible = true
        const x = (i >> 2) % frame.width, y = Math.floor((i >> 2) / frame.width)
        left = Math.min(left, x)
        right = Math.max(right, x + 1)
        top = Math.min(top, y)
        bottom = Math.max(bottom, y + 1)
      }
      if (!visible || !left || !top || right === frame.width || bottom === frame.height) {
        throw Error('Empty or clipped render at ' + row + ',' + col)
      }
      frames.push({row, col, frame, lift})
    }
  }
  const w = right - left, h = bottom - top
  const jump = Math.max(...frames.map(f => f.lift))
  const scale = Math.min((width - 8) / w, (height - jump - 10) / h)
  for (const {row, col, frame, lift} of frames) {
    const x = col * width + (width - w * scale) / 2
    const y = (row + 1) * height - h * scale - 5 - lift
    ctx.drawImage(frame, left, top, w, h, x, y, w * scale, h * scale)
  }
  return atlas.toDataURL('image/png').split(',')[1]
}
