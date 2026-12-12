import { Box3, Matrix4, Mesh, Quaternion, SkinnedMesh, Triangle as ThreeTriangle, Vector3, type Material, type Object3D, type Texture } from 'three'
import { type VRM, type VRMHumanBoneName } from '@pixiv/three-vrm'

const SIDES = ['left', 'right'] as const
const TRUNK = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'leftShoulder', 'rightShoulder'] as const
const BODY_SAMPLE_COUNT = 64
const HAND_WEIGHT = 0.55

type Side = typeof SIDES[number]
type Region = 'head' | 'trunk'
type BoneRole = Region | Side | `${Side}Arm` | 'other'

interface Surface {
  mesh: SkinnedMesh
  indices: number[]
  role: BoneRole[]
  group: Object3D
}

interface Triangle {
  surface: Surface
  vertices: [number, number, number]
  opaque: ((x: number, y: number) => boolean) | null
}

interface HandVertex {
  mesh: SkinnedMesh
  index: number
}

interface ArmChain {
  side: Side
  upper: Object3D
  lower: Object3D
  wrist: Object3D
  fingertip: Object3D | null
  tipVertex: HandVertex | undefined
  samples: HandVertex[]
  triangles: Triangle[]
  previous: [Quaternion, Quaternion, Quaternion] | null
  lastRefinement: Vector3 | null
}

interface BodyRegion {
  role: Region
  sleeve?: Side
  anchor: Object3D
  grid: SpatialGrid<Triangle>
  padding: number
  radius: number
  restBounds: Box3
  closed: Set<Object3D>
  solidGrid: SpatialGrid<Triangle>
}

type BridgeTarget = ({ rotations: number[][] } | { offset: number[] } | { surfaceDepth: number; lateral?: number }) &
  { exact?: boolean; inspect?: boolean; ramp?: number }

type Face = [Vector3, Vector3, Vector3]

class SpatialGrid<T> {
  private readonly cells = new Map<string, T[]>()

  constructor(private readonly size: number) {}

  private keys(bounds: Box3) {
    const keys: string[] = []
    const lo = bounds.min.clone().divideScalar(this.size).floor()
    const hi = bounds.max.clone().divideScalar(this.size).floor()
    for (let z = lo.z; z <= hi.z; z++) {
      for (let y = lo.y; y <= hi.y; y++) {
        for (let x = lo.x; x <= hi.x; x++) keys.push(`${x},${y},${z}`)
      }
    }
    return keys
  }

  insert(bounds: Box3, item: T) {
    for (const key of this.keys(bounds)) {
      let list = this.cells.get(key)
      if (!list) this.cells.set(key, list = [])
      list.push(item)
    }
  }

  around(bounds: Box3) {
    const result = new Set<T>()
    for (const key of this.keys(bounds)) {
      const list = this.cells.get(key)
      if (list) for (const item of list) result.add(item)
    }
    return result
  }
}

function node(vrm: VRM, bone: VRMHumanBoneName) {
  return vrm.humanoid.getNormalizedBoneNode(bone)
}

function getRoles(vrm: VRM) {
  const role = new Map<Object3D, BoneRole>()
  const add = (bone: VRMHumanBoneName, value: BoneRole) => {
    const raw = vrm.humanoid.getRawBoneNode(bone)
    if (raw) role.set(raw, value)
  }
  for (const bone of TRUNK) add(bone, 'trunk')
  add('head', 'head')
  for (const side of SIDES) {
    add(`${side}Hand`, side)
    add(`${side}UpperArm`, `${side}Arm`)
    add(`${side}LowerArm`, `${side}Arm`)
    add(`${side}UpperLeg`, 'other')
  }
  const resolve = (object: Object3D) => {
    for (let candidate: Object3D | null = object; candidate; candidate = candidate.parent) {
      const value = role.get(candidate)
      if (value) return value
    }
    return 'other'
  }
  return resolve
}

function readSurface(mesh: SkinnedMesh, roleForBone: ReturnType<typeof getRoles>): Surface {
  const geometry = mesh.geometry
  const ids = geometry.getAttribute('skinIndex')
  const weights = geometry.getAttribute('skinWeight')
  const skeletonRoles = mesh.skeleton.bones.map(roleForBone)
  const role: BoneRole[] = []
  for (let i = 0; i < ids.count; i++) {
    const counts: Record<BoneRole, number> = { head: 0, trunk: 0, left: 0, right: 0, leftArm: 0, rightArm: 0, other: 0 }
    const joints = [ids.getX(i), ids.getY(i), ids.getZ(i), ids.getW(i)]
    const value = [weights.getX(i), weights.getY(i), weights.getZ(i), weights.getW(i)]
    for (let j = 0; j < joints.length; j++) counts[skeletonRoles[joints[j]]] += value[j]
    role.push((['left', 'right', 'head', 'trunk', 'leftArm', 'rightArm'] as const).find(key => counts[key] >= HAND_WEIGHT) ?? 'other')
  }
  const indices = geometry.index
    ? Array.from({ length: geometry.index.count }, (_, i) => geometry.index!.getX(i))
    : Array.from({ length: role.length }, (_, i) => i)
  const parent = mesh.parent
  const group = parent && parent.parent && parent.children.every(child => child instanceof SkinnedMesh) ? parent : mesh
  return { mesh, indices, role, group }
}

function maskSampler(texture: Texture): ((u: number, v: number) => number) | undefined {
  const image = texture.image as CanvasImageSource & { width?: number; height?: number }
  if (!image?.width || !image.height) return
  const canvas = document.createElement('canvas')
  canvas.width = image.width
  canvas.height = image.height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) return
  try {
    ctx.drawImage(image, 0, 0)
  } catch (error) {
    if (error instanceof TypeError || error instanceof DOMException) return
    throw error
  }
  const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data
  const minU = 0.5 / canvas.width
  const minV = 0.5 / canvas.height
  const sample = (x: number, y: number) => rgba[4 * (y * canvas.width + x) + 3]
  return (u, v) => {
    const x = Math.max(minU, Math.min(1 - minU, u)) * canvas.width - 0.5
    const y = Math.max(minV, Math.min(1 - minV, texture.flipY ? 1 - v : v)) * canvas.height - 0.5
    const ix = Math.floor(x)
    const iy = Math.floor(y)
    const jx = Math.min(ix + 1, canvas.width - 1)
    const jy = Math.min(iy + 1, canvas.height - 1)
    const fx = x - ix
    const fy = y - iy
    const a = sample(ix, iy) * (1 - fx) + sample(jx, iy) * fx
    const b = sample(ix, jy) * (1 - fx) + sample(jx, jy) * fx
    return (a * (1 - fy) + b * fy) / 255
  }
}

function cornerMask(
  surface: Surface, material: Material, vertices: [number, number, number], sampler: ReturnType<typeof maskSampler>,
): Triangle['opaque'] | undefined {
  if (material.transparent) return
  if (!material.alphaTest) return null
  const map = (material as Material & { map?: Texture }).map
  const uv = surface.mesh.geometry.getAttribute(map?.channel ? `uv${map.channel}` : 'uv')
  if (!map || !uv || !sampler) return
  if (map.matrixAutoUpdate) map.updateMatrix()
  const m = map.matrix.elements
  const [a, b, c] = vertices.map(i => {
    const u = uv.getX(i)
    const v = uv.getY(i)
    return [m[0] * u + m[3] * v + m[6], m[1] * u + m[4] * v + m[7]]
  })
  return (x, y) => {
    const u = a[0] + x * (b[0] - a[0]) + y * (c[0] - a[0])
    const v = a[1] + x * (b[1] - a[1]) + y * (c[1] - a[1])
    return sampler(u, v) * material.opacity >= material.alphaTest
  }
}

function anatomy(vrm: VRM) {
  const roles = getRoles(vrm)
  const parts = new Map<Region, Triangle[]>([['head', []], ['trunk', []]])
  const hands: Record<Side, HandVertex[]> = { left: [], right: [] }
  const handFaces: Record<Side, Triangle[]> = { left: [], right: [] }
  const sleeves: Record<Side, Triangle[]> = { left: [], right: [] }
  const complete = new Map<Object3D, { faces: Triangle[]; head: number; trunk: number; leftArm: number; rightArm: number; corners: number; includesHands: boolean }>()
  const samplers = new Map<Texture, ReturnType<typeof maskSampler>>()
  vrm.scene.traverse(object => {
    if (!(object instanceof SkinnedMesh) || !object.geometry.hasAttribute('skinWeight')) return
    const surface = readSurface(object, roles)
    const materials = Array.isArray(object.material) ? object.material : [object.material]
    const groups = Array.isArray(object.material)
      ? object.geometry.groups : [{ start: 0, count: surface.indices.length, materialIndex: 0 }]
    const handIndices = new Set<number>()
    for (const group of groups) {
      const selected = materials[group.materialIndex ?? 0]
      const map = (selected as Material & { map?: Texture }).map
      if (map && selected.alphaTest && !samplers.has(map)) samplers.set(map, maskSampler(map))
      for (let i = group.start; i + 2 < group.start + group.count; i += 3) {
        const vertices: Triangle['vertices'] = [surface.indices[i], surface.indices[i + 1], surface.indices[i + 2]]
        const roles = vertices.map(j => surface.role[j])
        const [a, b, c] = roles
        const opaque = cornerMask(surface, selected, vertices, map && samplers.get(map))
        if (opaque !== undefined) {
          const face = { surface, vertices, opaque }
          if (a === b && b === c && a !== 'other') {
            const target = a === 'head' || a === 'trunk' ? parts.get(a)! :
              a === 'leftArm' ? sleeves.left : a === 'rightArm' ? sleeves.right : handFaces[a]
            target.push(face)
          }
          let mesh = complete.get(surface.group)
          if (!mesh) complete.set(surface.group, mesh = { faces: [], head: 0, trunk: 0, leftArm: 0, rightArm: 0, corners: 0, includesHands: false })
          mesh.faces.push(face)
          mesh.corners += roles.length
          mesh.includesHands ||= roles.includes('left') || roles.includes('right')
          for (const role of roles) if (role === 'head' || role === 'trunk' || role === 'leftArm' || role === 'rightArm') mesh[role]++
        }
        for (const index of vertices) handIndices.add(index)
      }
    }
    for (const index of handIndices) {
      const side = surface.role[index]
      if (side === 'left' || side === 'right') hands[side].push({ mesh: object, index })
    }
  })
  const solids = new Map<Region, Triangle[]>([['head', []], ['trunk', []]])
  for (const mesh of complete.values()) {
    for (const side of SIDES) {
      if (mesh[`${side}Arm`] > mesh.corners * .6) sleeves[side].push(...mesh.faces)
    }
    const role = mesh.head >= mesh.trunk ? 'head' : 'trunk'
    if (!mesh.includesHands && mesh[role] > mesh.corners * .5) solids.get(role)!.push(...mesh.faces)
  }
  for (const side of SIDES) sleeves[side] = [...new Set(sleeves[side])]
  return { parts, hands, handFaces, solids, sleeves }
}

function worldVertex(mesh: Mesh, index: number, target: Vector3 = new Vector3()) {
  return mesh.getVertexPosition(index, target).applyMatrix4(mesh.matrixWorld)
}

function posedVertices() {
  const meshes = new Map<Mesh, Map<number, Vector3>>()
  return (mesh: Mesh, index: number) => {
    let vertices = meshes.get(mesh)
    if (!vertices) meshes.set(mesh, vertices = new Map())
    let point = vertices.get(index)
    if (!point) vertices.set(index, point = worldVertex(mesh, index))
    return point.clone()
  }
}

function closedGroups(triangles: Triangle[]) {
  const groups = new Map<Object3D, Map<string, [number, number]>>()
  const coverage = new Map<Object3D, [number, number]>()
  const vertices = new Map<Mesh, Map<number, string>>()
  const welded = (mesh: Mesh, index: number) => {
    let meshVertices = vertices.get(mesh)
    if (!meshVertices) vertices.set(mesh, meshVertices = new Map())
    let key = meshVertices.get(index)
    if (!key) {
      key = worldVertex(mesh, index).toArray().map(value => Math.round(value * 1e6)).join(',')
      meshVertices.set(index, key)
    }
    return key
  }
  for (const { surface, vertices, opaque } of triangles) {
    const [faces, painted] = coverage.get(surface.group) ?? [0, 0]
    coverage.set(surface.group, [faces + 1, painted + Number(!opaque || opaque(1 / 3, 1 / 3))])
    const keys = vertices.map(index => welded(surface.mesh, index))
    if (new Set(keys).size < 3) continue
    let edges = groups.get(surface.group)
    if (!edges) groups.set(surface.group, edges = new Map())
    for (let i = 0; i < 3; i++) {
      const start = keys[i], end = keys[(i + 1) % 3]
      const forward = start < end
      const edge = forward ? `${start}/${end}` : `${end}/${start}`
      const [count, orientation] = edges.get(edge) ?? [0, 0]
      edges.set(edge, [count + 1, orientation + (forward ? 1 : -1)])
    }
  }
  return new Set([...groups].filter(([group, edges]) => {
    const [faces, painted] = coverage.get(group)!
    return painted / faces >= .97 && edges.size > 0 &&
      [...edges.values()].every(([count, orientation]) => count === 2 && orientation === 0)
  }).map(([group]) => group))
}

function bodyRegions(vrm: VRM, parts: Map<Region, Triangle[]>, solids: Map<Region, Triangle[]>, sleeves: Record<Side, Triangle[]>, height: number) {
  const regions: BodyRegion[] = []
  const sources = [...parts].map(([role,triangles]) => ({ role, triangles, sleeve: undefined as Side | undefined }))
  for (const sleeve of SIDES) sources.push({ role: 'trunk', triangles: sleeves[sleeve], sleeve })
  for (const { role, triangles, sleeve } of sources) {
    const anchor = node(vrm, sleeve ? `${sleeve}LowerArm` : role === 'head' ? 'head' : 'chest') ?? node(vrm, 'spine')
    if (!anchor || triangles.length === 0) continue
    const center = anchor.getWorldPosition(new Vector3())
    const inverse = anchor.matrixWorld.clone().invert()
    const restBounds = new Box3()
    const grid = new SpatialGrid<Triangle>(height * 0.025)
    const solidFaces = sleeve ? [] : solids.get(role)!
    const closed = closedGroups(solidFaces)
    const solidGrid = new SpatialGrid<Triangle>(height * .025)
    let radius = 0
    const seen = new Map<Mesh, Map<number, Vector3>>()
    for (const triangle of new Set([...triangles, ...solidFaces.filter(face => closed.has(face.surface.group))])) {
      const { surface, vertices } = triangle
      let group = seen.get(surface.mesh)
      if (!group) seen.set(surface.mesh, group = new Map())
      const points = vertices.map(index => {
        let point = group.get(index)
        if (!point) {
          point = worldVertex(surface.mesh, index)
          radius = Math.max(radius, point.distanceTo(center))
          group.set(index, point.applyMatrix4(inverse))
          restBounds.expandByPoint(point)
        }
        return point
      })
      const flat = new Box3().setFromPoints(points)
      flat.min.z = flat.max.z = 0
      if (closed.has(surface.group)) solidGrid.insert(flat, triangle)
      grid.insert(flat, triangle)
    }
    if (radius) regions.push({ role, anchor, grid, radius, restBounds, padding: height * 0.045, closed, solidGrid, sleeve })
  }
  return regions
}

function selectHands(vrm: VRM, hands: Record<Side, HandVertex[]>, handFaces: Record<Side, Triangle[]>) {
  const arms: ArmChain[] = []
  for (const side of SIDES) {
    const upper = node(vrm, `${side}UpperArm`)
    const lower = node(vrm, `${side}LowerArm`)
    const wrist = node(vrm, `${side}Hand`)
    if (!upper || !lower || !wrist || hands[side].length === 0) continue
    const unique = new Set<string>()
    const samples = hands[side].filter(({ mesh, index }) => {
      const position = worldVertex(mesh, index)
      const key = [position.x, position.y, position.z].map(v => Math.round(v * 1e5)).join(',')
      if (unique.has(key)) return false
      unique.add(key)
      return true
    })
    const anchor = wrist.getWorldPosition(new Vector3())
    let tipVertex: HandVertex | undefined
    let farthest = 0
    for (const vertex of samples) {
      const distance = worldVertex(vertex.mesh,vertex.index).distanceToSquared(anchor)
      if (distance > farthest) {
        farthest = distance
        tipVertex = vertex
      }
    }
    arms.push({
      side, upper, lower, wrist, fingertip: vrm.humanoid.getRawBoneNode(`${side}MiddleDistal`), tipVertex,
      previous: null, lastRefinement: null, triangles: handFaces[side],
      samples: Array.from({ length: Math.min(samples.length, BODY_SAMPLE_COUNT) },
        (_, i) => samples[Math.floor(i * Math.max(1, samples.length / BODY_SAMPLE_COUNT))]),
    })
  }
  return arms
}

function handCenter(arm: ArmChain) {
  const wrist = arm.wrist.getWorldPosition(new Vector3())
  const tip = arm.fingertip?.getWorldPosition(new Vector3()) ??
    (arm.tipVertex ? worldVertex(arm.tipVertex.mesh,arm.tipVertex.index) : null)
  return tip ? wrist.lerp(tip,.5) : wrist
}

function faceDepth(face: Face, x: number, y: number, opaque: Triangle['opaque']): number | undefined {
  const [a, b, c] = face
  const u = b.x - a.x
  const v = b.y - a.y
  const s = c.x - a.x
  const t = c.y - a.y
  const determinant = u * t - s * v
  if (Math.abs(determinant) < 1e-12) return
  const w = ((x - a.x) * t - (y - a.y) * s) / determinant
  const q = (u * (y - a.y) - v * (x - a.x)) / determinant
  if (w < 0 || q < 0 || w + q > 1 || (opaque && !opaque(w, q))) return
  return a.z + w * (b.z - a.z) + q * (c.z - a.z)
}

interface ContactFace {
  points: Face
  opaque: Triangle['opaque']
  bounds: Box3
  group: Object3D
}

interface ContactRegion {
  role: Region
  distal?: number
  body: SpatialGrid<ContactFace>
  closed: SpatialGrid<ContactFace> | null
  hasBody: boolean
  transform: Matrix4
  offset: Vector3 | null
}

function displacement(region: BodyRegion, points: Vector3[], tolerance: number, reach: number): ContactRegion {
  const transform = region.anchor.matrixWorld.clone().invert()
  const local = points.map(point => point.clone().applyMatrix4(transform))
  const bounds = local.reduce((b, p) => [
    Math.min(b[0], p.x), Math.min(b[1], p.y), Math.max(b[2], p.x), Math.max(b[3], p.y),
  ], [Infinity, Infinity, -Infinity, -Infinity])
  const cached = new Map<SkinnedMesh, Map<number, Vector3>>()
  const toLocal = (mesh: SkinnedMesh, index: number) => {
    let buffer = cached.get(mesh)
    if (!buffer) cached.set(mesh, buffer = new Map())
    let point = buffer.get(index)
    if (!point) buffer.set(index, point = worldVertex(mesh, index).applyMatrix4(transform))
    return point
  }
  const crossings = local.map(() => [] as number[])
  const handBounds = new Box3().setFromPoints(local).expandByScalar(reach)
  const body = new SpatialGrid<ContactFace>(tolerance * 14)
  const closed = region.closed.size ? new SpatialGrid<ContactFace>(tolerance * 20) : null
  let hasBody = false
  const padded = handBounds.clone().expandByScalar(region.padding)
  padded.min.z = padded.max.z = 0
  for (const { surface, vertices, opaque } of region.grid.around(padded)) {
    const a = toLocal(surface.mesh, vertices[0])
    const b = toLocal(surface.mesh, vertices[1])
    const c = toLocal(surface.mesh, vertices[2])
    const minX = Math.min(a.x, b.x, c.x), maxX = Math.max(a.x, b.x, c.x)
    const minY = Math.min(a.y, b.y, c.y), maxY = Math.max(a.y, b.y, c.y)
    if (maxX >= handBounds.min.x && minX <= handBounds.max.x &&
        maxY >= handBounds.min.y && minY <= handBounds.max.y &&
        Math.max(a.z, b.z, c.z) >= handBounds.min.z && Math.min(a.z, b.z, c.z) <= handBounds.max.z) {
      const bounds = new Box3().setFromPoints([a, b, c])
      body.insert(bounds, { points: [a, b, c], opaque, bounds, group: surface.group })
      hasBody = true
    }
    if (maxX < bounds[0] || minX > bounds[2] || maxY < bounds[1] || minY > bounds[3]) continue
    for (let i = 0; i < local.length; i++) {
      const { x, y } = local[i]
      if (x < minX || x > maxX || y < minY || y > maxY) continue
      const z = faceDepth([a, b, c], x, y, opaque)
      if (z !== undefined) crossings[i].push(z)
    }
  }
  if (closed) for (const { surface, vertices, opaque } of region.solidGrid.around(padded)) {
    const [a, b, c] = vertices.map(index => toLocal(surface.mesh, index))
    const bounds = new Box3().setFromPoints([a, b, c]); bounds.min.z = bounds.max.z = 0
    closed.insert(bounds, { points: [a, b, c], opaque, bounds, group: surface.group })
  }
  return { role: region.role, body, closed, hasBody, transform, offset: penetration(region, local, crossings, tolerance) }
}

function penetration(region: BodyRegion, points: Vector3[], crossings: number[][], tolerance: number) {
  const solutions: [number, number][] = []
  for (let i = 0; i < points.length; i++) {
    const ordered = crossings[i].sort((a, b) => a - b)
      .filter((z, j, all) => j === 0 || z - all[j - 1] > tolerance / 3)
    if (ordered.length < 2 || ordered.length % 2 !== 0) continue
    const { z } = points[i]
    for (let j = 0; j < ordered.length; j += 2) {
      const behind = z - ordered[j]
      const ahead = ordered[j + 1] - z
      if (behind > tolerance && ahead > tolerance) solutions.push([behind, ahead])
    }
  }
  if (solutions.length === 0) return null
  const maxBehind = Math.max(...solutions.map(pair => pair[0]))
  const maxAhead = Math.max(...solutions.map(pair => pair[1]))
  const offset = maxAhead < maxBehind ? maxAhead + tolerance : -(maxBehind + tolerance)
  const matrix = region.anchor.matrixWorld
  return new Vector3(0, 0, offset).applyMatrix4(matrix).sub(new Vector3().setFromMatrixPosition(matrix))
}

function crosses(first: ContactFace, second: ContactFace, from: Vector3, direction: Vector3, normal: Vector3) {
  const [a, b, c] = second.points
  const u = direction.subVectors(b, a)
  const v = normal.subVectors(c, a)
  const nx = u.y * v.z - u.z * v.y
  const ny = u.z * v.x - u.x * v.z
  const nz = u.x * v.y - u.y * v.x
  const d00 = u.lengthSq()
  const d01 = u.dot(v)
  const d11 = v.lengthSq()
  const basis = d00 * d11 - d01 * d01
  if (basis < 1e-18) return false
  for (let index = 0; index < 3; index++) {
    const s = first.points[index]
    const e = first.points[(index + 1) % 3]
    const sx = s.x - a.x, sy = s.y - a.y, sz = s.z - a.z
    const ex = e.x - a.x, ey = e.y - a.y, ez = e.z - a.z
    const sd = sx * nx + sy * ny + sz * nz
    const ed = ex * nx + ey * ny + ez * nz
    if (sd * ed >= 0) continue
    const t = sd / (sd - ed)
    if (t <= 1e-4 || t >= 1 - 1e-4) continue
    const p = from.set(sx + t * (ex - sx), sy + t * (ey - sy), sz + t * (ez - sz))
    const d20 = p.dot(u)
    const d21 = p.dot(v)
    const y = (d11 * d20 - d01 * d21) / basis
    const z = (d00 * d21 - d01 * d20) / basis
    if (y <= 1e-4 || z <= 1e-4 || y + z >= 1 - 1e-4) continue
    if (second.opaque && !second.opaque(y, z)) continue
    const x = index === 0 ? t : index === 1 ? 1 - t : 0
    const w = index === 0 ? 0 : index === 1 ? t : 1 - t
    if (!first.opaque || first.opaque(x, w)) return true
  }
  return false
}

function intersections(arm: ArmChain, region: ContactRegion, delta: Vector3, collectNormals = false, world = worldVertex) {
  const offset = delta.clone().applyMatrix4(region.transform)
    .sub(new Vector3().setFromMatrixPosition(region.transform))
  const from = new Vector3(), direction = new Vector3(), normal = new Vector3()
  const vertices = new Map<SkinnedMesh, Map<number, Vector3>>()
  const contactVertex = (mesh: SkinnedMesh, index: number) => {
    let cached = vertices.get(mesh)
    if (!cached) vertices.set(mesh, cached = new Map())
    let p = cached.get(index)
    if (!p) cached.set(index, p = world(mesh, index).applyMatrix4(region.transform).add(offset))
    return p
  }
  const byGroup = new Map<Object3D, number>()
  const wrist = region.distal ? arm.wrist.getWorldPosition(new Vector3()).add(delta).applyMatrix4(region.transform) : null
  const cutoff = region.distal ? region.distal ** 2 : 0
  const normals: { axis: Vector3; count: number }[] = []
  const touched = new Set<ContactFace>()
  let total = 0
  for (const { surface, vertices: indices, opaque } of arm.triangles) {
    const points = indices.map(index => contactVertex(surface.mesh, index)) as Face
    if (wrist && points.some(point => point.distanceToSquared(wrist) < cutoff)) continue
    const face = { points, opaque, bounds: new Box3().setFromPoints(points), group: surface.group }
    for (const target of region.body.around(face.bounds)) {
      if (!face.bounds.intersectsBox(target.bounds)) continue
      if (crosses(face, target, from, direction, normal) || crosses(target, face, from, direction, normal)) {
        total++
        byGroup.set(target.group, (byGroup.get(target.group) ?? 0) + 1)
        if (collectNormals && !touched.has(target)) {
          touched.add(target)
          const [a, b, c] = target.points
          const axis = b.clone().sub(a).cross(c.clone().sub(a)).normalize()
          const match = normals.find(entry => entry.axis.dot(axis) > 0.90)
          if (match) match.count++
          else normals.push({ axis, count: 1 })
        }
      }
    }
  }
  normals.sort((a, b) => b.count - a.count)
  return { total, byGroup, normals }
}

type ContactCount = ReturnType<typeof intersections>

function noNewCrossings(current: ContactCount[], previous: ContactCount[], contained: Set<Object3D>[] = []) {
  return current.every(({ byGroup }, index) => [...byGroup].every(([group, count]) =>
    contained[index]?.has(group) || count <= (previous[index].byGroup.get(group) ?? 0)))
}

interface ContactTrial {
  offset: Vector3
  score: number
}

function trialOffsets(arm: ArmChain, regions: ContactRegion[], starting: ContactCount[], reach: number, solids: ReturnType<typeof solidDepth>[]) {
  const offsets: Vector3[] = []
  const wrist = arm.wrist.getWorldPosition(new Vector3())
  const directions: Vector3[] = []
  for (const [index, region] of regions.entries()) {
    const solid = solids[index]
    if (starting[index].total === 0 && solid.groups.size === 0) continue
    if (region.offset) offsets.push(region.offset.clone().clampLength(0, reach))
    if (solid.exit) {
      const depth = solid.exit.length()
      const normal = solid.exit.clone().normalize()
      offsets.push(normal.clone().multiplyScalar(Math.min(reach, depth + .002)))
      directions.push(normal)
    }
    const frame = region.transform.clone().invert()
    const forward = new Vector3(0, 0, 1).transformDirection(frame)
    const side = Math.sign(wrist.clone().applyMatrix4(region.transform).x) || 1
    const outward = new Vector3(side, 0, 0).transformDirection(frame)
    const up = new Vector3(0, 1, 0).transformDirection(frame)
    directions.push(forward, forward.clone().negate(), outward, up, up.clone().negate())
  }
  for (const fraction of [0.045, 0.10, 0.22, 0.40, 0.65, 1]) {
    for (const direction of directions) offsets.push(direction.clone().multiplyScalar(reach * fraction))
  }
  const unique = new Set<string>()
  return offsets.sort((a, b) => a.lengthSq() - b.lengthSq()).filter(offset => {
    const key = offset.toArray().map(value => Math.round(value * 3000)).join(',')
    if (unique.has(key)) return false
    unique.add(key)
    return true
  })
}

function surfaceOffsets(arm: ArmChain, regions: ContactRegion[], starting: ContactCount[], reach: number) {
  const directions: Vector3[] = []
  const armDirection = arm.wrist.getWorldPosition(new Vector3()).sub(arm.lower.getWorldPosition(new Vector3())).normalize()
  for (const [index, region] of regions.entries()) {
    const frame = region.transform.clone().invert()
    for (const { axis } of starting[index].normals.slice(0, 2)) {
      const normal = axis.clone().transformDirection(frame)
      const tangent = armDirection.clone().addScaledVector(normal, -armDirection.dot(normal)).normalize()
      const crossTangent = normal.clone().cross(tangent).normalize()
      directions.push(normal, normal.clone().negate(), tangent, tangent.clone().negate(),
        crossTangent, crossTangent.clone().negate(),
        normal.clone().addScaledVector(tangent, .6).normalize(), normal.clone().addScaledVector(tangent, -.6).normalize(),
        normal.clone().addScaledVector(crossTangent, .6).normalize(), normal.clone().addScaledVector(crossTangent, -.6).normalize())
    }
  }
  const axes: Vector3[] = []
  for (const direction of directions) {
    if (direction.lengthSq() > .99 && axes.every(other => other.dot(direction) < .91)) axes.push(direction)
  }
  const offsets = [0.08, .18, .33, .52, .76, 1].flatMap(fraction =>
    axes.slice(0, 12).map(direction => direction.clone().multiplyScalar(reach * fraction)))
  if (arm.lastRefinement) offsets.push(arm.lastRefinement.clone().clampLength(0, reach))
  return offsets.sort((a, b) => a.lengthSq() - b.lengthSq())
}

function improvements(arm: ArmChain, regions: ContactRegion[], reach: number, refine = false) {
  const zero = new Vector3()
  const world = posedVertices()
  const starting = regions.map(region => intersections(arm, region, zero, refine, world))
  const solids = regions.map(region => solidDepth(arm, region, zero, world))
  const inside = Math.max(0, ...solids.map(result => result.depth))
  const contained = solids.map(result => result.groups)
  const initial = starting.reduce((sum, { total }) => sum + total, 0)
  if (initial === 0 && inside === 0) return { starting, trials: [], inside, contained }
  const trials: ContactTrial[] = []
  const offsets = refine && inside === 0 ? surfaceOffsets(arm, regions, starting, reach) :
    trialOffsets(arm, regions, starting, reach, solids)
  for (const offset of offsets) {
    const counts = regions.map(region => intersections(arm, region, offset, false, world))
    if (!noNewCrossings(counts, starting, contained)) continue
    const total = counts.reduce((sum, count) => sum + count.total, 0)
    if (inside === 0 && total >= initial) continue
    const depth = deepestContact(arm, regions, offset, world)
    if (depth > inside + 0.00025 || (inside > 0.001 && depth >= inside)) continue
    const score = inside > 0.001 ? depth / inside + .2 * total / Math.max(1, initial, total) : total
    trials.push({ offset, score })
    // Try nearby alternatives too: reaching the predicted target with a
    // two-bone arm can slightly change the actual skinned surface.
    if (trials.filter(trial => trial.score === 0).length >= 3) break
  }
  const displacement = (trial: ContactTrial) => trial.offset.lengthSq() +
    (refine && arm.lastRefinement ? .3 * trial.offset.distanceToSquared(arm.lastRefinement) : 0)
  trials.sort((a, b) => a.score - b.score || displacement(a) - displacement(b))
  return { starting, trials: trials.slice(0, 3), inside, contained }
}

function rotateWorld(object: Object3D, from: Vector3, toward: Vector3) {
  const delta = new Quaternion().setFromUnitVectors(from.normalize(), toward.normalize())
  const orientation = object.getWorldQuaternion(new Quaternion()).premultiply(delta)
  if (object.parent) orientation.premultiply(object.parent.getWorldQuaternion(new Quaternion()).invert())
  object.quaternion.copy(orientation)
  object.updateWorldMatrix(false, true)
}

function solve(arm: ArmChain, offset: Vector3) {
  const shoulder = arm.upper.getWorldPosition(new Vector3())
  const elbow = arm.lower.getWorldPosition(new Vector3())
  const wrist = arm.wrist.getWorldPosition(new Vector3())
  const wristOrientation = arm.wrist.getWorldQuaternion(new Quaternion())
  const upperLength = shoulder.distanceTo(elbow), lowerLength = elbow.distanceTo(wrist)
  if (upperLength < 1e-6 || lowerLength < 1e-6) return
  const requested = wrist.clone().add(offset).sub(shoulder)
  const distance = Math.min(upperLength + lowerLength - 1e-6,
    Math.max(Math.abs(upperLength - lowerLength) + 1e-6, requested.length()))
  const axis = requested.normalize()
  const bend = elbow.clone().sub(shoulder)
  bend.addScaledVector(axis, -bend.dot(axis))
  if (bend.lengthSq() < 1e-12) return
  const projected = (upperLength ** 2 - lowerLength ** 2 + distance ** 2) / (2 * distance)
  const height = Math.sqrt(Math.max(0, upperLength ** 2 - projected ** 2))
  const target = shoulder.clone().addScaledVector(axis, distance)
  const joint = shoulder.clone().addScaledVector(axis, projected).addScaledVector(bend.normalize(), height)
  arm.previous = [arm.upper.quaternion.clone(), arm.lower.quaternion.clone(), arm.wrist.quaternion.clone()]
  rotateWorld(arm.upper, elbow.sub(shoulder), joint.clone().sub(shoulder))
  rotateWorld(arm.lower, arm.wrist.getWorldPosition(new Vector3()).sub(joint), target.sub(joint))
  if (arm.wrist.parent) wristOrientation.premultiply(arm.wrist.parent.getWorldQuaternion(new Quaternion()).invert())
  arm.wrist.quaternion.copy(wristOrientation)
}

function restore(arm: ArmChain) {
  if (!arm.previous) return
  arm.upper.quaternion.copy(arm.previous[0])
  arm.lower.quaternion.copy(arm.previous[1])
  arm.wrist.quaternion.copy(arm.previous[2])
  arm.previous = null
}

function contactRegions(arm: ArmChain, regions: BodyRegion[], tolerance: number, reach: number, height: number) {
  const wrist = arm.wrist.getWorldPosition(new Vector3())
  const samples = arm.samples.map(({ mesh, index }) => worldVertex(mesh, index))
  const radius = Math.max(...samples.map(point => point.distanceTo(wrist)))
  const contacts: ContactRegion[] = []
  for (const region of regions) {
    if (region.sleeve && region.sleeve !== arm.side) continue
    const center = region.anchor.getWorldPosition(new Vector3())
    if (center.distanceTo(wrist) > region.radius * 1.15 + radius) continue
    const localWrist = wrist.clone().applyMatrix4(region.anchor.matrixWorld.clone().invert())
    if (region.restBounds.distanceToPoint(localWrist) > radius + reach + height * .02) continue
    const contact = displacement(region, samples, tolerance, reach)
    if (region.sleeve) contact.distal = Math.max(.011*height, .30*radius)
    if (contact.hasBody || contact.closed) contacts.push(contact)
  }
  return contacts
}

function groupCrossings(arm: ArmChain, contacts: ContactRegion[]) {
  const counts = new Map<Object3D, number>()
  let trunk = 0
  for (const contact of contacts) {
    const { byGroup, total } = intersections(arm, contact, new Vector3())
    if (contact.role === 'trunk' && !contact.distal) trunk += total
    for (const [group, value] of byGroup) counts.set(group, (counts.get(group) ?? 0) + value)
  }
  return { counts, trunk }
}

function nearestSurface(arm: ArmChain, contacts: ContactRegion[], reach: number) {
  const triangle = new ThreeTriangle(), closest = new Vector3(), barycentric = new Vector3()
  const bounds = new Box3()
  const points = arm.samples.map(({ mesh, index }) => worldVertex(mesh, index))
  let best = reach ** 2
  for (const contact of contacts) {
    for (const world of points) {
      const point = world.clone().applyMatrix4(contact.transform)
      bounds.min.copy(point).addScalar(-Math.sqrt(best))
      bounds.max.copy(point).addScalar(Math.sqrt(best))
      for (const face of contact.body.around(bounds)) {
        triangle.set(...face.points).closestPointToPoint(point, closest)
        const distance = point.distanceToSquared(closest)
        if (distance >= best) continue
        const uv = triangle.getBarycoord(closest, barycentric)
        if (!uv || (face.opaque && !face.opaque(uv.y, uv.z))) continue
        best = distance
      }
    }
  }
  return Math.sqrt(best)
}

function solidDepth(arm: ArmChain, contact: ContactRegion, shift: Vector3, world = worldVertex) {
  const { closed, transform } = contact
  const containing = new Set<Object3D>()
  const groupDepths = new Map<Object3D, number>()
  if (!closed) return { depth: 0, groups: containing, groupDepths, exit: null }
  const bounds = new Box3(), triangle = new ThreeTriangle(), nearest = new Vector3(), barycentric = new Vector3()
  let deepest = 0
  let exit: Vector3 | null = null
  for (const { mesh, index } of arm.samples) {
    const point = world(mesh, index).add(shift).applyMatrix4(transform)
    const x = point.x + 0.00000013, y = point.y + 0.00000019
    bounds.min.set(x, y, 0); bounds.max.copy(bounds.min)
    const groups = new Map<Object3D, { winding: number; distance: number }>()
    for (const face of closed.around(bounds)) {
      const z = faceDepth(face.points, x, y, null)
      if (z === undefined) continue
      const [a, b, c] = face.points
      const normalZ = (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x)
      let state = groups.get(face.group)
      if (!state) groups.set(face.group, state = { winding: 0, distance: Infinity })
      if (z > point.z) state.winding += Math.sign(normalZ)
      state.distance = Math.min(state.distance, Math.abs(z-point.z))
    }
    for (const [group, state] of groups) {
      if (!state.winding) continue
      if (state.distance <= (groupDepths.get(group) ?? 0)) continue
      const radius = state.distance + 0.000001
      bounds.min.set(point.x-radius, point.y-radius, 0)
      bounds.max.set(point.x+radius, point.y+radius, 0)
      let best = radius * radius
      let surface: Vector3 | null = null
      let painted = false
      for (const { group: owner, points, opaque } of closed.around(bounds)) {
        if (owner !== group) continue
        triangle.set(...points).closestPointToPoint(point, nearest)
        const distance = point.distanceToSquared(nearest)
        if (distance < best) {
          best = distance
          if (surface) surface.copy(nearest)
          else surface = nearest.clone()
          const uv = triangle.getBarycoord(nearest, barycentric)
          painted = !opaque || Boolean(uv && opaque(uv.y, uv.z))
        }
      }
      if (surface && painted) {
        containing.add(group)
        const distance = Math.sqrt(best)
        groupDepths.set(group, Math.max(distance, groupDepths.get(group) ?? 0))
        if (distance > deepest) {
          deepest = distance
          exit = surface.sub(point).transformDirection(transform.clone().invert()).multiplyScalar(deepest)
        }
      }
    }
  }
  return { depth: deepest, groups: containing, groupDepths, exit }
}

function deepestContact(arm: ArmChain, contacts: ContactRegion[], shift = new Vector3(), world = worldVertex) {
  return Math.max(0, ...contacts.map(contact => solidDepth(arm, contact, shift, world).depth))
}

function updateSkeleton(vrm: VRM) {
  vrm.humanoid.update()
  vrm.scene.updateMatrixWorld(true)
}

function reachContact(vrm: VRM, arm: ArmChain, contacts: ContactRegion[], reach: number, refine = false) {
  const proposed = improvements(arm, contacts, reach, refine)
  if (proposed.starting.every(count => count.total === 0) && proposed.inside === 0) return false
  for (const trial of proposed.trials) {
    solve(arm, trial.offset)
    updateSkeleton(vrm)
    const zero = new Vector3()
    const counts = contacts.map(contact => intersections(arm, contact, zero))
    const depth = deepestContact(arm, contacts)
    const improved = proposed.inside > .001 ? depth < proposed.inside - .00025 :
      depth <= proposed.inside + .00025 && counts.some((count, index) => count.total < proposed.starting[index].total)
    if (noNewCrossings(counts, proposed.starting, proposed.contained) && improved) {
      if (refine) arm.lastRefinement = trial.offset.clone()
      return depth > .001 || counts.some(count => count.total > 0)
    }
    restore(arm)
    updateSkeleton(vrm)
  }
  return null
}

function turnAwayFromCuff(vrm: VRM, arm: ArmChain, contacts: ContactRegion[]) {
  if (!contacts.some(contact => contact.distal)) return null
  const zero = new Vector3()
  const original = contacts.map(contact => intersections(arm, contact, zero))
  const cuffTotal = (counts: ReturnType<typeof intersections>[]) => counts.reduce((sum,count,i) =>
    sum + (contacts[i].distal ? count.total : 0), 0)
  const start = cuffTotal(original)
  if (start === 0) return null
  const startingDepth = deepestContact(arm, contacts)
  const before = arm.wrist.quaternion.clone()
  let best = before.clone(), lowest = start
  const axis = new Vector3()
  for (const angle of [6,10,14,18]) {
    for (const dimension of ['x','y','z'] as const) {
      for (const sign of [-1,1]) {
        axis.set(0,0,0)[dimension] = sign
        arm.wrist.quaternion.copy(before).multiply(new Quaternion().setFromAxisAngle(axis,angle*Math.PI/180))
        updateSkeleton(vrm)
        const counts = contacts.map(contact => intersections(arm, contact, zero))
        const remaining = cuffTotal(counts)
        if (remaining>=lowest || !noNewCrossings(counts,original) || deepestContact(arm,contacts)>startingDepth+.00025) continue
        lowest = remaining
        best = arm.wrist.quaternion.clone()
        if (lowest===0) break
      }
      if (lowest===0) break
    }
    if (lowest===0) break
  }
  arm.wrist.quaternion.copy(best)
  updateSkeleton(vrm)
  return lowest<start ? [arm.upper.quaternion.clone(),arm.lower.quaternion.clone(),before] as const : null
}

export function createHandContact(vrm: VRM, height: number) {
  vrm.scene.updateMatrixWorld(true)
  const { parts, hands, handFaces, solids, sleeves } = anatomy(vrm)
  const regions = bodyRegions(vrm, parts, solids, sleeves, height)
  const arms = selectHands(vrm, hands, handFaces)
  const tolerance = height * 0.001
  if (regions.length === 0 || arms.length === 0) return null
  const bridges = (side: Side, inputs: BridgeTarget[]) => {
    const arm = arms.find(entry => entry.side === side)
    if (!arm || !inputs.length) return []
    updateSkeleton(vrm)
    const joints = [arm.upper, arm.lower, arm.wrist]
    const original = joints.map(bone => bone.quaternion.clone().normalize())
    const wrist = arm.wrist.getWorldPosition(new Vector3())
    const palm = handCenter(arm)
    const reach = height * .065
    const sourceContacts = contactRegions(arm, regions, tolerance, reach, height)
    const { counts: source, trunk: sourceTrunk } = groupCrossings(arm, sourceContacts)
    const total = [...source.values()].reduce((sum, value) => sum + value, 0)
    const sourceSolids = sourceContacts.map(contact => solidDepth(arm, contact, new Vector3()))
    const sourceDepth = Math.max(0, ...sourceSolids.map(solid => solid.depth))
    const sourceInside = new Set(sourceSolids.flatMap(solid => [...solid.groups]))
    const sourceGroupDepth = new Map(sourceSolids.flatMap(solid => [...solid.groupDepths]))
    let sourceGap: number | undefined
    return inputs.map(target => {
      const next = 'rotations' in target ? target.rotations.map(rotation => new Quaternion().fromArray(rotation).normalize()) : null
      let offset: Vector3 | null = null
      if ('offset' in target) offset = new Vector3().fromArray(target.offset)
      if ('surfaceDepth' in target) {
        if (target.lateral && !sourceTrunk) return []
        const anchors = regions.filter(region => !region.sleeve && (!sourceTrunk || region.role === 'trunk')).map(region => {
          const local = wrist.clone().applyMatrix4(region.anchor.matrixWorld.clone().invert())
          return { region, distance: region.restBounds.distanceToPoint(local) }
        }).sort((a, b) => a.distance - b.distance)
        if (!anchors.length || anchors[0].distance > reach) return []
        const depth = Math.min(Math.abs(target.surfaceDepth), reach) * Math.sign(target.surfaceDepth)
        offset = new Vector3(target.lateral ?? 0, 0, 1).transformDirection(anchors[0].region.anchor.matrixWorld).multiplyScalar(depth)
      }
      const accepted = []
      const amounts = 'exact' in target && target.exact ? [1] : [.15, .3, .5, .7, .88, 1]
      if ('ramp' in target && target.ramp && amounts.every(value => Math.abs(value-target.ramp!) > .025)) {
        amounts.push(target.ramp)
      }
      for (const amount of amounts) {
        if (next) {
          joints.forEach((node, index) => node.quaternion.slerpQuaternions(original[index], next[index], amount))
        } else if (offset) {
          joints.forEach((node, index) => node.quaternion.copy(original[index]))
          updateSkeleton(vrm)
          solve(arm, offset.clone().multiplyScalar(amount))
          if (!arm.previous) continue
          arm.previous = null
        }
        updateSkeleton(vrm)
        const actualOffset = arm.wrist.getWorldPosition(new Vector3()).sub(wrist)
        const palmOffset = handCenter(arm).sub(palm)
        const posedContacts = contactRegions(arm, regions, tolerance, reach, height)
        const { counts: crossed, trunk } = groupCrossings(arm, posedContacts)
        const posedSolids = posedContacts.map(contact => solidDepth(arm, contact, new Vector3()))
        const depth = Math.max(0, ...posedSolids.map(solid => solid.depth))
        const newCrossings = [...crossed].filter(([group, count]) => !sourceInside.has(group) && count > (source.get(group) ?? 0))
        const newDepth = posedSolids.flatMap(solid => [...solid.groupDepths]
          .filter(([group, value]) => value > (sourceGroupDepth.get(group) ?? 0) + tolerance / 4).map(([group]) => group.name))
        let constraint = newDepth.length ? 'greater inward depth' :
          newCrossings.length ? 'new surface crossing' : null
        if (!constraint && total === 0 && sourceDepth <= tolerance && actualOffset.length() > .005 * height) {
          if (actualOffset.length() > .055 * height) constraint = 'offset before contact'
          if (!constraint && sourceGap === undefined) {
            const posed = joints.map(node => node.quaternion.clone())
            joints.forEach((bone, index) => bone.quaternion.copy(original[index]))
            updateSkeleton(vrm)
            sourceGap = nearestSurface(arm, sourceContacts, .035 * height)
            joints.forEach((bone, index) => bone.quaternion.copy(posed[index]))
            updateSkeleton(vrm)
          }
          if (sourceGap !== undefined && sourceGap < .015 * height &&
              nearestSurface(arm, posedContacts, .042 * height) > sourceGap + .005 * height) constraint = 'lost surface proximity'
        }
        if (constraint && !target.inspect) continue
        const result = [...crossed.values()].reduce((sum, value) => sum + value, 0)
        const crossingBenefit = total ? (total - result) / total : 0
        const depthBenefit = sourceDepth > tolerance ? (sourceDepth - depth) / sourceDepth : 0
        const severity = Math.max(1, sourceDepth / (.014 * height))
        const trunkBenefit = sourceTrunk ? Math.max(0, (sourceTrunk - trunk) / sourceTrunk) : 0
        const clearance = sourceDepth > tolerance ? .8 * severity * depthBenefit + .2 * crossingBenefit : crossingBenefit
        const improvement = clearance + .45 * trunkBenefit
        accepted.push({ amount, offset: actualOffset.toArray(), palmOffset: palmOffset.toArray(), improvement, depth, sourceDepth,
          crossings: result, sourceCrossings: total, trunk, sourceTrunk, constraint,
          crossingGroups: target.inspect ? newCrossings.map(([group, count]) => ({name:group.name, count})) : undefined,
          sourceGroups: target.inspect ? [...new Set([...source.keys(), ...sourceInside])].map(group => group.name) : undefined,
          growthGroups: target.inspect ? newDepth : undefined,
          rotations: joints.map(node => node.quaternion.toArray()) })
      }
      joints.forEach((bone, index) => bone.quaternion.copy(original[index]))
      updateSkeleton(vrm)
      return accepted
    })
  }
  return {
    closedGroups: regions.flatMap(region => [...region.closed].map(group => group.name)),
    inspectTransition(apply: () => void) {
      const inspect = (arm: ArmChain) => {
        const contacts = contactRegions(arm,regions,tolerance,height*.065,height)
        const { counts } = groupCrossings(arm,contacts)
        const depths = new Map<Object3D,number>()
        for (const contact of contacts) {
          for (const [group,depth] of solidDepth(arm,contact,new Vector3()).groupDepths) {
            depths.set(group,Math.max(depth,depths.get(group) ?? 0))
          }
        }
        return {counts,depths}
      }
      updateSkeleton(vrm)
      const before = arms.map(inspect)
      apply()
      updateSkeleton(vrm)
      return arms.flatMap((arm,i) => {
        const prior = before[i]
        const after = inspect(arm)
        const hits = new Set([...after.counts.keys(),...after.depths.keys()])
        return [...hits].flatMap(group => {
          const sourceDepth = prior.depths.get(group) ?? 0
          const depth = after.depths.get(group) ?? 0
          const sourcePairs = prior.counts.get(group) ?? 0
          const pairs = after.counts.get(group) ?? 0
          if (depth <= sourceDepth+tolerance/4 && pairs <= sourcePairs) return []
          return [{side:arm.side,group:group.name,sourceDepth,depth,sourcePairs,pairs}]
        })
      })
    },
    palm(side: Side) {
      const arm = arms.find(entry => entry.side === side)
      return arm ? handCenter(arm).toArray() : null
    },
    depth(side: Side) {
      const arm = arms.find(entry => entry.side === side)
      if (!arm) return 0
      updateSkeleton(vrm)
      return deepestContact(arm, contactRegions(arm, regions, tolerance, height * .075, height))
    },
    distalContact(side: Side) {
      const arm = arms.find(entry => entry.side === side)
      if (!arm) return []
      updateSkeleton(vrm)
      const contacts = contactRegions(arm,regions,tolerance,height*.02,height).filter(contact => contact.distal)
      return contacts.flatMap(contact => [...intersections(arm,contact,new Vector3()).byGroup]
        .map(([surface,count]) => ({ surface:surface.name, count })))
    },
    restore() {
      for (const arm of arms) restore(arm)
    },
    bridges,
    bridge(side: Side, input: number[][] | BridgeTarget) {
      const target = Array.isArray(input) ? { rotations: input } : input
      return bridges(side, [target])[0] ?? []
    },
    apply() {
      updateSkeleton(vrm)
      for (const arm of arms) {
        const initialWrist = arm.wrist.getWorldPosition(new Vector3())
        const elbow = arm.lower.getWorldPosition(new Vector3())
        const limit = Math.min(height * .033, elbow.distanceTo(initialWrist) * .30)
        const contacts = contactRegions(arm, regions, tolerance, limit, height).filter(contact => !contact.distal)
        let residual = reachContact(vrm, arm, contacts, limit)
        let original = arm.previous
        if (residual && original) {
          arm.previous = null
          const remaining = limit - arm.wrist.getWorldPosition(new Vector3()).distanceTo(initialWrist)
          if (remaining > tolerance * 2) {
            residual = reachContact(vrm, arm, contactRegions(arm, regions, tolerance, remaining, height)
              .filter(contact => !contact.distal), remaining) ?? residual
          }
        }

        if (residual !== false) {
          arm.previous = null
          const extraLimit = Math.min(height * .065, elbow.distanceTo(initialWrist) * .55)
          const remaining = extraLimit - arm.wrist.getWorldPosition(new Vector3()).distanceTo(initialWrist)
          if (remaining > tolerance * 2) {
            const fallback = contactRegions(arm, regions, tolerance, remaining, height).filter(contact => !contact.distal)
            if (fallback.length) reachContact(vrm, arm, fallback, remaining, true)
          }
          if (!arm.previous) arm.lastRefinement = null
          original ??= arm.previous
        } else {
          arm.lastRefinement = null
        }
        const cuff = turnAwayFromCuff(vrm,arm,contactRegions(arm,regions,tolerance,height*.02,height))
        arm.previous = original ?? (cuff ? [...cuff] : null)
      }
    },
  }
}
