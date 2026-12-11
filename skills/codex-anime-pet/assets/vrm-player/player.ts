import {
  AnimationMixer, Box3, DirectionalLight, HemisphereLight, LoopOnce, MathUtils,
  OrthographicCamera, Quaternion, Scene, Vector3, WebGLRenderer,
} from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { type VRM, type VRMHumanBoneName, VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm'
import { createVRMAnimationClip, VRMAnimationLoaderPlugin, VRMLookAtQuaternionProxy } from '@pixiv/three-vrm-animation'
import type { AnimationAction } from 'three'
import { type FetchResource, type PetManifest, loadAsset } from './manifest'

type PlayerStatus = 'loading' | 'idle' | 'playing' | 'error'

export interface PlayerSnapshot {
  revision: string
  outfitId: string | null
  modelSha256: string | null
  actionId: string | null
  motionSha256: string | null
  sourceMotionSha256: string | null
  time: number
  duration: number
  status: PlayerStatus
  lastCompletedActionId: string | null
  lastCompletedTime: number | null
  lastCompletedMotionSha256: string | null
}

interface ActiveModel {
  vrm: VRM
  mixer: AnimationMixer
  bounds: Box3
  upperArmAngles: [number, number]
}

const FRAME_MARGIN = 1.25
const T_POSE_TILT = Math.sin(MathUtils.degToRad(15))
const UP = new Vector3(0, 1, 0)
const FORWARD = new Vector3(0, 0, 1)
const ARMS = [
  ['leftUpperArm', 'leftLowerArm'],
  ['rightUpperArm', 'rightLowerArm'],
] as const

function idleArmAngle(vrm: VRM, arm: typeof ARMS[number]): number {
  const upper = vrm.humanoid.getNormalizedBoneNode(arm[0])
  const lower = vrm.humanoid.getNormalizedBoneNode(arm[1])
  if (!upper || !lower) return 0
  const towardElbow = lower.getWorldPosition(new Vector3()).sub(upper.getWorldPosition(new Vector3()))
  if (Math.abs(towardElbow.y) > towardElbow.length() * T_POSE_TILT) return 0
  const angle = Math.atan2(towardElbow.y, towardElbow.x)
  if (Math.abs(towardElbow.z) >= Math.abs(towardElbow.x)) return 0
  const side = Math.sign(towardElbow.x)
  const target = side > 0 ? -Math.PI * 0.36 : -Math.PI * 0.64
  return Math.atan2(Math.sin(target - angle), Math.cos(target - angle))
}

function applyIdle(model: ActiveModel, time: number): void {
  const { vrm, upperArmAngles } = model
  const setPose = (bone: VRMHumanBoneName, axis: Vector3, radians: number) => {
    vrm.humanoid.getNormalizedBoneNode(bone)?.quaternion.setFromAxisAngle(axis, radians)
  }
  setPose(ARMS[0][0], FORWARD, upperArmAngles[0])
  setPose(ARMS[1][0], FORWARD, upperArmAngles[1])
  setPose('spine', new Vector3(1, 0, 0), Math.sin(time * 2) * 0.012)
  const blink = Math.max(0, 1 - Math.abs(time % 4.8 - 4.5) / 0.10)
  vrm.expressionManager?.setValue('blink', blink)
}

export class PetPlayer {
  private readonly renderer = new WebGLRenderer({ alpha: true, antialias: true })
  private readonly scene = new Scene()
  private readonly camera = new OrthographicCamera()
  private readonly loader = new GLTFLoader()
    .register(parser => new VRMLoaderPlugin(parser))
    .register(parser => new VRMAnimationLoaderPlugin(parser))
  private readonly observer: ResizeObserver
  private readonly state: PlayerSnapshot
  private readonly viewTarget = new Vector3()
  private active: ActiveModel | null = null
  private action: AnimationAction | null = null
  private queue: Promise<void> = Promise.resolve()
  private previousTime: number | null = null
  private idleTime = 0
  private yaw = 0
  private disposed = false

  constructor(
    private readonly container: HTMLElement,
    private readonly manifest: PetManifest,
    private readonly fetchResource: FetchResource,
    private readonly fixedClock: boolean,
  ) {
    this.state = {
      revision: manifest.revision, outfitId: null, modelSha256: null, actionId: null,
      motionSha256: null, sourceMotionSha256: null, time: 0, duration: 0, status: 'loading',
      lastCompletedActionId: null, lastCompletedTime: null, lastCompletedMotionSha256: null,
    }
    this.renderer.setClearColor(0x000000, 0)
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.domElement.style.cssText = 'display:block;width:100%;height:100%'
    container.append(this.renderer.domElement)
    const key = new DirectionalLight(0xffffff, 2.5)
    key.position.set(1, 2, 4)
    this.scene.add(key, new HemisphereLight(0xffffff, 0xabb1c3, 0.8))
    this.observer = new ResizeObserver(() => this.resize())
    this.observer.observe(container)
    this.resize()
    if (!fixedClock) this.renderer.setAnimationLoop(time => {
      const delta = this.previousTime === null ? 0 : (time - this.previousTime) / 1000
      this.previousTime = document.hidden ? null : time
      if (!document.hidden) this.render(delta)
    })
  }

  snapshot(): PlayerSnapshot {
    return { ...this.state }
  }

  private announce(): void {
    this.container.dispatchEvent(new CustomEvent('petplayerstate', { detail: this.snapshot(), bubbles: true }))
  }

  private enqueue(operation: () => void | Promise<void>): Promise<void> {
    const run = () => {
      if (this.disposed) throw new Error('The player has been disposed')
      return operation()
    }
    this.queue = this.queue.then(run, run)
    return this.queue
  }

  setOutfit(id: string): Promise<void> {
    return this.enqueue(async () => {
      const outfit = this.manifest.outfits.get(id)
      if (!outfit) throw new Error(`Unknown outfit: ${id}`)
      if (id === this.state.outfitId) {
        this.enterIdle()
        return
      }
      const { bytes, sha256 } = await loadAsset(outfit.model, this.fetchResource)
      const gltf = await this.loader.parseAsync(bytes, new URL('.', outfit.model.url).href)
      const vrm = gltf.userData.vrm as VRM | undefined
      if (!vrm || this.disposed) {
        VRMUtils.deepDispose(gltf.scene)
        throw new Error(vrm ? 'The player has been disposed' : `Resource does not contain a VRM: ${id}`)
      }

      VRMUtils.rotateVRM0(vrm)
      vrm.scene.traverse(object => { object.frustumCulled = false })
      if (vrm.lookAt) {
        const lookAt = new VRMLookAtQuaternionProxy(vrm.lookAt)
        lookAt.name = 'lookAtQuaternionProxy'
        vrm.scene.add(lookAt)
      }
      const bounds = new Box3()
      const upperArmAngles: [number, number] = [idleArmAngle(vrm, ARMS[0]), idleArmAngle(vrm, ARMS[1])]
      const model = { vrm, mixer: new AnimationMixer(vrm.scene), bounds, upperArmAngles }
      applyIdle(model, 0)
      vrm.update(0)
      bounds.setFromObject(vrm.scene, true)
      if (bounds.isEmpty() || bounds.max.y <= bounds.min.y) {
        VRMUtils.deepDispose(vrm.scene)
        throw new Error(`VRM has no visible bounds: ${id}`)
      }

      this.removeModel()
      this.active = model
      this.scene.add(vrm.scene)
      Object.assign(this.state, { outfitId: id, modelSha256: sha256 })
      this.resize()
      this.enterIdle()
    })
  }

  play(id: string): Promise<void> {
    return this.enqueue(async () => {
      const entry = this.manifest.actions.get(id)
      const model = this.active
      const outfit = this.state.outfitId
      if (!entry || !model || outfit === null) throw new Error(entry ? 'No outfit is loaded' : `Unknown action: ${id}`)
      const resource = entry.fits.get(outfit) ?? entry.motion
      const { bytes, sha256 } = await loadAsset(resource, this.fetchResource)
      const gltf = await this.loader.parseAsync(bytes, new URL('.', resource.url).href)
      if (this.disposed) throw new Error('The player has been disposed')
      const motion = gltf.userData.vrmAnimations?.[0] as Parameters<typeof createVRMAnimationClip>[0] | undefined
      if (!motion) throw new Error(`Resource does not contain a VRM animation: ${id}`)
      const clip = createVRMAnimationClip(motion, model.vrm)
      if (clip.duration <= 0 || clip.tracks.length === 0) throw new Error(`Empty VRM animation: ${id}`)
      this.releaseAction()
      model.vrm.humanoid.resetNormalizedPose()
      model.vrm.expressionManager?.setValue('blink', 0)
      model.vrm.springBoneManager?.reset()
      const action = model.mixer.clipAction(clip)
      action.setLoop(LoopOnce, 1)
      action.clampWhenFinished = true
      action.play()
      this.action = action
      Object.assign(this.state, { actionId: id, motionSha256: sha256, sourceMotionSha256: entry.motion.sha256,
        status: 'playing', time: 0, duration: clip.duration })
      this.render(0)
      this.announce()
    })
  }

  stop(): Promise<void> {
    return this.enqueue(() => this.enterIdle())
  }

  setView(yawDegrees: number): void {
    if (!Number.isFinite(yawDegrees)) throw new Error('Expected a finite view angle')
    this.yaw = MathUtils.degToRad(yawDegrees)
    this.resize()
  }

  step(seconds: number): PlayerSnapshot {
    if (!this.fixedClock || !Number.isFinite(seconds) || seconds < 0) {
      throw new Error('step needs a fixed clock and a finite nonnegative duration')
    }
    this.render(seconds)
    return this.snapshot()
  }

  capture(): string {
    this.renderer.render(this.scene, this.camera)
    return this.renderer.domElement.toDataURL('image/png')
  }

  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    this.renderer.setAnimationLoop(null)
    this.observer.disconnect()
    this.removeModel()
    this.renderer.dispose()
    this.renderer.forceContextLoss()
    this.renderer.domElement.remove()
  }

  private removeModel(): void {
    const model = this.active
    if (!model) return
    this.releaseAction()
    this.scene.remove(model.vrm.scene)
    VRMUtils.deepDispose(model.vrm.scene)
    this.active = null
  }

  private releaseAction(): void {
    if (!this.action || !this.active) return
    const clip = this.action.getClip()
    this.action.stop()
    this.active.mixer.uncacheClip(clip)
    this.action = null
  }

  private enterIdle(): void {
    if (!this.active) return
    this.releaseAction()
    this.active.vrm.humanoid.resetNormalizedPose()
    this.active.vrm.springBoneManager?.reset()
    this.idleTime = 0
    Object.assign(this.state, { actionId: null, motionSha256: null, sourceMotionSha256: null, status: 'idle', time: 0, duration: 0 })
    this.render(0)
    this.announce()
  }

  private resize(): void {
    const width = Math.max(1, this.container.clientWidth)
    const height = Math.max(1, this.container.clientHeight)
    this.renderer.setSize(width, height, false)
    const model = this.active
    if (!model) return
    const size = model.bounds.getSize(new Vector3())
    const center = model.bounds.getCenter(this.viewTarget)
    const side = Math.abs(Math.sin(this.yaw))
    const front = Math.abs(Math.cos(this.yaw))
    const projectedWidth = front * size.x + side * size.z
    const aspect = width / height
    const halfHeight = Math.max(size.y / 2, projectedWidth / aspect / 2) * FRAME_MARGIN
    const distance = Math.max(size.x, size.y, size.z) * 5
    this.camera.position.set(center.x + distance * Math.sin(this.yaw), center.y, center.z + distance * Math.cos(this.yaw))
    this.camera.up.copy(UP)
    this.camera.lookAt(center)
    this.camera.left = -halfHeight * aspect
    this.camera.right = halfHeight * aspect
    this.camera.top = halfHeight
    this.camera.bottom = -halfHeight
    this.camera.near = distance / 10
    this.camera.far = distance * 3
    this.camera.updateProjectionMatrix()
    this.renderer.render(this.scene, this.camera)
  }

  private render(delta: number): void {
    const model = this.active
    if (!model) return
    if (this.action) {
      if (this.state.time >= this.state.duration) {
        this.enterIdle()
        return
      }
      model.mixer.update(delta)
      this.state.time = this.action.time
    } else {
      this.idleTime += delta
      applyIdle(model, this.idleTime)
    }
    model.vrm.update(Math.min(delta, 1 / 30))
    this.renderer.render(this.scene, this.camera)
    if (this.action && this.state.time >= this.state.duration) {
      this.state.lastCompletedActionId = this.state.actionId
      this.state.lastCompletedTime = this.state.time
      this.state.lastCompletedMotionSha256 = this.state.motionSha256
      this.announce()
    }
  }
}
