import { type AnimationMixer, type Box3 } from 'three'
import { type VRM } from '@pixiv/three-vrm'
import { mount as mountPlayer } from '../vrm-player/host'
import { createHandContact } from './hand-contact'

interface OfflineModel {
  vrm: VRM
  mixer: AnimationMixer
  bounds: Box3
  handContact: ReturnType<typeof createHandContact>
}

export async function mount(container: HTMLElement, options: Parameters<typeof mountPlayer>[1]) {
  const player = await mountPlayer(container, { ...options, clock: 'fixed' })
  const { active } = player as unknown as { active: OfflineModel }
  const contact = createHandContact(active.vrm, active.bounds.max.y - active.bounds.min.y)
  if (contact) {
    active.handContact = contact
    const update = active.mixer.update.bind(active.mixer)
    // Use the shared player's regular clip clock. Apply offline fitting between
    // retargeting the current source pose and updating the render skeleton.
    active.mixer.update = delta => {
      contact.restore()
      const mixer = update(delta)
      contact.apply()
      return mixer
    }
  }
  return player
}
