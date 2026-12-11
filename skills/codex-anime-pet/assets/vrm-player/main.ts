import './style.css'
import { loadManifest } from './manifest'
import { PetPlayer, type PlayerSnapshot } from './player'

const params = new URLSearchParams(location.search)
const stage = document.querySelector<HTMLElement>('#stage')!
const controls = document.querySelector<HTMLFormElement>('#controls')!
const outfits = document.querySelector<HTMLSelectElement>('#outfit')!
const actions = document.querySelector<HTMLSelectElement>('#action')!
const status = document.querySelector<HTMLOutputElement>('#status')!
let player: PetPlayer

document.body.classList.toggle('embedded', params.get('embedded') === '1')
status.textContent = 'Loading pet…'
controls.querySelectorAll('button, select').forEach(element => { element.setAttribute('disabled', '') })

function showError(failure: unknown): void {
  status.textContent = failure instanceof Error ? failure.message : String(failure)
}

function callWithStatus(operation: Promise<void>): void {
  operation.catch(showError)
}

stage.addEventListener('petplayerstate', event => {
  const state = (event as CustomEvent<PlayerSnapshot>).detail
  status.textContent = state.actionId ? `Playing ${actions.selectedOptions[0]?.text ?? state.actionId}` : 'Idle'
  if (state.outfitId) outfits.value = state.outfitId
  if (state.actionId) actions.value = state.actionId
})

const ready = (async () => {
  const manifestPath = params.get('manifest')
  if (!manifestPath) throw new Error('Provide a pet manifest with the manifest URL parameter')
  const manifest = await loadManifest(new URL(manifestPath, location.href))
  manifest.outfits.forEach(({ label }, id) => outfits.add(new Option(label, id)))
  manifest.actions.forEach(({ label }, id) => actions.add(new Option(label, id)))
  player = new PetPlayer(stage, manifest, fetch, params.get('clock') === 'fixed')
  await player.setOutfit(params.get('outfit') ?? outfits.value)
  const action = params.get('action')
  if (action) await player.play(action)
  outfits.disabled = false
  actions.disabled = manifest.actions.size === 0
  controls.querySelectorAll('button').forEach(button => { button.disabled = actions.disabled })
})()

ready.catch(failure => {
  player?.dispose()
  showError(failure)
})

const api = {
  ready,
  snapshot: () => player?.snapshot(),
  setOutfit: (id: string) => ready.then(() => player.setOutfit(id)),
  play: (id: string) => ready.then(() => player.play(id)),
  stop: () => ready.then(() => player.stop()),
  setView: (yawDegrees: number) => player.setView(yawDegrees),
  step: (seconds: number) => player.step(seconds),
  capture: () => player.capture(),
  dispose: () => player?.dispose(),
}
Object.assign(window, { petPlayer: api })

outfits.addEventListener('change', () => callWithStatus(api.setOutfit(outfits.value)))
controls.addEventListener('submit', event => {
  event.preventDefault()
  callWithStatus(api.play(actions.value))
})
document.querySelector('#stop')?.addEventListener('click', () => callWithStatus(api.stop()))
