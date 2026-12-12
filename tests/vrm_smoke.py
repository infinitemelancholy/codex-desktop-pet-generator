"""Exercise the public image, motion, library and WebM CLI with generated test data."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

CLI = Path(__file__).resolve().parents[1] / 'skills/codex-anime-pet/scripts/pet.py'


def pet(*args):
    return json.loads(subprocess.check_output([sys.executable, CLI, *args]))


def check_mini(base):
    sys.path.insert(0, str(CLI.parent))
    from petgen.vrm_part_review import _review_page

    with _review_page(base) as page:
        page.evaluate("""() => {
          document.body.innerHTML = '<div data-avatar-overlay-size="mascot" style="--codex-pet-width:120px;width:var(--codex-pet-width)"></div>'
            + '<form style="position:absolute;margin:0;top:0;left:100px">'
            + '<div data-avatar-overlay-material-variant="quick-chat" data-avatar-overlay-hit-region="notification-composer" style="height:40px;width:80px"></div></form>'
          window.bar = document.querySelector('form')
          window.tray = document.createElement('div')
          tray.dataset.avatarOverlaySize = 'notification-tray'
          tray.style.cssText = 'position:absolute;top:52px;left:25px;width:160px;height:42px'
          document.body.append(tray)
        }""")
        for name in ('action-picker', 'mini-companion', 'vrm-host'):
            source = (CLI.parents[1]/'assets/runtime'/(name+'.js')).read_text('utf8')
            page.command('Runtime.evaluate', {'expression': source})
        page.evaluate("""async () => {
          const manifestURL = new URL('/manifest.json', location.href).href
          const manifest = await (await fetch(manifestURL)).json()
          window.session = await mountVrmPet({miniBar:true}, {manifest,manifestURL,outfit:'test'}, null)
          window.read = () => {
            session.pulse()
            return [document.querySelector('[data-petgen-companion]'), bar,
              document.querySelector('[data-petgen-action-picker]'), tray].map(e=>{
                const r = e.getBoundingClientRect()
                return [r.x,r.y,r.width,r.height]
              })
          }
        }""")
        # Both hands on the upright fixture should hang beside the hips.
        assert page.evaluate("""() => {
          const h = session.player.active.vrm.humanoid
          const point = name => {
            const bone = h.getNormalizedBoneNode(name)
            return bone.getWorldPosition(bone.position.clone())
          }
          return ['left', 'right'].every(side => {
            const s = point(side+'UpperArm'), e = point(side+'LowerArm'), w = point(side+'Hand')
            const upper = e.clone().sub(s), lower = w.clone().sub(e)
            const reach = upper.length() + lower.length()
            return s.y > e.y && e.y > w.y && Math.abs(w.z-s.z) < .15*reach
              && Math.abs(w.x-s.x) > .15*reach && upper.angleTo(lower) > .06
          })
        }""")
        assert page.evaluate("""() => {
          const box = document.createElement('input')
          box.dataset.avatarOverlayCompositionAutofocus = 'true'
          document.querySelector('[data-avatar-overlay-material-variant="quick-chat"]').append(box)
          box.value = session.player.snapshot().outfitId
          const enter = () => box.dispatchEvent(new KeyboardEvent('keydown', {
            key: 'Enter', bubbles: true, cancelable: true, composed: true
          }))
          const preserved = enter() && box.value === 'test'
          box.value = ''
          const untouched = enter()
          box.remove()
          return preserved && untouched
        }""")
        initial = np.array(page.evaluate('read'))
        for kind, x, y in [('mousePressed', 140, 42), ('mouseMoved', 190, 92), ('mouseReleased', 190, 92)]:
            page.command('Input.dispatchMouseEvent', dict(type=kind, x=x, y=y, button='left',
                         buttons=0 if kind=='mouseReleased' else 1, clickCount=1))
        moved = np.array(page.evaluate('read'))
        np.testing.assert_allclose(moved-initial, [[50,50,0,0]]*4)
        assert moved[3,1] > moved[1,1]+moved[1,3]
        after = page.evaluate("""async () => {
          document.querySelector('[data-avatar-overlay-size]').style.setProperty('--codex-pet-width','192px')
          await new Promise(requestAnimationFrame)
          return read()
        }""")
        assert after[0][2:] == [192, 208] and after[0][1] >= 0
        assert after[1][1] == after[0][1]+208 and after[2][2:] == [36,36]
        assert page.evaluate("""() => {
          const toggle = document.querySelector('[data-petgen-action-picker]').shadowRoot.querySelector('#open')
          toggle.click()
          const panel = document.querySelector('[data-petgen-action-popup]').getBoundingClientRect()
          const clear = read().every(([x,y,w,h]) => panel.right <= x || panel.left >= x+w ||
            panel.bottom <= y || panel.top >= y+h)
          toggle.click()
          return clear && panel.width > 0 && panel.height > 0 && panel.left >= 0 &&
            panel.top >= 0 && panel.right <= innerWidth && panel.bottom <= innerHeight
        }""")
        assert page.evaluate("""() => {
          const previous = tray
          tray = previous.cloneNode()
          tray.style.translate = ''
          tray.style.left = '0px'
          bar.style.left = '0px'
          tray.style.height = '65px'
          previous.replaceWith(tray)
          const [,b,,a] = read()
          if (previous.style.translate || a[0]+a[2]/2 !== b[0]+b[2]/2 || a[1] <= b[1]) return false
          session.dispose()
          return document.querySelector('form') === bar && bar.getBoundingClientRect().top === 0
            && !tray.style.translate && !document.querySelector('[data-petgen-companion],[data-petgen-action-picker]')
        }""")


def check_foot_contact(base):
    from petgen.vrm_part_review import OPEN_PLAYER, _review_page

    with _review_page(base) as page:
        page.evaluate(OPEN_PLAYER, 'test')
        page.evaluate((CLI.parents[1]/'assets/audit/hand_visibility.js').read_text('utf-8'))
        # Move a real skinned foot from clear ground into its neighbour.
        samples = page.evaluate("""async () => {
          const hip = reviewPlayer.active.vrm.humanoid.getNormalizedBoneNode('leftUpperLeg')
          const contacts = []
          for (let i=0; i<=32; i++) {
            hip.rotation.z = -i/100
            const [row] = await reviewHands({start:0, times:[0]})
            contacts.push(row.slice(6,8))
          }
          return contacts
        }""")
        assert samples[0] == [0, False], samples[0]
        assert any(0 < overlap < .2 and hit for overlap, hit in samples), samples


def run(root):
    # The six labels give each rigid or articulated region its own visible pixels.
    owners = np.zeros((128, 128), np.uint8)
    owners[8:44, 46:82] = 1
    owners[44:85, 49:79] = 2
    joints = dict(hips=[64, 81], chest=[64, 55], head=[64, 36])
    chains = [['head'], ['hips', 'spine', 'chest']]
    for side, sign in [('left', 1), ('right', -1)]:
        arm = [side+bone for bone in ('UpperArm', 'LowerArm', 'Hand')]
        leg = [side+bone for bone in ('UpperLeg', 'LowerLeg', 'Foot')]
        joints.update(zip(arm, [[64+sign*x, 53] for x in (15, 31, 46)]))
        joints.update(zip(leg, [[64+sign*8, y] for y in (81, 99, 116)]))
        chains.extend([arm, leg])
        start, stop = (79, 116) if sign == 1 else (12, 49)
        owners[48:59, start:stop] = len(chains)-1
        x = 64 + sign*8
        owners[85:120, x-5:x+6] = len(chains)
    Image.fromarray(owners).save(root/'owners.png')
    rgba = np.zeros((128, 128, 4), np.uint8)
    rgba[owners > 0] = [68, 152, 210, 255]
    Image.fromarray(rgba).save(root/'front.png')
    parts = [dict(id=chain[0], owner=i, bones=chain, centerDepth=0, thickness=.08)
             for i, chain in enumerate(chains, 1)]
    recipe = dict(imageSize=[128, 128], front='front.png', ownerMask='owners.png',
                  joints=joints, parts=parts)
    (root/'parts.json').write_text(json.dumps(recipe))
    model, clip = root/'test.vrm', root/'test.vrma'
    pet('image-model', '--parts', root/'parts.json', '--output', model)

    frames = []
    for i, y in enumerate((53, 38, 21, 38, 53)):
        points = dict(nose=(64, 28), left_shoulder=(79, 53), right_shoulder=(49, 53),
                      left_hip=(72, 81), right_hip=(56, 81), left_elbow=(95, 53), left_wrist=(110, y))
        actor = dict(actorTrackId='solo', inferenceKind='detected-person',
                     joints=[dict(name=k, x=x, y=y, score=1.) for k, (x, y) in points.items()])
        frames.append(dict(width=128, height=128, shotId=0, sourceFrameId=str(i), index=i,
                           ptsMs=2000+200*i, durationMs=200, observations=[actor], detectionState='detected'))
    observations = root/'observations.json'
    observations.write_text(json.dumps(dict(schema='petgen-motion-reference-v1', frames=frames)))
    fit = pet('vrm-reference-motion', '--observations', observations, '--model', model, '--output', clip)
    assert fit['observedFrames'] == 5 and 'leftLowerArm' in fit['animationChannels'], fit
    library = root/'library'
    release = pet('vrm-build', '--library', library, '--model', 'test', model, '--action', 'wave', 'Wave', clip)
    fitted = root/'wave-fit.vrma'
    contact = pet('vrm-fit-motion', '--library', library, '--revision', release['revision'],
                  '--outfit', 'test', '--action', 'wave', '--front-contact', '--output', fitted)
    assert contact['clock']['lastCompletedTime'] == 1. and contact['sourceSha256'] == fit['sha256']
    assert not any(name.startswith('right') for name in contact['bonesChanged']), contact
    release = pet('vrm-build', '--library', library, '--model', 'test', model, '--action', 'wave', 'Wave', clip,
                  '--fit', 'test', 'wave', fitted)
    check_mini(Path(release['path']))
    check_foot_contact(Path(release['path']))
    for layout, idle_count in [('codex', 7), ('work-pets', 6)]:
        card = pet('vrm-card', '--library', library, '--revision', release['revision'],
                   '--outfit', 'test', '--id', 'sample', '--name', 'Sample', '--description', 'Wave',
                   '--output', root/layout, '--layout', layout)
        package = Path(card['directory'])
        metadata = json.loads((package/'pet.json').read_bytes())
        assert metadata['spriteVersionNumber'] == 2
        with Image.open(package/metadata['spritesheetPath']) as atlas:
            assert atlas.size == (1536, 2288)
            alpha = np.asarray(atlas.getchannel('A')).reshape(11, 208, 8, 192)
            occupied = alpha.any(axis=(1, 3))
            assert occupied.sum(axis=1).tolist() == [idle_count, 8, 8, 4, 5, 8, 6, 6, 6, 8, 8]
            assert not alpha[:, (0, -1), :, :].any() and not alpha[:, :, :, (0, -1)].any()
            assert np.any(alpha[9, :, 0] != alpha[9, :, 2])
    output = root/'wave.webm'
    video = pet('vrm-export', '--library', library, '--revision', release['revision'], '--outfit', 'test',
                '--action', 'wave', '--output', output, '--size', '256', '256', '--fps', '12')
    assert video['frames'] == 12 and video['terminalSampleSeconds'] == 1., video
    planes = subprocess.check_output(['ffmpeg', '-v', 'error', '-c:v', 'libvpx-vp9', '-i', output,
                                      '-vf', 'alphaextract', '-pix_fmt', 'gray', '-f', 'rawvideo', '-'])
    masks = np.frombuffer(planes, np.uint8).reshape(12, 256, 256) > 127
    assert masks.any(axis=(1, 2)).all() and not masks.all(axis=(1, 2)).any()
    assert np.any(masks[0] != masks[5]), 'No visible motion in the rendered alpha channel'
    print(release['revision'], video['frames'], 'frames with moving silhouette')


if __name__ == '__main__':
    with TemporaryDirectory() as folder:
        run(Path(folder))
