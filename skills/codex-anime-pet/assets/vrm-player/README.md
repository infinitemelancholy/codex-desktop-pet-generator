# VRM player

Run `npm ci` and `npm run build` from this directory with Node.js 22.12 or later. The build packages Three.js and pixiv three-vrm locally and produces both the browser page and the desktop host bundle. Ship `dist/THIRD-PARTY-LICENSES.md` with either build.

## Browser preview

Serve the build directory and the pet manifest through the same local HTTP server. Open `dist/index.html?manifest=/path/to/manifest.json` using the served URL. The page offers outfit selection and action playback. Use `outfit` and `action` query parameters to choose the initial entries. `embedded=1` gives the page a transparent background and hides its controls.

```json
{
  "version": 1,
  "revision": "my-pet-1",
  "outfits": {
    "classic": {
      "label": "Classic",
      "model": {
        "url": "./classic.vrm",
        "sha256": "replace-with-the-64-digit-model-sha256"
      }
    }
  },
  "actions": {
    "dance": {
      "label": "Dance",
      "motion": {
        "url": "./dance.vrma",
        "sha256": "replace-with-the-64-digit-motion-sha256"
      }
    }
  }
}
```

Resource URLs resolve relative to the manifest URL. VRM and VRMA resources should be self-contained binary files. The player verifies their bytes before parsing. The loopback browser preview and host origin must support WebGL 2 and Web Crypto.

## Desktop host

Load `dist/host.js` as a classic script, then mount the player in the host's sized pet container.

```js
const player = await globalThis.PetVrmPlayer.mount(container, {
  manifest,
  manifestURL,
  outfit: 'classic',
  fetchResource,
})
```

`manifest` is the parsed version 1 manifest. `manifestURL` is its absolute URL. The optional `fetchResource` function receives an absolute resource URL and returns a promise for a Response. It defaults to browser fetch. The host can supply its local resource reader here. The renderer creates a transparent canvas inside the container. The requested outfit must render before mount resolves. Call `player.dispose()` when removing the player.

In the browser page the same controls are available on `window.petPlayer` after `await window.petPlayer.ready`.

- `setOutfit(id)`, `play(id)`, and `stop()` return promises. Loading failures reject the requesting promise.
- `snapshot()` reports the revision, active outfit and verified model hash, active action and verified motion hash, clip time and duration in seconds, status, and last completed action, time and motion hash.
- The last clip frame is drawn before the next render returns to idle. The container emits `petplayerstate` events for outfit, action, completion and idle transitions, with a snapshot as the detail.
- `setView(degrees)` sets the camera angle relative to the model's front. `capture()` returns a transparent PNG data URL.
- Use `clock: 'fixed'` in the host options or `clock=fixed` in the preview URL for verification. `step(seconds)` advances playback and draws a frame synchronously. After drawing the last frame, call `step(0)` to return to idle without advancing the idle clock.

## Upstream references

The player follows [pixiv's basic VRM example](https://github.com/pixiv/three-vrm/blob/dev/packages/three-vrm/examples/basic.html) for model loading and [pixiv's VRMA example](https://github.com/pixiv/three-vrm/blob/dev/packages/three-vrm-animation/examples/loader-plugin.html) for humanoid animation, look-at binding and Three.js mixer playback. The [migration guide](https://github.com/pixiv/three-vrm/blob/dev/guides/migration-guide-1.0.md) covers the VRM 0.x front-axis conversion.
