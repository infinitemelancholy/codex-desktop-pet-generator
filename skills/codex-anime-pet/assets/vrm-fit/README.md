# Offline VRM motion fitting

Build the shared VRM player and this worker with Node.js 22.12 or later. Run `npm ci` and `npm run build` in each directory. The command finds the build in `assets/vrm-fit/dist` by default. The worker uses the normal VRM renderer and mixer, with fixed-clock hand contact fitting during authoring.

```sh
cd skills/codex-anime-pet/scripts
python -m petgen.vrm_fit_motion \
  --library path/to/library --revision vrm-REVISION --outfit outfit \
  --action action --output path/to/fitted.vrma
```

The command reads the frozen outfit and original VRMA. It checks opaque skinned surfaces and measures inward depth on geometrically closed parts with high paint coverage. The report lists the detected closed body groups. Cuff checks use the distal part of the hand so the modeled wrist seam can overlap with its sleeve. The fitter checks approach and release, proposes routes through verified clearance poses, and selects a whole-clip sequence based on hand continuity. Pass `--first-pass` with a matching raw fit to reuse its proposals while repeating contact checks.

The command writes a standard VRMA and a matching `.fit.json` report for review. The model and source motion hashes in `extras.petgenMotionFit` tie the derived clip to a particular outfit and source. The command samples normalized arm poses on a nominal 60 Hz grid and preserves the exact original key times and endpoint. If a grid sample falls close to an original key, it keeps the original key. It preserves all original curves outside the two arm chains. After binding a fitted action in a test library, play it with the shared renderer and inspect the intended contacts and transitions before selecting it for a release.
