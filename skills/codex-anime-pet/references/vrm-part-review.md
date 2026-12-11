# Review the parts of a VRM model

Use the VRM library part review with a frozen revision, an outfit ID, and a local output directory. Chrome or Edge and the Python websocket-client package are required. The command uses the browser already installed on the machine.

```sh
python skills/codex-anime-pet/scripts/pet.py vrm-review-parts \
  --library path/to/library --revision vrm-REVISION --outfit classic \
  --output path/to/review --action dance --time 0.5
```

Python callers can invoke the same review directly.

```python
from petgen.vrm_part_review import review

receipt = review(library, revision, "classic", output, action="dance", time=0.5)
```

Omit the action to review idle. Time is in seconds. With an action, the review includes idle at zero and the requested action pose. Fixed 60 Hz updates bring both the pose and secondary motion to the requested clock. Provide a new output directory for each review so its files correspond to one revision and sample.

Open the numbered `review-*.jpg` sheets for a combined reference and the individual mesh and material rows. The four columns show yaw angles 0°, 45°, 90° and 180° with the assembled model's camera framing. The `frames` directory contains the original transparent captures. View the combined and isolated frames together when checking joints, accessory placement, cloth layering, or parts that are hidden by another mesh in the assembled model.

`report.json` records the model and player hashes, the action clock and motion hash when requested, and the glTF mesh, primitive and material inventory. Runtime rows record the mesh path, material slot, nonzero bone weights, part bounds and captured alpha bounds. The importer can expose the material primitives of a single source mesh as separate render objects, so the runtime part index follows the loaded scene. The source inventory retains the original glTF indices. A row with empty alpha at one angle can correspond to an edge-on, back-facing, or empty material. A silent row across all angles warrants inspecting its material and binding.

The reviewer mounts the frozen shared player and temporarily isolates its loaded render objects and material groups. The full model remains loaded while each part is drawn, so camera framing, animation and skinning match the combined frame. Evidence is written outside the frozen library.

Graph structure and skinning follow the [Three.js GLTFLoader](https://threejs.org/docs/#GLTFLoader) and [SkinnedMesh](https://threejs.org/docs/#SkinnedMesh) runtime. Animation playback uses the same [pixiv three-vrm retargeting](https://github.com/pixiv/three-vrm/tree/dev/packages/three-vrm-animation) as the ordinary player.
