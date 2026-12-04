# Local segmentation

The `segment` command turns a registered character image and its semantic
descriptor into a per-pixel owner map for `build --owner-mask`. Codex inspects
the image and supplies part names, boxes and clicks. SAM 2.1 Hiera Tiny predicts
visible regions locally from those prompts.

## Setup

From the skill directory, install PyTorch and TorchVision for your platform,
then use the [model setup script](../scripts/setup_models.py) to install and
check the pinned SAM source, checkpoint and local dependencies.

```powershell
python scripts/setup_models.py --core --sam2
python scripts/setup_models.py --check --sam2
```

The default external root on Windows is `$env:LOCALAPPDATA/CodexPetGenerator`.
An existing installation can be selected with `segment --external-root`.

```text
CodexPetGenerator/
  vendor/sam2/
  models/sam2.1_hiera_tiny.pt
  deps/
```

The adapter uses PyTorch without the optional SAM CUDA extension. The command
defaults to `--device cuda` and also accepts `--device cpu`. Read the official
[SAM 2 installation notes](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md)
for platform support and compatible PyTorch versions.

## From a registered image to an owner map

1. Import the canonical image with `pet.py import --role character`. Use a
   transparent image to exclude the background. Keep the returned reference ID.
2. Run `pet.py prepare --kind semantics --image-reference` with that ID. Inspect
   the actual image in the Codex session, write the descriptor and attach it to
   the request. Its `imageSize` must match the source. Each part needs a unique
   positive integer `owner`, a normalized `box` in XYXY order, and at least one
   interior click in `positivePoints`. Add `negativePoints` where a nearby part
   may be picked up. Use the same descriptor for segmentation and build.
   A hair part may contain `contactLayerPrompts` for bangs or side locks that
   cross the hands. Each prompt uses the same `box`, `positivePoints` and
   optional `negativePoints` coordinates. Identify the visible locks on this
   character's source image. The segmenter keeps each mask separately in
   `<output-stem>-contact-layers.npz` and records its source and file hashes
   in the JSON report. The regular owner map still covers the whole hair part.
   For a lock with a distinct silhouette in multiple views, give it its own
   `kind: "hair"` part and the same `strandId` in each view where you can
   identify it. For example, use `strandId: "left-side-curl"` for the same
   curl seen from the front and a profile. Use a different ID for the other
   side. Keep the segmentation report next to each view's NPY owner map.
   The ordinary `build --views` uses the registered masks and cameras to fit
   volume, attach its root to the existing head rig and bake secondary
   motion on the current action clock. The build records the fitted faces and
   moving vertex count in `hair-volume-report.json`. Broad hair masks,
   ambiguous bindings and unsupported flat regions retain the original rig.
3. Set `$project`, `$imageId` and `$descriptor` to the project folder, reference
   ID and semantic JSON file. Run the following from the skill directory. Use
   the same `--outfit` on both commands if the source belongs to a non-default
   outfit.

   ```powershell
   $owners = Join-Path $project 'review/front-owners.npy'
   python scripts/pet.py segment --project $project --image $imageId --descriptor $descriptor --output $owners
   ```

4. Open `front-owners.png` and read `front-owners.json`. The PNG places the
   source on the left and the ownership overlay on the right. Yellow marks
   visible pixels claimed by no part. Magenta marks pixels claimed by multiple
   parts. The report records the chosen SAM score, predicted area, exclusive
   area, and overlapping area for each part. A score estimates mask quality.
   Check the source boundaries and correct any missed or incorrectly claimed
   region before using the map. Revise the prompts and choose a new output
   basename to keep earlier proposals available for comparison.
5. Check `rigUnboundOwners` before building. For a visible region you intend
   to leave unassigned after review, add `0` alongside the existing owner IDs
   in the `owners` list of the joint chosen to bind that region. For example,
   `"owners": [2, 0]` lets a torso joint bind torso owner `2` and unassigned
   visible pixels. Re-run segmentation with the updated descriptor and use
   the new proposal for the build.

   ```powershell
   python scripts/pet.py build --project $project --image $imageId --descriptor $descriptor --owner-mask $owners
   ```

The NPY stores an `int32` array shaped `[height, width]` in source-image order.
A pixel receives its descriptor's owner ID when exactly one part claims it.
Transparent pixels, unclaimed visible pixels and overlapping claims all store
`0`. The three cases have separate counts in the report. The JSON also records
the source, descriptor, model, mask and review hashes. The stage uses source
alpha as its visible support and leaves hidden surfaces to later build stages.

## Fit joints to the reviewed mask

A rig template can anchor a joint to a named part. For example,
`"position": {"part": "left-forearm", "at": [0.5, 0.95, 0.02]}` places a
wrist near the lower end of a visible forearm in a resting, arm-down pose.
The first fraction runs left to right across that part on the chosen row.
The second runs top to bottom between its first and last visible pixel rows.
The third uses the same depth units as an ordinary joint. Each fresh
`build` measures the supplied mask and reports the resolved pixel
coordinates in `build-report.json` under `partFittedJoints`.

Use the same fractions across characters with the same rest orientation,
adjusting the part selection when the pose or costume changes. Before
segmentation the part box gives only a preview. If a hand is behind a
garment or the selected row crosses two disconnected pieces, use an
observed image-space `[x, y, z]` or correct the segmentation. A build
using `--model` preserves the registered rest skeleton.

## Refine a difficult prediction

Review the existing overlay and add positive clicks on missed parts or negative
clicks where a neighboring part was claimed. Run `segment --refine` with the
revised descriptor and a fresh basename to try an extra SAM pass. It ranks the
initial candidates by agreement with explicit clicks, breaks ties with the SAM
score and sends the selected candidate's low-resolution logits through the SAM
decoder with the same prompts. Compare both overlays. Refinement can improve
complex intersections and can also remove useful coverage. Unclaimed or
multiply claimed pixels remain unresolved.

## Apply reviewed local corrections

In an image editor, make a grayscale PNG for each part you want to correct.
Paint white (`255`) where the chosen part should own pixels and black (`0`)
where the existing proposal should stay. Disable antialiasing to keep the mask
binary. Use the source's native pixel scale. A small cropped mask uses an
integer `offset` of `[left, top]` in source pixels. A full-size mask can omit
`offset`. Copy `sourceSha256` from the segment report and use the part `id`
from the descriptor. Set `partId` to `null` to explicitly clear ownership in
a selected region.

```json
{
  "schema": "petgen-owner-corrections-v1",
  "sourceSha256": "copy the full sourceSha256 from the segment report",
  "patches": [
    {"partId": "left-arm", "mask": "arm-cuff.png", "offset": [62, 144]}
  ]
}
```

Keep masks beside the JSON or in a subdirectory and use relative paths.
The command ignores white pixels over transparent source pixels and reports
their count. It rejects patches that select the same visible pixel twice.
Re-run segmentation to a fresh basename with the same descriptor and the same
prediction mode used for review. Set `$corrections` to the corrections JSON.

```powershell
$corrected = Join-Path $project 'review/front-owners-corrected.npy'
python scripts/pet.py segment --project $project --image $imageId --descriptor $descriptor --corrections $corrections --output $corrected
python scripts/pet.py build --project $project --image $imageId --descriptor $descriptor --owner-mask $corrected
```

The corrected PNG shows the source, the prediction and the edited owners from
left to right. In the final panel, yellow and magenta mark remaining unclaimed
or overlapping pixels. Blue marks explicitly cleared pixels. The JSON keeps
the selected SAM pass's counts before edits in `rawPrediction`. It also records
corrected counts, patch hashes and unresolved owners that still need a rig
binding. Review the final panel and the report before building.

## Python API

`segment_project(project, image_id, descriptor, output, outfit_id='default',
device='cuda', external_root=None, corrections_path=None, refine=False)`
exports the same three files and returns the JSON report. For individual masks,
`Sam2Segmenter.segment(image_path, parts, automatic=False, refine=False)`
accepts original-image pixel coordinates. Each named part
uses `name`, `points`, matching `labels` (`1` for foreground and `0` for
background), and an optional `box` in XYXY order. The returned cutouts retain
the source RGB and the exact source alpha at selected pixels.

## Upstream and license

The adapter uses [SAM2ImagePredictor](https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_image_predictor.py)
to embed the image once and predict regions for separate box-and-click prompts.
SAM 2 source and checkpoints use Apache 2.0. The setup script records their
pinned revision, checksum and license notice. [Official SAM 2 repository](https://github.com/facebookresearch/sam2)
