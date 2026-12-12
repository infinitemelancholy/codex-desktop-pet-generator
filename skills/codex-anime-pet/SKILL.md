---
name: codex-anime-pet
description: Create, refine, preview and install a local single-character desktop pet from an illustration, portrait or compact mascot image and optional dance video. Use this for a Q版 2.5D desktop companion, natural idle motion, outfits and transparent 1080p60 animation from chat attachments. Supports rigged VRM imports.
---

# Codex anime pet

Create a consistent animated pet from the user's character pictures, keep private work outside the source repository, and install a verified result into their existing Codex pet host.

## Character image and dance video in chat

Use this path first for a new chibi pet with two attachments. Handle the intermediate work in Codex. The user supplies the character image and video. Keep the private workspace, generated artwork, subject choices, renders and rollback outside the repository. Use the installed skill directory as the working directory.

1. Inspect the image and play the video, including the legs, shot changes and any overlap between dancers. Use the user's chosen subject. Choose `--body compact` for a single head-and-belly silhouette with two arms and two legs. Use the default humanoid for a distinct head, garment and limbs. Refer other topologies to the custom modeling path. Preserve existing projects and use the original-proportions workflow below if requested.
2. Check dependencies with `python scripts/setup_models.py --check --core --dwpose`. Install missing ones with `python scripts/setup_models.py --core --dwpose` and run `python scripts/pet.py vrm-setup` once for the player and fitter. Check `python scripts/pet.py from-chat --help`.
3. Run `python scripts/pet.py from-chat --image "<image>" --video "<video>"` with the chosen body type. For a new video, the default project directory can reuse cutouts, expressions, proportions and face coordinates from an earlier render of the exact same image. Check `artworkFrom` if present. Reuse requires one consistent design with a clear automated review. Explicit `--sheet` or `--workspace` keeps the choice local to that pair. With multiple designs, match the requested look and supply the corresponding sheet and measurements. On `needs_artwork`, use the image tool with the original image and the returned prompt, requesting transparency. Review the [humanoid](references/chat-sheet.md) or [compact](references/chat-compact.md) layout, identity, limb ownership, garment seams, hair silhouette and original colours. Regenerate incorrect pieces before building. Resume with the same attachments and `--sheet "<PNG>"`.
4. Measure `--proportions` in the desired standing pose. Use top-to-chin, top-to-hem and top-to-hair-tip distances divided by total height. For compact bodies use shoulder height from the top, bottom of the belly from the top and shoulder-to-hand length, each divided by height. The generator looks for a frontal pair of eyes and a mouth on the registered head or compact body. Check `faceSource` and preview the open eyes, blink, smile and surprise. A saved or explicit placement takes priority. If detection misses a visible face, gives the wrong placement or returns `unresolved`, measure it yourself and rerun with `--face LX LY RX RY MX MY EX EY MW` measured in pixels from the top-left of the tight alpha crop of the first cutout (alpha ≥ 128). Give viewer-left and right eye centres, mouth centre, eye half-width and half-height including lashes, then lip half-width. Keep the eye centres ordered and the mouth below them. For matched facial artwork, include [a six-expression PNG](references/chat-expressions.md). Without that PNG, the player uses the landmarks for procedural expressions.
5. Check any automatic `foregroundTrack` against the video. It covers a continuous full-body dancer with occasional people at the edges. Explicit subject choices on the render command take priority. On `needs_subject_review`, match the returned observations to the visible subject across the entire clip. Resume with `--actor-track-id` for one stable track or `--selection "<file>"` mapping each source frame ID to the zero-based observation index for that frame. Use null for an occluded subject. Report held frames. Ask the user to identify the dancer only if their intent remains ambiguous. Save these files yourself. The same pair reuses reviewed artwork and motion analysis.
6. On `rendered`, inspect the returned transparent silent WebM and preview the returned library and revision with outfit `default` and action `dance`. Review motion timing, feet, front-facing hands, sides, expression placement and return to idle. Read `checks` for both idle and dance. When `checks.needsReview` is true, examine the sequence around each `firstReviewSeconds`. Check both sleeves against the reference when `medianForearmVisibility` is low. If `forearmCrossingFrames` is nonzero, inspect the lift and return around `firstForearmCrossingSeconds` from the front and side. Keep fixed cloth separate from moving cuffs. Preserve intended coverage. For a registered cape, use [the cuff opening guide](references/vrm-image-model.md). If `footIntersectionFrames` is nonzero, check both shoes around `firstFootIntersectionSeconds` even when the box overlap stays below 20%. Compare planted feet and crossing steps with the source and check another view. Resolve unintended clipping, missing palms and limb distortion before installation. Record the actual duration, frame count and any occlusions. The export clock runs at 60 fps. Check live playback separately. Use the VRM activation and rollback commands below for a reviewed installation. The two-attachment command leaves the current desktop pet unchanged.

## Start or resume

For a rigged VRM 1.0 model and a VRMA clip, run `python scripts/pet.py vrm-setup` once in the installed skill to build the player and offline motion fitter. Run `vrm-build` for a versioned local library. Pass its revision to `vrm-preview`, `vrm-window` (standalone Windows x64), or `vrm-export`. For the selected Codex pet, use `vrm-activate` and `vrm-native`. Read the library’s `host-status.json` for the loaded revision, outfit and model digest. Leave the host’s native chat, voice and activity controls intact. Use `vrm-rollback` to restore the previous revision. Apply new artwork on the existing UV layout with `vrm-retexture` before rebuilding a release. These commands can be run by any local shell-capable agent.

Use `vrm-fit-motion --front-contact` to adjust occluded gestures for a specific outfit. Review the fitted clip before activation. [Motion fitting](references/vrm-motion-fit.md)

For image-based VRM authoring, register the source views, review part ownership and place joints, then run `image-model`. Render the assembled outfit and isolated parts at the same action time with `vrm-review-parts`. [Image modeling](references/vrm-image-model.md) · [Part inspection](references/vrm-part-review.md)

To use a dance video in the VRM player, run `analyze-motion` on the imported video reference. Pass its JSON to `vrm-reference-motion --observations <observations.json> --model <outfit.vrm> --output <dance.vrma>`. Specify the dancer with `--actor-track-id` or a reviewed `--selection` JSON object mapping source frame IDs to observation indices. A null or omitted selection holds the previous pose. Compare the bound character and the source clip at matching times, including missing observations and both feet.

Start a new project in **Q版2.5D (`chibi25d`)** by default. Use **保留原比例 (`original`)** when requested. Persist the style and resume existing projects with their saved choice.

Use `scripts/pet.py` as the local command entrypoint. Resolve it relative to this skill directory and read `--help` and the relevant subcommand's `--help` before invoking it. Commands include `init`, `import`, `status`, `prepare`, `analyze-motion`, `attach`, `segment`, `build`, `assemble`, `check`, `record-evidence`, `preview`, `render-video`, `package`, `review-native`, `install`, and `rollback`.

After reviewing the semantic descriptor, use `segment` with the registered image and SAM 2 to create an owner mask. Review its PNG and its unknown and overlapping areas before passing the NPY to `build --owner-mask`. Use the source-matched correction format for reviewed edits. See [segmentation.md](references/segmentation.md).

For a joint on an individually segmented limb in a compatible rest pose, use
the part-relative joint format in the segmentation guide. Reuse that template
across characters. The build fits the joint to the current visible mask and
reports its resolved coordinates. Use observed image-space joints for hidden
or overlapping limbs.

Use `preview` for a local browser view or `preview --no-open` to serve the same URL for a separate viewer. For a source-timed dance, `render-video --audio-source <original-media>` uses the registered source clock to keep the sound in sync. Use `check --require installable` before installing and `check --require accepted` when reporting the character's final recorded acceptance.

For a continuation, run `status` first and use its saved inputs, completed requests, failed scope, and next action. See [project-contract.md](references/project-contract.md) for recovery and dependency rules.

## Read the pictures

Inspect the attached images before editing. Import the selected character's original files into a user project directory outside any source repository. Use one outfit by default. When the user requests more, group their pictures by the requested outfits and retain each design. A single picture is a valid starting input. Anime humanoids can have ears, tails, or wings. Ask which character or outfit to use when the images and conversation leave a material ambiguity.

The default pet has a natural standing idle with subtle breathing, head motion and blinking, sampled at 60 Hz. Build only the additional actions the user names and supplies a reference for. Preserve the chosen source subject, movement, order, timing and holds. Infer ownership maps, rig structure, UVs and other implementation fields yourself.

When the user changes head-to-body proportions, prepare new canonical art with
`--kind canonical --heads-tall NUMBER` and identify the intended source art
with `--image-reference ID`. Review the crown-to-chin and standing heights
on the returned artwork. Attach the reviewed front and pass its reference ID
first to the next surface and semantics requests. Keep that version's
proportions throughout the outfit's views, rig and actions.

## Generate and build

For a moving lock, sleeve or accessory that exposes hidden material, use
`prepare --kind underlayer --image-reference ID --surface-target PART`.
Import an existing clean plate with `--role underlayer`. Attach the generated
plate to its request. Build with the complete character reference as `--image`.
Show the assembled character when presenting the result. Check the original
hair endpoints, accessories and gaps in idle, at maximum motion and on return.

When testing a different body shape, check turns between registered views
and inspect the clothing exposed by a lifted arm. Match overlapping details
to one visible surface, restore open cuts left by detached limbs, and fit an
occluded wrist against the new silhouette while preserving source hand
contacts. The [project contract](references/project-contract.md) includes
the authoring commands and raised-arm paint binding. Replay the complete
action into and out of idle at the host's actual display size.

1. Run `prepare` for the next unresolved scope and inspect its requested inputs and outputs.
2. Use Codex's built-in image-generation tool to produce the requested art. For edits, inspect local references first and provide their real paths. Preserve identity and outfit design across views and actions. Automatically author missing surfaces using the same character and outfit references, retaining the distinction between observed artwork and inferred surfaces in private provenance.
3. Receive each actual returned image file, inspect it, and register it with `attach`. Retain the tool return, request identity, reference hashes, and output hash. If a tool returns image content without a usable local file, obtain its supported artifact export before attaching. A text assertion of generation is not an image artifact.
4. Run `build` to compile attached artifacts into the local model, motions, transitions, and runtime. Use one consistent character model per outfit; preserve its material identity across actions. Do not substitute a different whole-character drawing at each action boundary.
5. Run `check`, examine its failures, and inspect full actions and transitions through `preview`. Review at normal desktop size as well as detail size. Repair the failed scope, reusing unchanged accepted work.

For a new character with a directional atlas, the builder measures the
displacement between adjacent drawings automatically. Review the actual
desktop turn between registered views, especially where one side of a face
or garment disappears. Correct misdrawn overlaps in the source tiles.
When repainting a garment from a layered view, carry the donor's semantic
labels through its atlas registration. Use ownership-checked patches to
keep hair, skin and accessories on the surfaces they belong to. For video
motions with mapped arms, use `wristReachPreflight` in the motion reference
report to find source frames to render and inspect.

Use `render-video --project <directory> --revision <revision> --output
<video.mp4>` for the default idle as a 1920 × 1080 MP4 at 60 fps. For an
imported action or another outfit, pass `--action` or `--outfit`. Inspect the
encoded frame rate and compare the actual movement to the reference.

For a requested action, import the original with `--role motion --file <video>`
or `--role motion --url <video-link>` and run `prepare --kind motion
--motion-reference <reference-id>`. Use `analyze-motion` for numeric observations
and select the requested source frame range when a video contains other shots.
Use `--subject-region LEFT TOP RIGHT BOTTOM` when a reviewed region isolates
the requested person in that range. Review the original frame coordinates
and inferred detections before choosing the subject.
If `analyze-motion` reports `correctedArmFrames`, inspect `sourceArmFlowReview`
in the observation JSON. Each repair records the original elbow or wrist and
the neighboring source pixels that support the corrected position.
For foreshortened arms, install the optional estimator with
`python scripts/setup_models.py --pose-depth` and analyze the same source
with `--pose-depth required` for comparison with the default 2D solve.
The estimate uses hip-centred coordinates in metres. Check the final wrist
and visible palm against the video, particularly at camera cuts, hand
crossings and face contact. The compiler evaluates continuity at 48 yaw
angles on eligible registered rigs. The action's `worldArmDepth` records
accepted joint samples and frames alongside the attempted counts. Review
`armSideReview` for probable left/right label swaps in the source.
For newly analyzed video, inspect `planarRoot.acceptedWindows` for stretches
where a single dancer moves against a stationary background. Each window uses
its own source torso scale. The target keeps its last offset at a cut or loss
of tracking. A registered `rootTranslations` track takes priority. Set
`planarRoot` to `false` on a motion override to keep the dance in place.
For a complete performance, inspect every shot and retain the original exposure
times, including the final one. For filmed motion use `sampleMode:
"source-continuous"` on the override. This preserves source poses while
sampling the articulated rig between frames at 60 Hz. Use `hold` for intentionally
stepped footage. `analyze-motion` reports the source frame at each detected
shot start. Review the dancer in each shot and supply `sourceSegments` or
explicit per-frame `observationIndices`. The compiler holds the outgoing pose
until the incoming source exposure. Compare hands, body direction changes, and visible planted
feet at the original playback speed and check entrance and return to idle.
For hands near the face, register visible wrists, fingertips, and eye openings
in the same source frames. Use `faceRelativeHands` for palm targets expressed
in the head's rest-image coordinates. Reviewed local rotations and material
weights can be attached to the same observed frame via `sourcePoseCorrections`.
Review the actual rendered fingers and cuffs over the eyes and hair, including
the frames immediately before and after contact and the final held exposure.
When the front artwork shows individual bangs or side locks that cross a hand,
identify those strands on the current character using the hair part's
`contactLayerPrompts`. Give each visible lock its own image box and clicks.
The normal segmentation and build steps carry those visible strands into the
depth-tested contact draw. Check a pose with the hand in front and another
with the same strand in front, including the boundary between locks.
Each hand target identifies a `sourceFrameId` and supplies a 2D palm center,
unit direction, strength and observed foreground flag per named arm chain.
An authored correction supplies that source ID, a `localRotations` map of
joint names to proper 3 × 3 rotations, and optional expression weights.
Held exposures inherit their observed pose. When the source shows a hand
toward the camera, register its apparent span against the eye spacing.
Use sparse `surfaceMorphs.channels` with rest-space vertex displacements
and the exact frozen `modelSha256` to keep the cuff attachment fixed.
Attach actual numeric observations as
`petgen-motion-reference-v1`, or an explicit fixed-rig 3D clip as
`petgen-rig-motion-clip-v1`; motion artifacts remain motion references. Bind
the returned reference ID through the descriptor's `motionOverrides` or
`rigMotionOverrides` for the intended action, such as `dance.op` or
`motion.stretch`. Set an optional `label` to the user's display name for the
action. If `motion-reference-report.json` lists `unskinnedObservedMotionJoints`,
inspect how those bones and their descendants are weighted on the drawn model.
Those joints move in the frozen pose but have no skin to carry that motion.
Review at source timing against the actual video. See
[project-contract.md](references/project-contract.md) for 3D rig mapping.

For multiple outfits, freeze a separate canonical rest source, identity features,
materials, and model for each outfit. Use the same idle hair, garment materials,
and rig across all motions for that outfit.
Build each outfit, then run `assemble --project <directory> --outfit
<default-outfit>=<revision> --outfit <another-outfit>=<revision>` with an optional
new `--revision`. The first mapping explicitly selects the default appearance.
The command registers a new combined candidate while preserving the source
builds. Check and preview that combined revision; successful assembly is a
resource/coverage result, not visual or native acceptance.

New assemblies, exports and installations use single-character builds. Keep
previous duet packages available for historical preview and rollback.

For registered front/side/back sources, use `build --views <specification.json>`
alongside the front `--image`, `--descriptor`, and `--owner-mask`. Every view
must belong to the same character and outfit. The specification identifies
imported reference IDs, absolute mask paths with SHA-256, camera bases, owner
remapping, and reconstruction bounds. Keep materials bound to their original
view samples. Camera parity inferred from a mirrored illustration is an
estimate, not a measured camera or proof of matching rest poses. A multiview
hull remains a candidate until its actual geometry, animation and Codex views
pass; creating it does not authorize installation of an unreviewed model.

When an action exposes unpainted areas on a registered multiview build, run
`audit-appearance` on its source exposures and problem angles. In the report,
`additionalReferenceViews` ranks camera directions by how often the affected
exterior faces appeared in the sampled action. Use its `surfaceTarget` as
`prepare --kind missing-surfaces --surface-target` with the same outfit's
approved art. Register the returned image and owner mask under `materialViews`
when the existing shape and skin should be retained. These photographs
must show the same rest pose and have calibrated orthographic cameras. For reverse sides,
use the affected part from the material report to request an isolated lining.
Compare the rebuilt candidate with the preceding build on the same action and
on views withheld from construction. Check hands, legs and garment openings
before using it. A covered face center predicts where to look for new paint.
The new reference and the rendered action establish its actual coverage.

When the local reconstruction has produced a validated fixed mesh/rig NPZ,
use `build --model <model.npz>` instead of `--views`. This keeps the exact
geometry, UV and skin across builds and actions. The NPZ fingerprint and
canonical source RGBA must match; reusing a model does not sign its visual,
physical, native or installation gates.

For an explicit offline vertex snapshot stream, add `--position-stream
<positions.json>` to `build --model`. The stream uses
`pet-position-stream-v1`, actor time, explicit `sampleMode` of `hold` or `linear`, and the frozen model's
exact vertex order. Preview, assembly and packaging retain its declared
SHA256. `hold` keeps the latest snapshot. `linear` brackets actor time and interpolates each world-position coordinate, clamping outside the supplied time range. This route provides no action playback
and its action acceptance gates remain blocked. Use a rigged or action-stream
build when the project needs action playback.

For explicitly authored geometry clips, the same `--position-stream` flag
accepts `pet-action-position-streams-v1`. Bind it to the exact `--model` SHA256
and declare the default action, bridge duration and each action's complete
hold/linear samples, duration and loop flag. Loop endpoints must close exactly.
The native action controller preserves actor/secondary time, interrupted world
trajectories and drag release/resume. Bridges continue both outgoing and incoming
trajectories with a quintic weight whose first two endpoint derivatives are zero.
Interrupting a bridge retains its moving trajectory. Authored hold/linear knots
keep their own continuity limits. The preview seeks individual authored clips.
Outfits with matching action IDs, durations, loops and default action preserve
phase through an atomic appearance swap using their own vertex orders. This
does not interpolate vertices between different outfit meshes. Read
[project-contract.md](references/project-contract.md).
Authored geometry and C0 routing do not sign natural dynamics, contact,
collision, C2 transitions or production presentation.

For grounded linear geometry, use the offline
`continuous_geometry.linear_grounded_partition` API described in
[project-contract.md](references/project-contract.md). It derives actual sole
contact switches and a common actor/rig placement. Insert those switches in
the authored stream and verify the resulting floor and collision paths.
Keep jumps and other airborne segments explicit.

For geometry expressions on a world-position stream, explicitly declare
`morphMode: "skinned-rest-delta-v1"` in the stream and include the matching
same-clock column-major `jointMatrices` in every sample. The renderer adds
each rest-space morph delta after rotating it by the model's skin weights
and these matrices; the streamed base positions stay authoritative. Linear
sampling interpolates both base coordinates and matrix entries between the
same two samples. This defines a linear deformation field, not a new SO(3)
motion or a collision certificate. Existing streams without this declaration
retain their previous material-expression behavior.

Position-stream samples can also carry an `expression` map. Native playback
and preview sample it on the same actor clock as the position and matrix
packet, using the declared hold/linear mode. Missing channels are zero.
Use normalized `[0, 1]` weights; `eyeYaw` and `eyePitch` accept `[-1, 1]`.
Nearby pointer gaze takes priority and leaving its region resumes the stream.
This plays authored expression samples while the stream's action-routing
gates remain separate.

For explicitly authored undersides, a frozen model can supply per-corner
`back_face_uv` and per-face `back_known_faces` into its material atlas. Follow
the underside contract below and retain generated-image provenance separately
from observed fronts. Undeclared backs remain unknown.
For `build --views`, an approved, near-opaque plain reverse swatch with a
registered `targetFrontLayer` can also cover adjacent unbound faces in its
original bounds. Inspect `inferredSwatchReuse` in the back-material report.
Faces claimed by competing swatches remain unresolved.

For reconstruction with separate physical parts and fine source artwork,
read [layer-contract.md](references/layer-contract.md). Use the generic array
kernels with private source/rest specifications. Keep material observation,
semantic ownership and inferred mechanics distinct.
When a sleeve moves away from the waist, check the exposed cloth from both
oblique sides. For translucent costume projections over moving limbs, bind
`opaqueBackingOwners.partKinds` to the arm and leg kinds declared for this
character. Check the full action with the arms raised and lowered against
light and dark backgrounds at the actual desktop size.
The same contract documents the optional affine-chord noncoplanarity kernel;
retain all unresolved collision candidates for native CCD.
For thin or coplanar static contact, the contract also documents exact
binary64 segment/triangle classification and a complete-candidate static
mesh adapter. For mesh assembly, use the documented triangle topology audit
to check vertex links as well as edge incidence and winding. Keep static
contact, topology and continuous motion separate.

The image-generation tool is called by the active Codex session. Local scripts perform deterministic processing; they do not call a paid model API. If the tool is unavailable or returns no image, preserve the pending request and report that specific blocker. Bound retries by the user's agreed generation budget and stop repeated attempts on an unchanged failure.

## Preview and install

Use the bundled read-only local preview for the exact build revision. Its HTTP surface serves preview resources only; generation and recovery run through the conversation and CLI.
For an assembled build, switch outfits in the preview to compare their geometry and motion at the same yaw.

Run `audit-appearance --project <directory> --revision <revision> --outfit <id> --action <id>`
to inspect disconnected visible pieces at several points in an action. Repeat `--yaw <degrees>`
and `--time-ms <milliseconds>` for a specific artifact, or use `--samples <count>` for evenly
spaced times at each angle. Review the captured PNGs and the local report. Recent builds can
identify the triangles contributing to each piece and locate visible surfaces with missing
paint, including areas connected to the body. For an affected owner, use the peak source
time, facing direction and evidence image to choose the next material input. Builds
without material provenance report which checks remain unassessed. Exit code 0 means
both sampled checks passed, 2 calls for review, and 1 indicates an execution error.
Inspect the motion, anatomy and timing in full playback.
For a transient defect in an uploaded dance, add `--source-exposures` with one
or more explicit `--yaw` angles. This checks every frozen source exposure at
those angles, including holds and the terminal key. The local report records
the source clock, observed totals and a limited set of linked image witnesses.

Read [codex-target.md](references/codex-target.md) before binding or installing. Keep **CharacterId** separate from **HostId**. Bind the selected visible host without changing its identity. Keep companion gallery packaging separate. When the user requests a local picker entry, follow the V2 card steps in the target reference. Do not use cloud Pets lifecycle tools.

Use `inspect-host` to read the selected visible host. For pre-install native
review, run `review-native --project <directory> --revision <revision> --host-id <host-id>`.
Add `--outfit <id> --action <id> --full-action --turn-once` to play the
complete action in the host, turn through 360 degrees on the action clock
and wait for idle to resume. For fixed views, omit `--turn-once` and
repeat `--yaw <degrees>` for each complete playback. The receipt includes
the last displayed source frame, camera angle and return to idle.
The original native sprite must be visible. Exit any existing custom player
using its documented stop procedure first. The command temporarily presents
the frozen export, reads the actual window, and restores the original sprite
on exit. Use `--seconds` to set the review duration or Ctrl+C to end early.
Use `--action` and `--outfit` to select a specific case. Local JSON observations
go to `evidence/<revision>/native-review/`. Review recorded behavior for each
claimed gate before attaching that evidence to the ledger.

After the requested scope passes its checks and actual visual review, package the frozen build, install within the user's authorization, retain a rollback version, and verify the installed host. Record browser, native, installed, and user-acceptance evidence separately. If host connection fails, preserve the candidate and report that installation remains pending.

Use `record-evidence --project <directory> --revision <revision> --gate
<quality-gate-id> --status <status> --evidence <review-file>` to attach a
completed review to that frozen build. Find gate IDs in its
`evidence/<revision>/quality.json`. Repeat `--gate` when the same review
explicitly covers several gates. Record `userAccepted` separately using the
user's saved decision.

## Delivery

Implement directly and run meaningful checks for known failures and actual
behavior. Do not use TDD or a Red/Green ceremony. Before showing an original
test character, explain that it is an original technical demonstration and
which capability it exercises; keep its results separate from the user's
character and acceptance.

Report the private project path, preview/build revision, actual installed revision, checks completed, and any remaining action. For a partial or failed run, state the next resumable step. On local regeneration, keep the usable installed revision until its replacement passes. Do not claim full pet completion from a contact sheet, local frame, structural check, or package alone.
