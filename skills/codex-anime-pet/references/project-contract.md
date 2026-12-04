# Private project and recovery

The CLI's installed schema and `--help` are authoritative for exact field and flag names. This document specifies the behavior the skill must preserve.

## Storage

Initialize each project in a repository-external directory selected by the user or the CLI. Keep source images, motion videos, generation requests, tool outputs, build revisions, visual evidence, logs, installation receipts, and rollback files there. The publishable skill contains only code, instructions, and generic runtime assets. Do not copy private art into the skill, a source repository, a public example, or package-validation fixtures.

Use stable CharacterIds for creative identities, outfit IDs for their appearances, and action IDs for motions. A project's Codex HostId is a deployment binding. Neither changing character art nor naming a project changes the host identity.

The project starts with one Q-style 2.5D character and one outfit by default.
The user selects the number and designs of any additional outfits. Each outfit
has its own frozen canonical rest source and identity feature map.
Do not transfer another outfit's hair, face, cloth details, or model coordinates
to fill a missing feature. Motions within an outfit use the same frozen idle
model, rig and material atlas. Review the start, held poses and exit of each
motion against the idle hair and garment texture.

For standing idle with registered eye apertures, author the eyelid material
from the same front image and use `eyelidClose.renderMode` of
`source-compression-v1`. Inspect the open, closing and closed eye at desktop
and export size. This mode closes the eye paint without folding the eye mesh.

Use `painted-closure-v1` when the outfit has authored closing and closed eye
paint. Set `ownerId` to the face part and `regions` to a single normalized
front-image rectangle. Supply the local PNG as `textureURL`, relative to the
descriptor, and its frame count as `samples`. Stack equal-height RGBA frames
vertically from open at the top to fully closed at the bottom. Leave the open
frame transparent. Store the other frames as premultiplied replacement paint,
with alpha marking the changed pixels. The renderer interpolates consecutive
frames on the actor's blink clock and composites them over the registered
front chart. It retains the base alpha, silhouette and skin geometry. Review
the opening and closing through the full idle loop and check oblique angles
where the front chart is visible.

`assemble --outfit OUTFIT=REVISION` accepts repeated mappings, selects the first
as default, and registers a new multi-outfit candidate with per-outfit scenes.
Existing build revisions and acceptance evidence remain separate.

`build --views SPEC` consumes an explicit registered-view descriptor while
retaining the front descriptor/mask for rig binding. Each view names an imported
`referenceId`, a `view`, absolute `ownersPath` and `ownersSha256`, a camera,
and optional `ownersRemap`; the document supplies `bounds` and optional
`resolution`. Read the installed multiview implementation for its camera
schema. All source views must be the same character and outfit, with original
sample values preserved. Mirrored camera parity and unseen anatomy remain
declared inferences. A watertight silhouette hull does not establish correct
anatomy, hidden concavities, shared rest poses, or accepted animation.

To add exterior paint to an existing reconstruction, put the additional
registrations in `materialViews` alongside `views`. Each has the same reference,
camera and owner-mask fields as a reconstruction view. Use a distinct source
image of the character in the same rest pose for each registration.
The builder projects these images onto fully unpainted, visible triangles and
fills unresolved texels in partially painted charts from visible, opaque samples of the same part.
The source footprint must lie inside one opaque part. A triangle with no
prior part assignment needs matching evidence from two distinct directions.
The original geometry, skin, and part assignments are retained. The build report
lists whole triangles bound to each image under `supplementalExteriorFaces` and
individual samples under `partialMaterialSourceTexels`. Partial chart recovery
preserves existing paint, sampling coordinates and alpha.

For a view with a locally uncertain silhouette, an optional
`silhouetteTolerancePath` and `silhouetteToleranceSha256` register a
grayscale PNG at that source's resolution. Each value is the outward
allowance in source pixels for that view's silhouette constraint. Use zero
where the silhouette is reliable. The build freezes the map in the recipe.
Source visibility and paint sampling still use the original RGBA.

The `registrationAudit` in `multiview-report.json` traces canonical foreground pixels
through the registered cameras. Read `frontSampledPixels` alongside `frontForegroundPixels`.
The per-view `soleVetoBeyondTolerancePixels` and `witnesses` locate details that one
view alone would cut away even after a two-pixel allowance. Check that view's camera,
pose and crop against the original. Use `prepare --kind missing-surfaces --surface-target`
with a specific view or isolated lining to request a replacement from the original design.

When an action exposes a reverse surface, register an image of that isolated part
as a `surface` reference for this character and outfit. Add a `backMaterials` list
to the views specification. Each entry names its `referenceId`, `ownersPath`,
`ownersSha256`, positive `ownerIds`, an orthographic `camera` and `bounds`
as two XYZ corners in the same reconstruction units. The camera must describe
the isolated material image. The registered owner mask uses that image's pixel grid.
Generated images retain their character-source ancestry. Directly uploaded artwork
can also supply inferred lining. Set `materialKind` to `observed` only when an
uploaded or linked reference actually shows the reverse of the part.

If two fabrics share one skinned owner, add `targetFrontLayer` to the back
material entry. Register the canonical front image's `referenceId` and
`sourceSha256`, the layer mask's `maskPath` and `maskSha256`, and its positive
integer `label`. The mask is an integer NPY image on the original front
pixel grid. Use zero for unknown pixels and supply its path relative to the
views specification. The compiler checks the selected label against visible
owner pixels, tests the projected footprint and depth of each candidate
triangle, then tests that triangle against the reverse image. This allows
an apron and the skirt behind it to keep separate lining within one rig owner.

The build freezes the source and mask in its recipe. The `backMaterials` report
lists the affected faces by owner. Reverse paint has its own RGBA atlas and
per-corner coordinates. Inspect the garment opening in motion, the original
front, and unregistered parts from both oblique directions before installation.

The view specification can give `chartExtensionDistance` in reconstruction
units. Within partly visible triangles the compiler extends nearby sampled
colors. On adjoining unseen faces it samples the perimeter of an observed
triangle reached within that distance along the face adjacency graph.
The material report counts extended faces and texels separately. Zero
retains the original diagnostic material for these gaps.

For a registered multiview mesh, automatic skinning checks isolated islands
whose assigned part lies far outside its area in the canonical owner map.
A neighboring vertex and face must both support the same replacement part.
Automatic skinning also checks a shared vertex when its entire ring of faces
belongs to a different skeletal branch. A change requires visible, opaque
source samples from two separately angled cameras. The multiview build report
records the number of corrected vertices in `independentlyConfirmedBindingVertices`.
Existing artist binding specifications take precedence.

An author can articulate a root-bound foot with `footSkinBindings`. Map its
numeric owner ID as a string to `{"chain":["leftHip","leftKnee","leftAnkle"],"distalWeight":0.35}`,
using the character's actual joint names and a strength selected in motion.
The joints must be successive parent and child. The binding follows the
connected, painted foot surface and preserves its attachment to other parts.
A frozen model retains the resulting weights. Rebuild the registered views
to change this setting.

To smooth skin weights locally, specify `bindingWeightRegions` as pairs
of lower and upper XYZ corners, normalized in the same rest coordinates
as joint positions. Vertices outside the boxes provide fixed boundary
weights. Authored seam constraints apply after the regional solve.
For an explicitly labelled part that pulls on its neighbor, use an object
with `bounds` (the same list of boxes) and `anchors`. Each anchor supplies
its numeric `owner`, a `joint` name, and a single rest-space `bounds` box.
Only matching vertices inside the selected region receive the joint target.
An optional positive `fidelity` sets how strongly the solve retains its
starting weights.

When a moving limb uncovers a copy of itself in the standing artwork, check
the underlying surface at the intended display size. `frontActionHiddenFaces`
maps an action ID to the original triangle indices that can be removed at a
front-facing camera angle. Check the silhouette for newly exposed holes.

For triangles that support the silhouette, `frontUnderpaint` accepts a
descriptor-relative RGBA PNG in `textureURL` and a list of `layers`. Each
layer names its expression `weight`, its `actions`, and its `faces`. A face
entry has its original triangle index in `face` and three normalized corner
coordinates in `uv`. Each triangle belongs to one layer. Stack equal-height
front and back material tiles vertically. The corner coordinates refer to
one half of the atlas. Alpha controls how much of the replacement color to
apply as the limb moves away. The triangle keeps its original opacity and
depth. Drive the weight on the action's timeline and check the moving edge,
the fully uncovered surface and the return to the standing pose.

For registered direction-specific paint, a build descriptor can include
`directionalPaint`. Set `textureURL` to a descriptor-relative RGBA PNG.
Provide `tileSize: [width, height]`, `columns`, and `sampleCount`. The
first tile faces front, and clockwise views at equal angular intervals follow
in row-major order. Each tile covers `projectionBounds: [left, top, right,
bottom]` in the same rest-projection coordinates as the scene. The bounds
default to the scene's render bounds or full source dimensions. Native review
yaw turns the character. With a forward-facing paint anchor, a review yaw of
225 degrees displays the 135-degree atlas view. Convert with
`(360 - yaw) % 360` before comparing a screenshot with its source tile.
A turning `anchorJoint` also contributes its current heading.

`frontFadeDegrees: [start, end]` controls the blend around the front
direction and defaults to `[0, 20]`. Inside the start angle, existing
front material takes precedence. Unpainted faces can use the registered
view across the turn. Set `frontFadeDegrees` to JSON `null` to use the
registered paint at every angle. Tile alpha controls color coverage. Set
`matte: true` when that alpha also describes the intended visible coverage
on the mesh. An optional `anchorJoint` selects the named joint's forward
direction, and `excludeJoints` limits paint on vertices influenced by the
named moving joints. The compiled scene registers the atlas and its hash,
which stay with its outfit during assembly, preview, export, and native review.
Check both sides and the full turn while the outfit performs its actions.
At desktop size the renderer filters the paint over the area covered by a
screen pixel. Samples stay inside the selected view and expression strip.
Check fine linework at the intended display size as well as at export size.

A directional matte that paints the same line on both sides of a surface
can expose a duplicate of the line when a joint tilts. In
`directionalPaint.surfaceDepthBands`, give the material `owners`, tile row
`top`, row count `height` and a positive `tolerance` in model units. Each
build rasterizes the nearest rest surface of the named group in every
registered view. A surface behind it by more than the tolerance cedes that
part of the matte. If the bottom of the registered region crosses visible
paint, extend the depth band and set `bottomFeatherRows` to the number of
tile rows over which the rear surface can gradually reappear. Review the
seam and the same poses from both sides.

For detailed source charts that break up at desktop resolution, list their
owner IDs in the descriptor's `filteredMaterialOwners`. This filters the
source colors over the projected pixel footprint with alpha-weighted samples.
The center texel supplies the silhouette coverage.

When a single eye or seam is in a different position in two adjacent
drawings, add a region to `directionalPaint.viewCorrespondences`. Its
`fromSample` is the lower atlas index. Measure `displacement` as the
matching feature's coordinate in the next sample minus its coordinate in
the first, in tile pixels. Use nested XYXY rectangles `innerBox` and
`outerBox` around the feature. Both views move to the intermediate
position inside the inner rectangle, and the correction fades to zero at
the outer edges. Check both endpoints, the half-angle, and the same eye
while blinking. The depth lookup uses the original projected coordinates.

New projects use `bidirectional-flow` when compiling a registered directional
atlas. Older projects can select it through `directionalPaint.interpolation`.
Set this field to `linear` for a character authored for straight crossfades.
The compiler measures motion in both directions from neighboring neutral
tiles, including the last-to-first pair. It stores the result in a separate
texture so the original color and expression atlas keeps its sampling grid.
The renderer aligns the two drawings before it blends them. Authored
correspondences take precedence within their regions. Check moving hands
and any surface that first becomes visible during the turn. A feature
already duplicated in a source tile needs repair in that drawing.

If an underlying shell projects a second copy of a hem into a gap,
check the source drawings and render the shell and cloth separately.
Use a `directionalPaint.surfaceCutouts` band when they show that the
selected shell surface should be invisible throughout those tile rows.
Set `owners` to its mesh owner IDs, `facing` to `front`, `back`, or
`both`, and `top` and `height` in view-tile pixels. The cutout applies
to matching fragments in the regular material and backing draws. Check
the original hem, feet and nearby negative space across the whole turn.

A moving part can also leave its painted silhouette on the body underneath.
Use `directionalPaint.cutoutMask` for a silhouette whose shape varies by
view. Set `owners` to the receiving surfaces, and `textureURL` to an
8-bit grayscale PNG. Each view occupies the full paint-tile width and the
rows from `top` through `top + height - 1`. Pack these strips in the same
grid as the paint. White removes the projected surface, black preserves it.
The renderer samples neighboring masks at the same registered coordinates
as their drawings and clips above `threshold` (default 0.5). Review the
moving part's own material and silhouette during the original action.

For a sleeve edge left behind during a turn, compare the lowered and raised
arm at the same angle on light and dark backgrounds. Trace the stray paint
to the surface carrying it. Restore clothing from the registered neighboring
drawings where the sleeve used to cover the body. Clear the leftover alpha
where those drawings show open space. Check the moving cuff and the hair
tips on both sides of the turn, including angles between the registered
drawings.

For a silhouette that covers additional surfaces near a particular angle,
set `cutoutMask.overlay.owners` and `overlay.visibility`. Supply an RGB PNG
or a fully opaque RGBA PNG of the same dimensions. Red holds the base mask and green holds the
registered silhouette for the overlay owners. Visibility blends the two for
those owners, starting from zero on owners without a base mask. Its
`[degrees, weight]` samples use the directional atlas bearing, including
its anchor joint. Use strictly increasing angles from 0 to 360, equal
endpoint weights, and weights from 0 to 1.

When a small painted detail doubles between two views, a silhouette matte
can carry a local `directionalPaint.viewMaterialBlend` correction. The
renderer moves the selected pigment horizontally over its backing while
preserving the original alpha. Exact registered angles retain their paint.

- Give `outerBox` and `innerBox` in tile texels as
  `[left, top, right, bottom]`. The correction fades between the boxes.
- Use five increasing `keyRanges` pairs for normalized red, green,
  red minus blue, green minus blue, and blue minus red. Their soft
  selection weights multiply. Inspect the nearby skin, hair and fabric
  when choosing the ranges from the actual reference colors.
- Each `samples` entry gives a `fromSample` tile index and a signed
  `horizontalShift` in texels toward the next tile. The last index wraps
  to zero. `displacementRows` specifies where the shift starts and
  reaches full strength along the tile's vertical axis.
- Set `coverageRange` to the two pigment coverage levels that start and
  finish the blend. `phaseFeather` is the fraction of the interval at
  each end over which the adjustment fades, from greater than zero to 0.5.

If a moving part has its own front and back material, add its mesh owner
to `directionalPaint.excludeOwners` to keep the whole-body drawing off
that part. The renderer uses the triangle's declared material owner for
both this exclusion and the cutout mask. A body triangle joined to a
tail vertex can retain its body paint while the tail uses its own UVs.

When opposing drawings give a moving part incompatible silhouettes, a
skinned rig can bind a sparse `surfaceMorphs.channels` entry with
`indices`, local XYZ `deltas`, and an optional `viewVisibility` curve.
Use the same closed sample format, measured in camera yaw. This curve
sets the channel weight before skinning, so the part still follows the
motion of its bones. Register the indices against the input mesh with
`surfaceMorphs.modelSha256`. A frozen build rewrites that hash to its
packaged mesh so its recipe can be replayed. Check the intermediate
turn as well as the registered angles.

When adding an action to an existing outfit, start with that outfit's
complete descriptor and keep its material, occlusion, and morph bindings.
Review the added motion against the outfit's existing idle at the transition.

If translucent foreground paint masks a limb in motion, list the limb's
material owner IDs in `opaqueBackingOwners`. The renderer draws opaque
texels from those moving surfaces at their actual depths, then composites
the front material over them. Check the same crossing on light and dark
backgrounds, including the space between separated limbs.

To reuse a recipe for another character, set `opaqueBackingOwners` to
`{"partKinds":["arm","leg"]}` when those are the kinds in its part map.
The compiler selects every matching part and writes its actual numeric owner
into the frozen scene. Use the kinds registered for the current character.

For a frozen skinned mesh with gaps in side or rear views, register inferred
surfaces in a trailing triangle range. Set `inferredCoverageFaces.range` to
`[first, endExclusive]` and `fadeDegrees` inside that object to the two
absolute yaw angles where the coverage begins and reaches full opacity.
These triangles use the directional matte and their own depth pass. The
registered mesh then takes priority wherever it draws. Review the transition
between angles and check moving poses for isolated fragments.

If a translucent edge in the main material exposes a painted lining, set
`inferredCoverageFaces.compositeBehind` to `true`. The renderer resolves
the lining at the current window size and composites the visible foreground
over it once per pixel. Opaque cloth and uncovered background retain their
own color and alpha.

An underlying garment that stays visible through a gap at any yaw can use
`inferredCoverageFaces.liningRange`. Give its triangles their own cloth UVs
and place them at the end of the coverage range. The renderer draws that
subrange at full material opacity as the character turns. The preceding
triangles keep their angle fade and optional arm-lift response. Check the
armpits against both light and dark backgrounds as the arms move.

When source views show a lining only during part of a turn, set
`inferredCoverageFaces.viewLining.firstFace` to the start of that final
section within `liningRange`, and enable `compositeBehind`. Its
`visibility` is a sequence of `[yawDegrees, opacity]` pairs spanning
0 through 360 degrees. Give both endpoints the same opacity. The renderer
interpolates between samples as the pet turns. Verify the filled region
and nearby open space at the actual desktop window size.

If a resting sleeve hides the shape and design of the torso, give the
underlying garment its own UVs and set
`inferredCoverageFaces.revealUnderRaisedArm` to `true`. This pass uses the
garment material with the left or right lift weight from `raisedArmBand`.
The registered body draws over it wherever it already supplies visible
paint. Compare the lowered and raised poses with the same viewing angle.

If synthesized intermediate views flicker, the build can align and filter
neighboring views offline using OpenCV and SciPy. Add a `stabilization`
object to `directionalPaint`. Its `sourceSamples` array lists the zero-based
tile indices of the original drawings. Those tiles stay exact. An optional
`editableMaskURL` points to a tile-sized 8-bit grayscale image relative to
the descriptor. Black protects a region and white allows the full filter.
The build writes the result to its texture and freezes that texture in the
recipe, so rebuilding the recipe does not apply the filter a second time.

To revise a small area of a previously reviewed atlas, use its frozen PNG as
`textureURL` and supply `directionalPaint.reviewedPatches`. Each entry has a
descriptor-relative `textureURL` for an aligned RGBA atlas and a `maskURL`
for an equally sized 8-bit grayscale PNG. White (255) copies all four
channels, including transparent pixels. Black (0) retains the previous
pixel. Apply the mask to the intended view and expression rows. The build
applies patches in list order after stabilization and hidden-eye processing,
then stores the finished texture in the frozen recipe.

For a donor image containing overlapping parts, supply its aligned semantic
labels in the patch's `ownership.source`, with the relative NPY `url` and
`sha256`. Register the labels using the same transform and nearest-neighbor
sampling. Set `ownership.target` to `"rest-mesh"` to project face owners into
the registered neutral tiles. For expression strips, use an aligned target
label map in the same format. Keep the donor's labels with its image. An incorrect label
can authorize an incorrect write. The default `reject` policy reports the
first conflict. With `"policy": "isolate"`, the compiler preserves the
existing atlas in disputed regions and writes `directional-ownership-report.json`.
Positive labels identify known owners. Zero and −1 are unknown. Clearing
existing paint also checks ownership unless the registered patch explicitly
sets `allowMatteEdits` inside `ownership`. For a view whose visible layers
differ from the rest mesh, register its visible target labels.
Use the report to locate materials that need another source or a corrected mask.

When `surfacePartBindings` splits corners along a shared mesh edge, the
compiler reconciles the skin weights of adjacent corners belonging to the
same known face owner. For an actual seam joining differently labeled parts,
`"materialSkinSeams": [{"owners": [2, 3]}]` registers their shared edges.
Use optional `bounds` in rest XYZ coordinates to limit the registration.
Include bounds when registering owner zero. Layers which only overlap in
the camera view can keep moving independently.

For an eye, hair edge, or clothing detail that appears twice between
registered views, use `python -m petgen.turn_paint recipe.json --texture
patch.png --mask mask.png` from the skill's `scripts` directory. The recipe
supplies an atlas, a destination box, two RGBA sources with matching
source/destination control points, and a grayscale visibility mask in the
box's coordinates. White selects the first surface and black the second.
An optional coverage mask confines the edit. Use the resulting atlas and
binary mask as a reviewed patch. Inspect the intervening angles with the
same blink and gaze poses used by the character.

When the angular paint covers the eyes, add an optional `eyelidBand` with
`top`, `height` (in tile pixels) and `steps` (the number of painted
closure levels after fully open). Append one grid of cropped horizontal
strips for each level below the full-size open grid, in matching view
order. At full closure the renderer uses the last grid. Intermediate
weights blend adjacent levels using the actor's blink or eyelid channel.
The open grid supplies silhouette alpha at every level.
Set `directionalPaint.hiddenEyeSamples` to the indices of views where the
artwork shows neither eye. For those views the build copies the neutral
paint to every blink and gaze strip. This keeps hair and accessories still
when an occluded eye blinks or moves.

For authored gaze in the angular paint, provide an optional `gazeBand`
with tile-pixel `top` and `height`. Append four strip grids after the eye
closure levels, or directly below the open grid when there are no closure
levels. Store negative yaw, positive yaw, negative pitch and positive pitch
in that order. Each grid uses the open view's registration. Preserve its
colors outside the exposed eyes. Pointer gaze blends the eye poses, and
authored closure then covers them as the actor blinks.

For a registered matte that covers the entire visible character at every
supplied angle, `transparentOutside: true` extends the matte as transparent
past its projection bounds. This prevents geometry outside the artwork
from reappearing in its base material. Excluded limb joints retain their
own materials. Leave this option off for a cropped detail atlas.

When raising an arm reveals clothing or hair concealed in the neutral pose,
add a `raisedArmBand` to `directionalPaint`. Its descriptor-relative
`textureURL` supplies the registered RGBA views of the exposed surface,
with the same tile grid as the neutral atlas. Preserve the neutral pixels
outside the reconstructed area. Set `top` and `height` in tile pixels,
`torsoJoint` and two `handJoints` by rig name, and `liftRange` to the
start and end of the blend in model units. The renderer measures each wrist
in the torso's local vertical direction against its rest height. Each side
therefore reveals its own paint as the hand rises. The build stores the
cropped strips in the frozen atlas for packaging and replay.

For registered models whose separately rigged limb shells leave open cuts
in the body, run `pet.py close-limb-cuts --model detached.npz --reference
uncut.npz --owner 4 --owner 5 --output body.npz`. Supply the actual removed
owner IDs. The retained binding faces must have their original order and
rest coordinates. The command continues the garment surface and skin from
its boundary, checks the closed topology, and writes a new model for
`build --model`. Its material is inferred. Check the exposed garment in
the lifted poses and provide registered paint where its design is visible.

If a single moving leg shows two sock outlines or two shoes, inspect the
individual leg against the registered side drawing. A side mask can contain
both overlapping feet. Trace the near foot alone and use
`petgen.section_volume` to build closed sock and shoe cross sections from
front and side contours. Give the toe, heel and outer side their own
material regions. Check that each shoe has one toe and still meets the
floor throughout the dance.

For a motion retargeted onto a different head or hair silhouette, run
`python -m petgen.wrist_clearance --help` from `scripts`. The authoring
command takes the uncorrected clip, its source observations, a rig and a
binding that identifies the arms, head surfaces and reviewed motion spans.
It fits reachable wrist positions for outward gestures and preserves
source hand-to-face contacts. To fit against the current outfit during
each build, put the binding in the action's `wristClearance` field. The
compiler uses that action's selected actors and original timestamps.
For a mapped shoulder–elbow–wrist chain, builds also record
`wristReachPreflight` in the motion reference report. It compares reliable
high-wrist observations to the final posed head geometry. A registered
source head top takes precedence over the eye-distance estimate. Inspect
the listed source frame IDs at the intended camera angles to check the
whole palm and cuffs against the hair.
An optional `additionalViewYawDegrees` list adds reviewed camera
angles, for example `[-22.5, 22.5]`. Angles are finite and each must
select a different view after wrapping full turns. The front view keeps its score
and custom raster input. The added views rasterize the same posed head
from the renderer's yaw axes. The fitter ranks reachable wrists across
these views after checking the same outward-gesture and face-contact
criteria. Omit the field to keep the front-only fit. Review the added
angles against the source action, including occlusion that belongs to the
gesture and the motion between tested views. Select views for the shot
where the wrist is intended to be visible.
Check the painted frames again after temporal smoothing and any local
rotation overrides. Both can change the visible palm area at individual
angles.
To freeze an already reviewed fit, use the standalone command's output
as `sourcePoseCorrections`. To refine a few frames of an automatic fit,
include both fields. The compiler applies the reviewed local rotations and
expression weights after wrist fitting, only on the named source frames
and joints. Review the full clip against the original.

When a gesture requires a different reach, a `sourcePoseCorrections` row
can also include `localPositionDeltas`. Map each adjusted non-root joint
name to a three-component delta in model units, expressed along its
parent's local axes. FK adds the delta to that joint's bind offset before
applying the parent's rotation. Child offsets and joint rotations keep
their own values, so moving a wrist carries its palm and fingers without
scaling their local transforms. Omit a delta to use the bind offset for
that joint. Held exposures inherit their observed correction. Continuous
source spans interpolate the offsets at the same clock as the rotations.
Use the existing root translation field for whole-body movement.

Use `motionOverrides[].sourcePoseStretchChildren` when the painted surface
also needs to follow the change in length. Map a skinned joint to its
direct child, such as a shoulder to an elbow. Only vertices weighted to
that joint receive axial scaling. The scale comes from the child's position
delta projected along the bind bone axis. The rotations and translations
used for FK remain rigid, and subsequent bones scale only if selected.
Exclude the wrist and finger joints to preserve the original palm size.
Motion-reference reports identify the fixed-length fit metric as measured
before authored corrections and report the signed length changes and their
source-frame counts by joint in model units.

To measure how much of a skinned palm survives the hair and clothing
occlusion at a particular pose, open the frozen preview with
`&jointWeights=leftHand,rightHand` appended to its query. Supply the joint
names from the scene. Red, green and blue encode the interpolated skin
weights for up to three joints in the supplied order. Pose, angle, material
alpha and depth passes match the ordinary preview. At the same frame and
canvas size, compare the visible high-weight regions with the fingers and
cuffs in the painted view. These measurements require a rig with weighted
palm geometry.

## Durable handoff

Record the chosen style, input files and hashes, character/outfit grouping, supported action coverage, generated request identities, real output files, build revision, check results, preview revision, installation receipt, and next unresolved scope. Preserve failures with enough context to resume them.

`prepare` determines the next required generation or construction work from current inputs. Codex reads that request and calls its image tool. `attach` binds the real returned file to that request. A request with no returned image stays pending or failed. Never attach a reference image as a generated output to make a stage appear complete.

`prepare --image-reference ID` selects exact reviewed or uploaded images for
the request. Repeat it in order, with the primary design first. Use the
approved canonical reference first when rebuilding missing views, semantics
or motion against revised artwork. `prepare --kind canonical --heads-tall N`
records a target standing height in head lengths. A head runs from skull
crown to chin, and standing height runs from crown to sole level. The
target and selected image order belong to the request identity, so revising
them creates a new request with its own reviewed outputs.

Persist generation results immediately after the tool returns. On resumption, run `status`; reuse completed artifacts whose dependency hashes still match. Continue the first missing or changed stage. A stopped conversation leaves a resumable project; it does not leave an autonomous image-generating worker running.

For local artwork derived from an imported source, use
`import --file FILE --role surface --origin derived --source-reference ID`.
Repeat `--source-reference` for each imported ancestor. A view cropped from
an attached turnaround sheet can reference the sheet's imported ID.

## Local regeneration

Create a new candidate revision for changed inputs or user feedback. Reuse accepted work whose dependencies are unchanged:

- One action: rebuild that motion, affected entry/exit transitions, related interaction checks, and runtime package.
- One outfit: update its model and dependent motions; reuse other outfits.
- Character proportions or identity: update affected models and their dependent actions.

Keep the current installed version available until the replacement passes. Record inferred hidden surfaces as authored output with their references; preserve original inputs unchanged. Automatic completion of missing surfaces is part of the workflow, while the actual image and complete animation still require inspection.

## Evidence

Keep structure/build validity, full continuous action quality, transition/input behavior, browser preview, actual Codex presentation, installation verification, and user acceptance distinct. Report only gates actually exercised for the exact revision. A failed native connection cannot be replaced by a successful browser preview.

For each outfit, require standing idle, the actions the user requested for it,
16 directions and the controller's actual reachable edges. Idle alone has no
action-to-action edges. Review each imported action against its reference
through the complete timing and contact path. Report 60 Hz idle samples,
1080p preview/output and real native display cadence as measured separately.

Use `quality.complete_coverage` to propose missing items as unrun and let the
project owner persist that correction. `quality.installation_readiness`
rehashes evidence and requires complete coverage plus all structure, visual,
and native gates passed. Installed gates describe post-install observations;
they cannot be prerequisites for installation. `userAccepted` stays separate.
Assembly adds its own gates while retaining per-outfit evidence; checking one
default appearance does not sign the other appearances.

Keep requested actions separate from executable actions. Read each frozen
scene's real motion library to inventory runtime availability, then use
`quality.apply_capabilities(required=..., executable=...)` to retain requested
but unavailable actions as blocked entries with their concrete missing model
or binding reason. Each project builds one primary character with one or more
outfits. The first reference import can set that character ID. Legacy project
status uses the primary character and old revisions remain readable with `check`
and `preview`.

Assemble and export single-character builds. A named solo performance uses the
selected outfit's standing mesh, rig and material resources. Its poses, motion
and expression timelines can differ. Previously authored duet packages remain
available for historical preview and rollback.

## Hair movement from registered views

For a character with individually visible locks, use the same `strandId`
on each matching `kind: "hair"` part during segmentation. Keep the signed
segmentation report alongside every owner map named by `--views`. Local
owner numbers may differ when the views declare an `ownersRemap`.

The build uses the canonical source and an independently angled source to
locate each visible lock on the mesh. It estimates the guide and thickness
from the observed volume, preserves shared joints at its boundary and bakes
fixed-length guide bones into the original action clock. Motion cuts reset
the guide. A compatible loop uses a repeating spring trajectory. The source
clocks, other bones and texture coordinates carry through the build.

An individually prepared matte can also be supplied in `hairVolume` with
schema `petgen-hair-volume-v1`. Each item in `strands` gives its `name`,
existing `rootJoint`, mesh `owner` and `views`, with the canonical image
first. Each view specifies `referenceId`, `sourceSha256`, `chartIndex`,
`maskPath` and `maskSha256`. Use a binary grayscale PNG, or a segmented
NPY with its integer `maskOwner`. For a cropped matte, `sourceRect` gives
its half-open bounds in original image pixels. Image-backed builds use the
cameras supplied to `--views`. The build records fitted and skipped strands
in `hair-volume-report.json` and freezes the sources, masks and camera
projections in the package for later `--model` builds.

## Binding weights on reconstructed surfaces

Set `bindingUnknownWeightContinuation` to `"edge-aware"` in a build descriptor
to regularize abrupt skin-weight changes on connected surfaces that combine
observed and inferred regions. The solve uses rest edge lengths, anchors the
observed weights, and preserves the influence limit. `true` keeps the original
weight-continuation behavior. Review the full motion for fused or incorrectly
labeled regions, which need correction in the source geometry or ownership map.

## Numeric motion references

Import the original using `import --role motion --file VIDEO` or
`import --role motion --url LINK`. The link importer uses yt-dlp and retains
the link and downloaded file hash in the private project. It retains the
available soundtrack for timing review. FFmpeg combines separate audio and
video streams when supplied by the host. `analyze-motion
--reference ID --output FILE` records native source frames. For a segment, use
`--first-frame` and `--last-frame` with inclusive, zero-based source indices.
`prepare --kind motion --motion-reference ID` includes the selected outfit's
accepted images and the one selected original motion. `attach` retains
numeric outputs as derived motion references with their source ancestors.
Receiving a derived output preserves the original request identity on resume.
The same immutable input may be imported for multiple outfit bindings;
each binding retains a distinct reference ID and its own provenance.

Assign a user-selected slug such as `dance.op` or `motion.stretch` in the
descriptor. Use `descriptor.motionOverrides` for `petgen-motion-reference-v1` 2D
observations. A joint direction missing between two reliable fits at most
100 ms apart is interpolated along the shortest planar rotation arc at its
source timestamp. Longer and unbounded gaps retain the previous or rest
rotation. New 2D builds hold each selected pose for its source presentation
interval, including variable-rate frames. Runtime samples report both the held
frame's source PTS and the advancing source clock. Explicit per-frame
observation indices can resolve a tracker near-tie.

For filmed motion, select `sampleMode: "source-continuous"` on the override.
The runtime interpolates local rotations and root positions on the source
clock and holds the final exposure. Entering a new performance from idle
finishes the entrance blend before starting the first source frame. Existing
observed clips and explicit `"hold"` retain frame exposure playback.

When a video cuts between shots, set `sourceSegments` to an ordered array
covering the complete selected range. Each observed segment specifies
`firstFrame`, `lastFrame` (inclusive source indices), and `actorTrackId`
or one `observationIndices` entry per frame. Providing both verifies the
chosen track for each index. Review the same dancer on both sides of each
cut and record the shot IDs on the observations. Fitting restarts at each
segment, so a fast camera change cannot produce intermediate poses. For an
empty span, use `mode: "hold-last"` to keep the preceding observed pose.
An empty lead-in uses the first observed pose. Each empty exposure keeps
its original timestamp and records the source ID supplying its pose.
A single-shot `actorTrackId` selection also covers empty frames this way.
Explicitly select the performer in each shot when the camera cuts.

For a branching joint whose side landmarks reverse order during a turn,
`aimChildren` can bind its in-plane orientation to one mapped direct child.
For example, a pelvis can aim toward the chest. The solver retains the last
orientation when that direction becomes unobservable.

For a chest with two tracked shoulders, set `aimSpans` to
`{"chest": ["leftShoulder", "rightShoulder"]}` to follow the slope of the
shoulder line in the image. The endpoints may connect to the chest through
unmapped clavicles. If either shoulder has low confidence or the two points
coincide, the solver falls back to the joint's usual child-direction fit.

Use `forwardLimbChains` for a shot with reviewed forward foreshortening, such
as a shoulder, elbow and wrist approaching the camera. Give the rig joint
names in anatomical chain order. Homologous chains share the shot's
observed extension estimate. When an elbow or knee points toward the camera,
its short projection can briefly reverse as landmarks overlap. The solver
uses neighboring observations of the same actor in the same shot to guide
the limb through that interval. It also limits unsupported axial roll on the
source clock and records the inferred joints. Depth sign, palm facing
and contact still need visual review. For a full-body shot with registered
ground and camera motion, `rootTranslations` accepts source frame IDs and
measured `xy` offsets in model units. An empty terminal exposure inherits
the last observed root position.

Resolve left and right by comparing the target rest joint locations with a
reviewed source pose. A target rig may name joints by image side, while DWPose
names them anatomically. Verify both shoulders and hips before reusing the
joint map across a clip.

For a front view with upper-arm faces registered in `frontContactUpperArmFaces`,
set `foregroundLeftUpperArm` or `foregroundRightUpperArm` above 0.5 on
poses where that arm passes in front of the hair or torso. Pair it with
`upperArmBehindLeftFace` or `upperArmBehindRightFace` on the same side to
keep the face visible through the arm and replacement sleeve draw passes.
The palm has its own `foregroundLeftHand` or `foregroundRightHand` switch.
For local occlusion within a front contact pose, a hair part can include
`contactLayerPrompts`. Each entry has the same box and point coordinates as a
part prompt. Give adjacent visible locks independent prompts. The normal
`segment` command records each strand on the canonical image with its parent
owner. The ordinary build reads `frontContactLayer` from the segmentation
report next to its owner mask. A prepared descriptor can also supply this
record directly with `sourceSha256`, `maskSha256`, and a relative `maskPath`.
The NPZ contains an integer `owners` array and boolean `masks` of shape
`(strandCount, height, width)` in source pixel coordinates. The compiled
recipe carries the original masks for rebuilding.

The compiler selects surfaces only where all contributing atlas texels match
opaque original artwork and lie inside one independently observed strand.
At runtime a selected, front-facing surface can cover an advanced limb only
at the pixels where that limb won the draw and the surface is nearer.
Actions retain their own hidden and rear layers. Ordinary depth determines
the order as either part moves through the other.

If lifting a sleeve exposes fabric hidden in the rest drawing, append the
missing sleeve geometry after the replacement hands. Register its left
and right half-open face ranges, in that order, in
`frontContactArmCompletions`. Each side appears in front view when its
foreground upper-arm switch is active.
For a sleeve that must stay connected throughout a front-view action, list
the compiled action ID in `frontContactArmCompletionActions`. Its registered
surfaces then follow the arm at ordinary scene depth. The foreground and
face-mask switches still control poses where that arm crosses other parts.

When known rear geometry crosses a front garment during a front-view
action, assign `frontOcclusionGroups` in the frozen model descriptor. List
unique compiled `actionIds` and two disjoint, nonempty sets of zero-based face
indices in `coverFaces` and `rearFaces`. Use the final mesh order and keep
both groups in the ordinary base, before registered upper-arm or hand
layers. Select cover faces from the garment paint and rear faces from the
geometry intended to pass behind it. In those actions at front yaw, the
renderer masks rear fragments where the posed cover has at least 0.45
material alpha. Cover and rear use the scene materials and honor
`frontActionHiddenFaces`. Face protection and sleeve and palm passes keep
their own coverage and ordering.

A front-only back layer can use `frontBackgroundFill` with one compiled
`actionId` and a half-open `faces` range ending at `frontContactFaces.underlay[1]`.
The renderer draws this suffix last at far depth, filling exposed background
pixels in that action. It omits the suffix from other actions and angles.

`obliqueContactActions` can opt compiled actions into depth-tested sleeve and
palm replacements at other view angles. When a pose enables a replacement
hand, the renderer uses its registered material and mesh in place of the
original hand surface. Replacement faces need complete material coverage.

When a tubular sleeve loses thickness at a bent elbow, register its cross
sections in the frozen model descriptor under `frontSleeveSkinRings`. Set
`actionIds` to the front-view actions that use the sleeve. Each entry in
`rings` supplies a contiguous `firstVertex` and `vertexCount`, the source-space
`center`, a unit `front` direction, and a signed `frontOffset` from the
skinned centerline. Use zero for a center on the skin binding. Supply the
four rig indices in `joints` in clavicle, shoulder, elbow, wrist order.
All vertices in a ring share the same skin influences. The renderer
skins the centerline and rotates each cross section through the elbow bend
while keeping its original diameter and material coordinates.

`analyze-motion --subject-region LEFT TOP RIGHT BOTTOM` restricts pose
estimation to a reviewed rectangle in the selected decoded frame range.
The right and bottom pixel bounds are exclusive. Observations are mapped
back to full-frame coordinates. Source timestamps, shot detection and
camera analysis continue to use the original frames. If no detector box is
found in the region, an estimate over the crop enters the observation
as `full-frame-inferred` and requires explicit actor selection and review.

### Wrist visibility for new observed motions

New `analyze-motion` observations record
`retargetDefaults.wristClearance: "from-character"` in the source JSON. Import
that JSON as a motion reference and build with the usual actor selection,
target `jointMap`, and sample mode. The compiler uses the target's two mapped
shoulder–elbow–wrist chains, registered eyes, and opaque owned geometry.
For each hand it samples the mapped palm, or the distal hand surface carried by
a terminal wrist. The head depth test uses opaque, semantically owned face,
head, and hair triangles from the target model.

Automatic binding compares each hand sample with the head at its projected
position. Where the surrounding depth samples share a plane, it interpolates
the depth on that plane. Resizing the character art and its rig together
preserves the depth ordering at the same projected sample.

The adjustment applies to confidently observed outward raised hands. The
solver keeps observed face contact and checks front and both nearby oblique
views. The action's source identities, camera cuts, timings, and rest bone
lengths remain fixed. If the required rig, face, or hand evidence is missing,
the ordinary retargeted clip is retained and its motion-reference report
records why `wristAutoBinding` was unavailable. Read that report for binding
status and the number of changed source frames. Inspect the result in motion
at the target size before recording visual acceptance.

Older observation files retain their saved behavior. A motion override can
request `wristClearance: "from-character"` explicitly for external or older
observations. Use `wristClearance: false` to keep the ordinary retargeted result.
An explicit binding object overrides the automatic default. Actions with
authored face-relative hand targets or pose corrections keep their authored
behavior unless the request explicitly selects automatic wrist clearance.

For `petgen-rig-motion-clip-v1`, use `rigMotionOverrides` rows
containing `actionId` and `motionReferenceId`. A fixed-rig clip declares its
target rig arrays and dtypes, strictly increasing source times, complete world
joint positions/rotations, and original asset/clip provenance. The compiler
checks fixed-length FK and freezes the imported JSON in the build recipe.
The same action cannot be assigned through both routes.

An optional row-level `retarget` supplies `sameCoordinateBasis: true`, a
target-to-source `jointMap`, proper 3x3 `worldRotationCalibration` for each
mapped joint, positive `rootScale`, and a three-coordinate `rootOffset`.
Mapped world rotations use source rotation times that explicit calibration.
Unmapped target joints inherit their parent's world rotation and are named
in the report. The target root must map to a source root. Target rest geometry,
offsets and bone lengths remain fixed. Author mappings and calibration from
the real rigs; do not ask the user for these implementation fields.

For decoded 3D motion in a different spatial basis, supply `jointMap` and
`restAxisCalibration` as the two fields of `retarget`. Set
`sourceToTargetBasis` to the orthogonal 3×3 basis from the source asset into
model coordinates. In `primaryChildren`, name a mapped child for each bone
whose source and target rest directions differ. Each pair refers to target
joint names and must also be a parent and direct child in the source rig.
Optional `rootScaleJoints` lists the parent names of matched segments used
to estimate the length scale. The generator transforms source world
rotations and applies root displacement relative to the source rest root at
the target rest origin. The build report records the resolved calibration.

Numeric 3D clips preserve source times and play once. Optional
`supportRequests` and `bodySupportRequests` each contain one entry per
`timeSeconds` sample. A foot entry maps `left` and `right` to a support
state such as `planted`, `swing` or `unresolved`. Toe requests can specify
`{state: "toe", heelRise: distance}` in model units or
`{state: "toe", pitchRadians: radians}`. A body entry is a list of
registered `region` and `anchorId` pairs with `state` of `establish`,
`hold` or `release` and `constraintKind` of `support` or
`nonpenetration`. Establish and release support requests specify
`supportProgress` in [0, 1] or a nonnegative `targetGroundDistance`.
Retargeting drops these target-specific tracks and lists them in its report.
Author new requests for the destination anchors.

Numeric clips can supply `expressions` as one map of channel weights per
`timeSeconds` sample. Absent channels default to zero. Weights range from
zero to one, with signed values from −1 to 1 for gaze yaw and pitch.
Retargeting carries the expression clock with the pose. Set `loop: true`
for a repeating clip with matching endpoint positions, rotations and
expression weights. The default plays the clip once.

The compiled samples describe requested contact. Verify sole and body
support, collision and the complete movement against the actual mesh.
Action-keyed rig overrides cannot be combined with a world-position
snapshot stream.

## Action-keyed geometry

`build --model MODEL --position-stream FILE` also accepts
`schema: "pet-action-position-streams-v1"`, `clock: "actor"`, the exact
`vertexCount` and original NPZ `frozenModelSha256`, a declared `defaultAction`,
positive `transitionMs`, and an `actions` map. Each semantic action contains
positive `durationMs`, boolean `loop`, `sampleMode: "hold"` or `"linear"`, and
the existing position-stream `samples`. Its first sample is zero, its last is
exactly `durationMs`, and times increase strictly. Loops require identical
first/last positions, matrices and expression weights. Drag hold and release
are authored together. Optional global `morphMode` uses the existing
`skinned-rest-delta-v1` matrix contract; without it, action samples supply no
joint matrices. The compiler records available actions separately from the
required default coverage, retaining missing actions as blocked and all
animation/transition acceptance gates as unrun.

On an action change, the controller continues the actual outgoing trajectory
while sampling the incoming trajectory on the same actor clock. It blends world
positions, same-clock morph matrices and expressions for `transitionMs` using
`w(u) = u^3 (10 - 15u + 6u^2)`. The weight's first two derivatives vanish at
both ends, preserving each trajectory's endpoint derivatives wherever those
derivatives exist. An interrupted bridge becomes the continuing source of the
new bridge. Completed source chains are released on the next action change.
Each active bridge owns reusable world/matrix buffers; sampling results borrow
them until the next sample. Source fields are copied before sampling the target,
including routes that revisit the same clip with shared sampler buffers.
Actor and secondary clocks remain global. Authored hold jumps, linear key
corners and loop seams retain their declared continuity. Full C2 action,
contact and collision acceptance remain separate gates.

Both rigged motion and action-position controllers save the current clip
clock at drag start. Release blends back into the saved clip at that clock
and advances it during the blend. A second grab during release keeps the
saved clock. A different task or requested action queued during the drag
starts at its first sample. The actor and secondary clocks continue across
the drag and release.

Outfit changes reuse the original sparse intent history at the same actor
timestamps and atomically commit the incoming outfit's own prepared scene.
Both outfits must use action-position mode and match action IDs, durations,
loops and default action. Different vertex counts are allowed. Mixed rig/world
playback and duet performance controllers are rejected for this route. Keep
their unmet requirements in the complete project denominator.

## Grounded linear placement

For an explicitly grounded authored geometry chord, the offline API
`petgen.continuous_geometry.linear_grounded_partition(start_positions,
end_positions, ground_node_ids, plane_y)` computes the upper envelope of
the actual sole nodes' linear Y trajectories. Y increases toward the floor.
It returns `fractions`, `common_y_translation` and `active_sole_node`.
Translate the complete actor and all joint positions by the same Y value;
material parents follow their physical geometry. Insert every returned
fraction into the authored stream and interpolate other packet channels at
that original fraction. The original model and input samples stay frozen.

The common placement is affine between successive contact switches. Its
relative geometry equals the original linear chord, while the chosen sole
reaches the declared plane. Float64 evaluation still requires actual floor
and strict collision checks. This API authors a placement program; it does
not alter runtime playback automatically. Apply it only to declared grounded
segments. Airborne actions, horizontal foot sliding, switch velocities,
nonlinear FK paths and action bridges retain their own acceptance gates.

### Optional phase-matched transitions

An outfit motion library can carry `transitionTracking`, a map from each
ordinary source action to a list of destination action IDs. Each edge must
connect distinct, nonlooping ordinary actions. For example,
`{"rest.lie":["rest.curl"],"rest.curl":["rest.lie"]}` enables both directions.
Use this only when normalized progress represents corresponding authored
stages in both motions.

If the source is still playing when the request arrives, the destination
starts at the same normalized progress and advances at its original rate.
A completed source starts the destination at zero. The actor clock and
time elapsed since dispatch are unchanged. `sampleTimeMs` reports the
destination clip time, which includes the matched start phase. Subsequent
requests use the source's current clip phase, including that initial offset.

The bridge blends the two moving local trajectories with a quintic weight
whose first and second derivatives vanish at both ends. Root positions and
expression weights are blended, and local rotations are blended on SO(3)
before forward kinematics. Simultaneous retargets share the outgoing
trajectory at their common request clock. Verify the authored edge through
its applicable phases and interruptions, including the rotation branch,
surface contacts, and silhouette.

### Optional transition root corrections

An outfit motion library can carry a top-level `transitionRootCorrections` map.
Each source action maps to a list of windows in ascending source clip time.
For phase-matched entries this includes the initial phase offset. A looping
source still uses elapsed time from entry without wrapping the window lookup.
A window contains `phaseMs: [first, last]` (inclusive), `durationMs` (the exact
bridge duration), and `destinations` keyed by target action. A target value is
three vectors for X, Y and Z in scene units, with constant, linear and quadratic
coefficients in each vector. Windows for one source action cannot overlap.
Optional `fadeMs: [fadeIn, fadeOut]` applies a quintic scale to all three axes
at the source window boundaries. Both values are nonnegative and their sum
cannot exceed the window length. A zero leaves that edge untapered.
Set `tracking: true` for a correction on a phase-matched edge. Other windows
apply only to the moving-endpoint Hermite bridge.

For normalized bridge time `s`, each axis applies the polynomial in `2*s-1`
multiplied by `64*s^3*(1-s)^3`. This preserves endpoint position, velocity and
acceleration. The same translation applies to all roots before forward
kinematics, preserving the hierarchy. Each correction is bound to its motion
library and exact bridge duration. The runtime reports the applied coefficients
in the bridge status. Support and collision acceptance still require geometry
and render measurements from the compiled outfit.

### Optional shoe-floor registration

For a rigged build, set `transitionGround` in the descriptor with `floorY` in
the scene's downward-positive Y coordinates and `shoeOwners` listing the actual
shoe vertex owner IDs. Add `groundedActions` to apply the same floor limit inside
named action clips. The limit only raises penetrating authored poses, so authored
airborne poses retain their height. Bridges retain their endpoint derivatives.
Bridges with active body support or an explicit root correction skip automatic
shoe correction. When all outgoing body requests are in `release`, a bridge
into a registered grounded action can lift penetrating shoes if the destination
requests foot support at the bridge endpoint and has no body requests in the bridge
interval. The runtime reports `groundConstraint: "registered-shoe-floor"` when
the automatic correction is enabled.
Use geometry and render measurements to review foot locking, body contact, and
collisions.

### Optional authored recovery before a transition

For a rigged build, `transitionRecovery` maps a nonlooping source action to
`{phaseMs, maxDurationMs, destinations}`. `phaseMs` is a half-open interval
`[begin, end)` on the source clip in milliseconds. For a listed destination
requested while the source is in that interval, the runtime follows the
authored source pose through `end` before starting the regular destination
bridge. Choose `end` at a pose that can hand off its support to the selected
destinations.

Set `maxDurationMs` to a positive limit for the time spent on recovery. If
needed, the runtime speeds up the source clip inside the remaining interval
while retaining its original speed and acceleration at the endpoints. Each
outfit needs its own geometry and motion review for the selected poses and
playback speed.

For a source whose recovery also applies during entry, set
`duringEntry: true`. The active entry bridge finishes at its original
speed before the runtime applies the duration limit to the remaining
recovery. Without this option, requests during entry use the usual transition. A new
listed request replaces the queued destination while recovery is playing.
Requesting the current source clears the queue and lets the recovery finish.
Other actions interrupt from the current visible pose. A rule can explicitly
list `interaction.drag.hold` when both hold and release are compiled. Drag
input then takes effect immediately while the displayed pose finishes its
recovery. Releasing before handoff resumes the current recovery phase.
`status().recovery` gives the queued target and the actor clock at handoff.

A frozen front hand may register `frontContactPalmMaterials` by side. Each side names its compiled actions, expression weight and integer `texelOffset` into a second, wrist-aligned region of the same atlas. The renderer blends the two RGBA samples with premultiplied color, including their silhouettes, while drawing the registered palm range.
