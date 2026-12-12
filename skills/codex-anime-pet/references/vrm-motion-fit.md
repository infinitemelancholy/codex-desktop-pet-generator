# Fitting an action to one outfit

One action ID and source VRMA can drive every outfit. A short arm or a bulky sleeve may need a different reach near the face. The experimental fitting command writes arm corrections into an ordinary VRMA during authoring. The preview, native host, standalone window and frame exporter play that file with the shared player.

The shared player calls upstream `createVRMAnimationClip` to map humanoid rotation tracks and scale hip translation. The fitting worker uses that same mapping when measuring the pose. [three-vrm motion retargeting](https://github.com/pixiv/three-vrm/blob/dev/packages/three-vrm-animation/src/createVRMAnimationClip.ts)

From the installed skill, run `python scripts/pet.py vrm-setup` with Node.js 22.12 or later available. It builds the player and offline fitter using their bundled npm lockfiles. Start with a frozen revision containing the raw action and the exact model to fit.

```sh
python scripts/pet.py vrm-fit-motion --library pets --revision vrm-REVISION --outfit winter --action dance --output winter-dance.vrma
python scripts/pet.py vrm-build --library pets --model winter winter.vrm --action dance Dance dance.vrma --fit winter dance winter-dance.vrma
```

The normal command fits contact and selects a continuous arm trajectory. To reuse a previously computed contact pass for the same inputs, supply `--first-pass previous.vrma`. The authoring report records source and model SHA-256, duration, sample counts and adjusted arm channels. The original hips, head and other motion curves remain in the file. Preview the exported motion closely at hand-to-face and hand-to-body contacts and through the surrounding frames. Review the hand shape and the original action's intended contact before activating the revision.

Each `--fit` accepts one outfit, action and candidate file. The build checks both input hashes in the candidate against the current model and source clip. Other outfits use the shared source clip unless they have their own fit. The live player snapshot exposes `sourceMotionSha256` for that source and `motionSha256` for the file it actually loaded. Use the version from `vrm-build` with the normal activation and rollback commands.

## Resting arms

For an upright T-pose, the player keeps the wrist near the hip in profile by moving the upper arm slightly back and softening the elbow. The palm turns partway toward the thigh. The amount depends on the shoulder sockets relative to reach. A round body with forward sockets keeps the arms wrapped around the belly. For humanoid cutouts the template checks the garment at cuff height. When both sides flare beyond a hanging sleeve, it moves both arm sockets and their painted layers forward by at most four additional percent of reach. A one-sided attachment does not count as skirt width. The same rest rotations drive the gallery card. Authored clips supply their own joint rotations.

For a cape that widens above a narrow cuff, the cutout mesh also measures both sides along the resting forearm. Where the fabric reaches the arm, the outer panel rolls toward the back with a gradual transition at the elbow and wrist. This preserves the front silhouette and leaves the skeleton in place. The side view still needs inspection. The segment and triangle checks draw on the [three.js capsule example](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/math/Octree.js).

Review the silhouette from the front, in profile and during a full turn. Check that the cuff clears the back of the garment when the elbow swings back. The implementation uses [three.js quaternion alignment](https://github.com/mrdoob/three.js/blob/dev/src/math/Quaternion.js) and [three-vrm rest transforms](https://github.com/pixiv/three-vrm/blob/dev/packages/three-vrm-core/src/humanoid/VRMRig.ts).

## Front panels and sleeves

A visible hand can emerge through a stationary coat. For [registered front panels](vrm-image-model.md), the builder stores the outer radius about the chest and six widths along each forearm in the model's `petgenSleeveFit` extras. The fitter moves the two links around that volume in chest space. It keeps the elbow from passing the wrist during correction and restores both segment lengths. This assumes a front-facing gesture and open sides. Check reaches behind the back separately. The chat templates measure merged cutouts automatically. They use front depth between shoulder and wrist, together with shoulder span, to avoid treating a wide skirt or tail as the chest. A round body keeps its original socket positions. The humanoid template moves the painted arm and its joints forward together. Neither template lengthens the limbs.

The chat review reports `forearmCrossingFrames` for left and right, plus `firstForearmCrossingSeconds`. The check intersects the distal 80% of the elbow-to-wrist segment with triangles carried by the torso. It skips the blended seam at the elbow. Inspect hits from the front and the side, including round bodies and intentionally tucked arms. The segment test can miss shallow contact with the outside of a sleeve. Watch the full reach, return and idle loop before activation.

The geometry review uses [Three.js skinned positions](https://github.com/mrdoob/three.js/blob/dev/src/objects/SkinnedMesh.js) and the two-sided triangle convention in [Ray](https://github.com/mrdoob/three.js/blob/dev/src/math/Ray.js) and [its tests](https://github.com/mrdoob/three.js/blob/dev/test/unit/src/math/Ray.tests.js). The clearance pass adapts the distance correction approach in the [cloth example](https://github.com/mrdoob/three.js/blob/r124/examples/webgl_animation_cloth.html). For an independent surface check, update the skinned geometry before each [BVH refit](https://github.com/gkjohnson/three-mesh-bvh/blob/master/example/skinnedMesh.js).

## Balance and timing in a frontal shot

For video observations, `vrm-reference-motion --weight-shift` smooths joint directions within continuous shots. It estimates torso rotation and knee flexion and shifts the pelvis to reduce sliding at a supporting foot. The source timestamps stay fixed. Use `--broad-feet` to interpret sideways toe motion as a small turn on the floor. The chat workflow enables both. Check crossing legs and hands from several views, especially after an occlusion. A frontal image can hide depth changes.

Design references include [Animated Drawings' joint mapping](https://github.com/facebookresearch/AnimatedDrawings/blob/main/animated_drawings/model/retargeter.py), [KalidoKit's hip solver](https://github.com/yeemachine/kalidokit/blob/main/src/PoseSolver/calcHips.ts) and [Deep Motion Editing's foot contact handling](https://github.com/DeepMotionEditing/deep-motion-editing/blob/master/retargeting/models/IK.py).

Generated image models store each shoe's local centre and half extents in `extras.petgenFootBoxes`, left then right, in metres relative to the ankle. With both options enabled, the solver uses these dimensions to give adjacent feet lateral clearance. During a crossing, the ankle heights help estimate which foot passes in front. The solver rotates each bent leg without stretching it and keeps the sole heading. Earlier models and imported rigs without these measurements retain the previous foot behaviour. The rotation uses the same rigid-chain principle as the [Three.js IK example](https://github.com/mrdoob/three.js/blob/dev/examples/webgl_animation_skinning_ik.html) and [solver](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/animation/CCDIKSolver.js).

The spacing pass projects each rotated shoe box onto the world axes, including its corners. It extends the peak correction to nearby samples before easing the step. This leaves room for short contacts without erasing the sign of a crossing. Check the planted foot for sliding and compare the stance with the dancer.

The chat review measures axis-aligned boxes around deformed feet and toes. `maxFootBoxOverlap` gives the largest shared volume divided by the smaller box volume. `footOverlapFrames` counts samples above 20%. Rounded surfaces can clear one another while their boxes overlap.

Inside the shared volume the review also checks both sets of triangle edges against the opposite surface. `footIntersectionFrames` counts samples with a crossing, including ones below the box threshold. `firstFootIntersectionSeconds` locates the first hit. A crossing requests review. The test uses triangles with at least half the skin weight on that foot or its toes at each corner. It can miss coplanar contact, full containment and intersections between samples. Compare the flagged step from another angle. References include the [Three.js ray test](https://github.com/mrdoob/three.js/blob/dev/src/math/Ray.js), its [two-sided tests](https://github.com/mrdoob/three.js/blob/dev/test/unit/src/math/Ray.tests.js) and [three-mesh-bvh triangle intersection](https://github.com/gkjohnson/three-mesh-bvh/blob/master/src/math/ExtendedTriangle.js).

## Foreground selection in chat

The chat flow keeps a source-frame index map for one continuous full-body track. The candidate needs visible torso landmarks in every frame of a single shot and central, full-body coverage in at least 90% of frames. Competing foreground detections, an abrupt torso displacement or another box covering the torso centre require review. Check the automatic map in the render directory against the video. An explicit track or frame map on the render command overrides automatic selection.

The distinction between tracking and subject choice follows [ByteTrack's association code](https://github.com/FoundationVision/ByteTrack/blob/main/yolox/tracker/byte_tracker.py) and [demo filters](https://github.com/FoundationVision/ByteTrack/blob/main/tools/demo_track.py). [Tracker tests](https://github.com/ultralytics/ultralytics/blob/main/tests/test_python.py) illustrate why detection order can change. The generator uses its own torso and shot checks.

## When hands sink into the chest or sleeves

Use `--front-contact` for an action with hands intended to pass in front of a clothed torso. This option uses the player stored in the selected revision and the original action, including when the revision already contains a fitted clip. It samples the skin along the chest's forward direction, eases toward the measured clearance, solves shoulder and elbow reach at fixed arm lengths and limits folded wrists. The solver works in the avatar's coordinate system through turns. It does not force one hand through the other during a crossing. It requires a skinned torso and two modeled hands.

```sh
python scripts/pet.py vrm-fit-motion --library pets --revision vrm-REVISION --outfit winter --action dance --front-contact --output winter-front.vrma
```

The report gives the number of sampled contact poses and the requested clearance on each side. Reach limits may leave some intersections. Check the exported frames and the live player for actual visibility, arm continuity and preservation of intended gestures. A raised hand beyond a head or a deliberately folded wrist can need a different pose. Use the volume method for contact from multiple directions.
