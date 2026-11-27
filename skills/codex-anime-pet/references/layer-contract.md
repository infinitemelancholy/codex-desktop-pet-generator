# Physical parts and original artwork

The conversation agent authors these records from the supplied pictures. Do
not ask the user for vertex IDs, masks, camera matrices or binding fields.

Keep one immutable canonical front source for each character and outfit.
Source pixel XY, UV and RGBA remain the appearance authority. Depth inferred
from a single picture is a production choice; it can be replaced by a
source-part reconstruction while preserving that front projection.

Build body volumes, clothing shells, hair and accessories as their actual
parts. An occluding hair strand and the body behind it are different physical
surfaces. A silhouette of the whole actor does not establish their shared
topology or thickness. Subdivide material parts where necessary: a shoe bow
or a collar frill must not enlarge the underlying skin or shoe volume.

The array-only kernels are `petgen.body_geometry` and `petgen.head_geometry`.
They consume caller-provided masks, part IDs, rest dimensions, skeletons and
interface records. Character paths, proportions and inferred design choices
belong in the private project specification.

- Physical arrays contain positions, triangles, part labels and skin weights.
- Fine appearance retains the source texture and source coordinates. Its
  parent triangle, barycentric coordinates and local offset describe its
  attachment to the physical surface.
- Clip fine cells at physical triangle boundaries. A fine triangle spanning
  several curved parent facets can cut through its own parent surface even
  when its vertices lie outside it.
- Antialias coverage outside a physical silhouette uses an explicit
  appearance-only binding. Transparent material that actually forms clothing
  is still a physical surface; alpha alone does not decide this distinction.
- `known_faces` means observed material. `semantic_known_faces` records known
  source semantics. A supplied front texel keeps its original color when its
  semantic owner is unknown. A made-up mechanical part label does not make
  an unsupplied back material observed.

A frozen model can declare `inferred_material_available`, a boolean per
triangle, for authored material sampled through its existing `uv` and
`material_atlas`. The compiler retains it as `scene.inferredMaterialAvailable`.
The renderer displays that material while `known_faces` and
`semantic_known_faces` keep their original observation status. Store the
inferred image and binding provenance in the private project. Omit the field
when no inferred front material is supplied; existing rendering is unchanged.
This availability flag supplies paint, with geometry and action gates tracked
separately.

For inferred undersides, declare `inferred_back_material_available` with the
same per-face boolean shape and the explicit `back_face_uv/back_known_faces`
pair. It becomes `scene.inferredBackMaterialAvailable`. The renderer combines
this availability with the original back flag for drawing and vertex packing,
preserving the original flags and UV. Inferred front and underside availability
are independent; supplying one does not supply the other.

At a sewn interface, remove only the declared interface caps and weld the
same ordered ring with identical rest positions and skin. Use
`petgen.mesh.compact_surface_vertices` after welding, updating source-part
index tables. Isolated former cap points have no physical surface but can
otherwise become spurious point obstacles in collision solvers.

A fine conforming subdivision and its parent are representations of one
physical surface. Preserve their explicit correspondence. Check all other
part interactions, including unknown material surfaces; do not suppress
collision by semantic owner. Boundary aliases, coplanar contacts and strict
transverse intersections must be reported separately.

For an explicit affine position chord, the pure NumPy kernel
`petgen.continuous_geometry.certify_linear_noncoplanarity(start, end)` accepts
finite matching `(N, 4, 3)` endpoints. Use four points ordered as
`[vertex, face0, face1, face2]` or `[edge0a, edge0b, edge1a, edge1b]`.
It returns a Boolean `(N,)` certificate and lower/upper `(N, 4)` arrays for
the oriented-volume polynomial's cubic Bernstein coefficients. Every
arithmetic operation rounds outward. Four strictly positive lower bounds or
four strictly negative upper bounds exclude coplanarity throughout `[0, 1]`,
which excludes zero-distance feature contact. Keep every unresolved row in
the native CCD workload, including coplanar, degenerate and endpoint-contact
cases. Extreme arithmetic can yield uncertain infinite/NaN bounds; use the
Boolean certificate. Positive-clearance CCD and nonlinear/FK paths need their
own checks. This kernel does not change runtime routing or acceptance gates.

For static segment/triangle contact, use
`petgen.static_geometry.classify_edge_triangle(points)` with five finite
binary64 XYZ points ordered `[edge0, edge1, face0, face1, face2]`. It evaluates
the exact dyadic coordinates. `closed` includes endpoints, triangle edges,
coplanar overlap and degenerate triangles; `strict` requires a nondegenerate
triangle pierced at strict segment and triangle interiors. `kind` and
`degenerate` keep these cases distinct. An area threshold cannot distinguish
an exactly degenerate triangle from a thin nondegenerate one.

When an authoring stage already supplies an IPC 3D triangle collision mesh,
`petgen.static_mesh.exact_has_intersections(ipc, mesh, positions)` evaluates
every edge/face broad-phase candidate with that exact closed-set predicate.
The caller supplies its existing IPC module; this adds no runtime dependency.
The adapter retains the mesh's adjacency and `can_collide` policy. It does
not filter candidates using a native narrow-phase result. An optional
`broad_phase` is populated and cleared by the check. The Python exact pass is
an offline authoring check and can be much slower than floating native tests.
It certifies static closed-set contacts under that collision policy, not
continuous motion, mesh manifoldness, physical clearance or presentation.

For combinatorial surface topology, call
`petgen.triangle_topology.audit_triangle_topology(faces, num_vertices)` with
integer triangle indices. It reports repeated vertices within faces,
duplicate unoriented faces, edge incidence, interior winding conflicts,
unused vertices, and every bad used-vertex link. A link must be one cycle at
an interior vertex or one path at a boundary vertex; two closed shells
touching at one point therefore fail even when every edge has two faces.

`surfaceManifold` requires a nonempty surface without repeated or duplicate
faces, nonmanifold edges or bad links. `closed` additionally requires no
boundary edges. `windingConsistent` reports the direction check separately;
accepting an oriented closed surface requires both `closed` and
`windingConsistent`. Valid open cuffs and hems can pass `surfaceManifold`.
Unused vertices are listed separately and do not change the used surface's
link classification. Coordinates are not inputs, so zero-area geometry,
self-contact, positive volume, motion and appearance need their own checks.

Verify the complete original front rendering, all source bindings, actual
posed fine and coarse geometry, full actions and transitions. Local surface
checks do not sign native presentation, installation or user acceptance.

For an upstream deformation or contact solver, the renderer accepts an
explicit `scene.positionMode = 'world-stream'`. Supply a complete
`Float32Array` or `Float64Array` named `worldPositions` with three finite
coordinates per original scene vertex on every `render` call. By default these
positions already include all morphs and skinning, so geometry expressions are
not applied again. The renderer still applies the packet's `rootMatrix` and
`yaw`; use an identity root matrix when the upstream result includes it.

An explicit `scene.worldMorphMode = 'skinned-rest-delta-v1'` instead declares a
skinned base stream that excludes the rest-space geometry expression being
applied on this draw. Supply the corresponding `jointMatrices` from the same
actor-clock sample. The renderer adds each weighted joint linear transform of
the rest-space morph delta exactly once, without reapplying joint translations.
Do not opt in when the base positions already contain that expression. The
compiled stream uses the matching `morphMode` field; its declared sample mode
applies to both positions and matrices. Linear matrix interpolation does not
certify rigid rotations or collision-free motion.

Vertex IDs retain their original UV, material and morph correspondence. Each
draw supplies a complete packet, including after WebGL context restoration.
Each position-stream sample may also supply an `expression` object, with
named weights in `[0, 1]` and `eyeYaw`/`eyePitch` in `[-1, 1]` (including actor
prefixes). Its weights use the same actor clock and hold/linear sample mode
as positions and matrices. An absent channel means zero; an omitted object
means an empty expression for that sample. Native playback and preview share
this sampler, including exact endpoints and the held final packet. Streams
without expression fields retain their previous packet shape. A nearby
pointer overrides the main actor's authored gaze while it is inside the
existing gaze region; leaving that region restores the sampled gaze. This carries
authored expressions; it does not connect a private deformation solver or add
action routing to a snapshot stream.
# Explicit underside material

A frozen model may declare `back_face_uv` with shape `(face_count, 3, 2)` and
`back_known_faces` with shape `(face_count,)` and boolean dtype. Supply both.
The UVs address the same `material_atlas` used by front materials, lie in
`[0, 1]`, and identify each triangle corner independently so an underside
material seam can share mechanical vertices. The compiler retains these as
`scene.backFaceUV` and `scene.backKnownFaces`; the renderer uses them only for
back-facing fragments. Front texture sampling and facial material effects
retain their existing coordinates. Geometry expressions still move the same
original vertices on either side.

An availability flag means that explicit material is supplied, not that the
hidden side was observed. Keep the original source and generated hidden-side
images, reference hashes and generation provenance in the private project.
Unsupplied sides remain unknown. Omitting both fields preserves the previous
front-only behavior. These material arrays do not close geometry, complete
action, visual or native acceptance gates.

# Single-chart texture sampling

A compiled front-only model uses mipmapped minification for its single
source image at desktop size. Registered-view atlases and models with a
separate underside chart retain nearest sampling across the chart boundaries.
The stored source pixels and UV coordinates stay the same.

# Source-compression eyelids

An explicitly supplied `features.materials.eyelidClose.renderMode` may select
`source-compression-v1` when the same front source has registered gaze eyes and
an explicit eyelid skin material. Declare a positive semantic `ownerId`, two
normalized `regions` in `[x0,y0,x1,y1]` order, and `skinColor` as three
normalized RGB components sampled from this outfit. The compiler retains the source geometry,
UVs, skin and atlas, binds an empty sparse `blink` channel, and keeps `eyelid`
as its alias. The renderer compresses the original eye paint below its upper
lash and fills the revealed area with the declared same-source skin color.
Gaze is sampled at the compressed source coordinate. An omitted mode preserves
the existing geometry and material blink behavior. Source coverage, expression
appearance and physical/action acceptance still require their own evidence.

