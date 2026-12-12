# Six expressions for a generated face

Use the approved front cutout as the image tool's reference. Request a single opaque RGB PNG, 1536 × 1024 or another exact 3:2 canvas. Use three equal columns and two equal rows of square, tightly cropped frontal portraits. Keep character identity, palette, scale, facial proportions and lighting fixed. Continue the skin tone across the face. Keep bangs, ears, accessories and shadows clear of the eyes and mouth regions. No borders, guides or text.

- Across the top, draw the original neutral face, a gentle closed-lip smile, and a small open smile.
- Across the bottom, draw a relaxed blink, a closed-eye smile with warm cheeks, and a slightly surprised expression with open eyes.

Keep the left and right eye centres near (30%, 62%) and (74%, 62%) of each tile. Put the mouth near (52%, 80%). Match the source lash weight. Let the smiling eyelids rise gently towards the centre. Use a short, rounded lip line and a subtle tint. Avoid blank circles around the eyelids, solid black wedges and pointed mouths. Check the six portraits against the reference before attaching them.

Pass the reviewed PNG with `--expressions` and the matching `--face` coordinates. The player keeps the original open eyes and maps the painted lids and mouth into the skinned front material. The expression clock runs independently of the limbs. These expressions convey mood and do not track a dancer's facial performance.

Review a complete idle cycle of at least 20 seconds, a click, a turn, and a gesture across the face at desktop size. If the painted folds or lip corners miss their positions, fix the landmark measurements or regenerate the sheet before activation. An imported VRM with its own materials uses its registered blink expression.
