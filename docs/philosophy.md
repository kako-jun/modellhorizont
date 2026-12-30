# Product philosophy: plausible miniature illusion-first

**Not photorealism-first, but plausible miniature illusion-first.**

modellhorizont does not aim to reconstruct literal reality as accurately as
possible. It aims to create a convincing, enjoyable, model-world image
through intelligent cheating.

If perfect realism were the goal, the user could simply photograph the real
world. The interesting part of miniatures and dioramas is staging,
compression, and trickery:

- how to suggest a world
- how to hide the room
- how to replace distracting reality with a better lie

This philosophy guides technical decisions. When two approaches conflict,
prefer the one that makes the final image more believable as a miniature
scene — not the one that is more literally correct.

## What we are optimizing for

modellhorizont is an **image-staging / illusion tool**, not a measurement
or reconstruction tool.

Success is judged by image impression:

> "This looks like a believable miniature scene photographed outdoors."

It is not judged by metric reconstruction accuracy:

> ~~"The hidden background was reconstructed accurately in metric 3D terms."~~

## Principles

### 1. Wrong-but-plausible can beat exact-but-ugly

- A slightly softened or blended background can be better than a
  technically "truer" but harsh cutout.
- Small ambiguities should be handled gracefully, not over-assertively.

When an exact edge, mask, or reconstruction looks harsh or breaks the
scene, a plausible approximation that preserves the impression is the
better result.

### 2. Unknown regions are cheated, not overcommitted

- If the system is uncertain, it should prefer soft blending, haze, or
  staging tricks.
- It does not need to recover the true hidden world behind every gap.

Uncertainty is not a failure to hide with a confident guess. It is a cue
to cheat gracefully — soften, haze over, or stage around the gap.

### 3. Layered stagecraft is a feature, not a compromise

Layered tricks are consistent with miniature aesthetics, not workarounds
for a missing "real" solution:

- sky backplate
- alpha horizon cutouts
- softened transitions
- light atmospheric blending

Use them openly and tune them for effect.

### 4. Evaluation prioritizes image impression

Evaluate compositing, masking, and unknown-region decisions by looking at
the resulting image:

- Does the scene read as one believable miniature world?
- Does the horizon feel like it belongs outdoors?
- Do the tricks stay unnoticed, or do they call attention to themselves?

Numbers, masks, and intermediate accuracy are means, not the verdict.

## Non-goal

This philosophy does **not** forbid technical rigor. Careful measurement,
good masks, and sound geometry are welcome — when they serve the image.

It only establishes that the final judge is the quality of the illusion,
not the purity of reconstruction.
