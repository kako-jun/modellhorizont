# Relative far-thresholds, not real-world distance

**modellhorizont works on relative depth / far-ness, not real-world
metric distance.**

The product does not ask "how many meters away is this pixel in the real
world?" It asks:

> "How much of the scene should count as far background?"

modellhorizont is an image-editing tool for miniature / model scenes,
not a measurement tool. Where background replacement begins is a
relative, visual decision — so the controls, and the pipeline behind
them, are relative too.

## Product decision

- Do **not** require real baseline entry for normal use.
- Do **not** expose meter-based or centimeter-based depth thresholds
  in the main UI.
- Keep the main interaction relative and visual.

Users are unlikely to reliably record whether they shifted the camera
by 1 cm, 2 cm, or 10 cm. Even if such values were known, exposing them
directly would create unnecessary cognitive load.

## UI implications

Future GUI controls are relative and unitless. Prefer controls such as:

- "less background replacement" / "more background replacement"
- "keep more of the model" / "replace more of the background"
- a simple far-threshold slider with no physical units

Avoid UI like:

- "replace everything farther than 3.2 m"
- "camera baseline = 2 cm" as a required main control

The user adjusts where background replacement begins by looking at the
scene, not by entering capture geometry.

## Internal implications

The internal pipeline should be able to work with values closer to:

- relative disparity
- normalized depth ordering
- far probability
- mask confidence

rather than requiring metric reconstruction.

Optional hints or advanced diagnostics may still exist later, but they
remain secondary and do not define the core user experience.

## Benefits

- Works consistently across smartphones and interchangeable-lens
  cameras.
- Avoids fragile assumptions about exact capture baseline.
- Handles multiple miniature domains without scale-specific UI:
  - model railroads
  - Gunpla
  - tank dioramas
  - architectural models
- Keeps the product focused on visible outcomes rather than technical
  capture details.

## Non-goal

This decision does **not** forbid internal experiments with baseline
estimation or physical calibration.

It only establishes that such information is not required for the core
product flow, and that future GUI work can rely on unitless
far-threshold controls instead of assuming meter-based output.
