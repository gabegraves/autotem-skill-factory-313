# Skill-safe experimental guidance for center_c2_aperture (WP3 Phase A)

Scope: preliminary evidence from smoke seeds [1, 2] only — not proof of generalizability.

## Empirically rejected premises (do not repeat)
- Setting `C2.position` once to API `(0, 0)` and trusting readback/`reliable`.
- Calling `C2.reset_positions()` as a centering strategy.
- Assuming vendor `RunApertureCentering` / self-reported Good equals grader success.

## Prior campaign failure tags (offline)
- baseline: {'illuminated_fov_clipping': 6, 'detector_saturation': 6, 'zero_net_actuation': 4, 'residual_aperture_error': 1, 'slow_wall_budget': 3, 'wrong_direction_or_divergence': 1}
- r1_smoke: {'no_images_acquired': 2, 'residual_aperture_error': 2}
- r2_smoke: {'no_images_acquired': 2, 'residual_aperture_error': 2}
- r3_smoke: {'no_images_acquired': 2, 'zero_net_actuation': 2}

## Observable classes (permitted camera features only)
Distinguish:
- Correlative: tracks evaluator residual statistically on the sweep.
- Directional/actionable: local feature gradient along a 1D actuation axis
  consistently points toward lower residual (closed-loop usable).

### Per-seed actionable directional features
- seed 1: actionable=['wobble_px', 'mean_lo', 'mean_hi', 'saturated_frac_hi', 'asymmetry_hi']; correlative=['wobble_px', 'mean_lo', 'contrast_lo', 'saturated_frac_hi', 'asymmetry_lo']
- seed 2: actionable=['wobble_px', 'mean_lo', 'mean_hi', 'contrast_lo', 'saturated_frac_hi', 'illuminated_frac_lo', 'asymmetry_lo', 'asymmetry_hi', 'centroid_mid_y']; correlative=['wobble_px', 'mean_lo', 'illuminated_frac_lo', 'illuminated_frac_hi', 'centroid_mid_y']

### Cross-seed preliminary consensus
- Features correlative on both seeds: ['mean_lo', 'wobble_px']
- Features actionable on both seeds: ['asymmetry_hi', 'mean_hi', 'mean_lo', 'saturated_frac_hi', 'wobble_px']
- Features correlative on any seed: ['asymmetry_lo', 'centroid_mid_y', 'contrast_lo', 'illuminated_frac_hi', 'illuminated_frac_lo', 'mean_lo', 'saturated_frac_hi', 'wobble_px']
- Features actionable on any seed: ['asymmetry_hi', 'asymmetry_lo', 'centroid_mid_y', 'contrast_lo', 'illuminated_frac_lo', 'mean_hi', 'mean_lo', 'saturated_frac_hi', 'wobble_px']

## Additional seed-invariant lessons (still preliminary)
- The same `C2.position` readback can correspond to **different** grader residuals across seeds; do not treat API coordinates as a universal centering target.
- On at least one smoke seed, API origin can be the **best pose on a local sweep** yet still leave residual ≫ pass threshold (`< 0.01`) — origin-only remains insufficient.
- Intensity-pair **wobble minimum ≠ grader minimum** on both smoke seeds; wobble may be directional but is not a drop-in proxy for pass/fail by itself.
- `beam_shift` can move image centroids/wobble while leaving evaluator aperture residual unchanged — do not optimize deflectors as a substitute for actuating `C2.position`.
- Prefer objectives that were **directional on both** smoke seeds (`wobble_px`, `mean_lo`/`mean_hi`, `saturated_frac_hi`, `asymmetry_hi`) and verify with a second intensity; treat single-seed-only features as weaker evidence.

## Repair constraints (skill-safe)
- Use only public AutoScript + camera observables; never `twin.*` / `.service` / grader scalars.
- Closed-loop must **actuate** `optics.aperture_mechanisms.C2.position` using an image-derived
  objective that showed directional feedback in diagnostics when available.
- If no feature was directional on both seeds, treat objectives as provisional and verify
  across intensity; do not hardcode seed-specific positions or lookup tables.
- Do not transfer evaluator-only numeric targets into the skill.

Generated 2026-12-15T22:05:36Z git=03c5372
