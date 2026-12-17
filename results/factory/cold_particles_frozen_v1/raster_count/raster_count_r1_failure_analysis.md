```json
{
  "root_cause": "The condensed beam (~1.2 µm disc) underfills the detector, so the zero-count corners and the static beam edge set the detector's intensity span and dominate the cross-correlation. This inflates the particle threshold floor (0.008*span) roughly 10x and leaves 0-1 accepted registrations; with defocus forced to exactly 0, the ~55 particles per tile stay below that threshold. The wall time is mostly two magnification changes: the first frame after each took 20-50 s and 4-7 s, about 57 of 106 s, one of them for a discarded 50 kx probe.",
  "broken_assumption": "That every pixel of the frame is illuminated specimen, so whole-frame percentiles, noise estimates and FFT content describe particles rather than the beam edge.",
  "orthogonal_check": "Inside the eroded beam mask on the first tile, compare band-passed (particle-scale) variance with the shot-noise variance expected from the mean, and count detections. If the excess variance is ~1x or detections are near zero, step the defocus or magnification before rastering. After the raster, require >=60% re-detection of particles in tile overlaps and agreement within 20% between the deduplicated count and (in-mask detection density x region area); otherwise backtrack.",
  "repair_plan": [
    "1. Drop the 50 kx probe: take the pilot frame at the incoming magnification, change magnification at most once (or not at all), cut exposure to ~0.1 s (0.4 s peaked at ~64.8k of 65.5k counts), and size the raster from the measured disc (pitch <= 0.6 x disc diameter, ~3x3 tiles for a 2 µm region).",
    "2. Build an illumination mask per frame (raw > 0.5 x 95th percentile, then binary_erosion by ~4% of disc diameter), flat-field the interior by dividing by a masked wide Gaussian (sigma ~40 px), and compute all percentiles, noise and thresholds from in-mask pixels only; reject candidates whose ring or patch leaves the mask.",
    "3. Replace the span-based floor with a pure noise threshold (4.5-5 x in-mask robust sigma of each DoG band).",
    "4. Stop forcing defocus to 0: on the first tile try {0, -0.5, -1.5 µm}, keep the setting with the highest in-mask excess band-pass variance and detection count, and hold it for the whole raster.",
    "5. Remove pixel cross-correlation: map detections with stage coordinates (readback repeatability was ~8 nm), estimate the 2x2 stage-to-image matrix by voting on particle-centroid displacements between overlapping tiles, and deduplicate with tolerance max(15 nm, 0.6 x (r1 + r2)); return reliable=false if the overlap or density checks fail."
  ],
  "experience_note": "Mask to the illuminated disc interior and confirm specimen signal exceeds shot noise there before detecting or registering; otherwise the static beam edge sets every threshold and correlation peak."
}
```

Not checked: I did not see the frames or run the twin. Particle contrast at zero defocus is inferred, so the threshold inflation is computed from the code, not measured. The slow first frames could be a one-time warm-up, not the magnification change.
