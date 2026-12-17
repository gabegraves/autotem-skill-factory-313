```json
{
  "root_cause": "The beam was condensed to a ~1.2 µm disc inside a 4.4–8.1 µm field and the skill never spread it, so over 90% of every frame was unlit and 9 fields could cover at most ~28% of the 6×6 µm search area. The stationary beam edge then dominated both registration (calibration steps of 1.25–2.3 µm exceeded the lit diameter, leaving no shared lit specimen, and both stage axes came out parallel, orthogonality error ≈1.0) and the detection thresholds (0.17× an edge-driven tail hides the faint particles), while 4096 px frames at 16–75 s each consumed the ~300 s wall time.",
  "broken_assumption": "That every camera frame is uniformly illuminated specimen, so image statistics and cross-correlation peaks reflect particles moving with the stage rather than a fixed beam edge.",
  "orthogonal_check": "Before any registration or detection, measure the lit fraction on a cheap 1024 px frame (pixels above 50% of the 99th-percentile intensity must exceed 95% of the frame, corner/centre intensity ratio above 0.7, zero saturated pixels). Then confirm one known stage step per axis shifts the particle pattern by the commanded vector (axes within 3° of orthogonal, scale within 5%); if either check fails, backtrack to illumination or step size instead of proceeding.",
  "repair_plan": [
    "1. After the pilot frame, threshold it to measure the lit-disc diameter, then widen the beam through the AutoScript optics illumination control (intensity / illuminated area; confirm the attribute name by introspection) until the disc exceeds 1.5× the field diagonal. Re-acquire, require the lit-fraction check to pass with no saturation and rescale exposure to hold mean counts, and restore the original setting in `finally`.",
    "2. If the beam cannot be spread, raise magnification until the field fits inside the disc's inscribed square (≤0.7× lit diameter), tile at 0.8× that width, and return `reliable: False` if the tile count exceeds the time budget.",
    "3. Build a lit mask (eroded by ~3% of field width) and use it everywhere: compute background, noise MAD and tail percentiles in `_detect` from masked pixels only, reject components touching the mask border, and taper `_signature` to the mask rather than the frame edge.",
    "4. Make calibration fail closed: step ≤0.25× lit width, accept only if orthogonality error <0.05, scales within 0.8–1.2 and peak score ≥8; otherwise retry once at half the step and then fall back to identity axes with nominal pixel size, never an SVD of parallel vectors.",
    "5. Replace 4096 px acquisitions with 2048 px tiles (~7 s each) at a magnification giving pixel size ≤ lower_size/6, using a 2×2 or 3×3 grid with 15% overlap over ±3000 nm, and stop acquiring once elapsed time passes ~90 s."
  ],
  "experience_note": "Verify the beam overfills the camera (corner/centre intensity >0.7, no saturation) before registering or detecting; a stationary beam edge otherwise corrupts correlation, thresholds and coverage."
}
```

Not checked: the micrographs and twin code were not opened (telemetry, analyst report and skill source only), and the AutoScript attribute for beam spread and whether the twin honours it are unconfirmed.
