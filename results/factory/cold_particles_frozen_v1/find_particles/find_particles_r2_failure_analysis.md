This diagnosis rests on the telemetry and code alone.

```json
{
  "root_cause": "Every frame is pure detector noise: contrast×√mean is the same (~2.3–2.4) at 2k and 24k counts in both seeds, so at forced zero defocus the particles add no measurable signal, and a 3.2σ threshold after ~1 px smoothing returns noise blobs (seed 2: 155 found, 2 of 437 matched, i.e. chance). The stage calibration was then rejected (axis gains 1.15/1.06, orthogonality error 0.195) and replaced by identity axes with 6 of 7 fields unregistered, while 2048-px frames at 9–30 s each plus 4 wasted calibration frames used up the wall budget (98.6 s).",
  "broken_assumption": "That particles are strongly absorbing dark silhouettes visible in focus once the frame reaches ~24k counts, so the code tuned exposure and pixel count instead of measuring particle signal-to-noise, and treated camera axes as equal to stage axes when calibration failed.",
  "orthogonal_check": "Overlap repeatability: image the same area twice with a known stage shift of about 0.4 field and require at least 70% of detections in the shared area to reappear within one particle radius at the predicted displacement. Noise detections do not repeat, and a wrong rotation, flip or scale breaks the prediction, so one test covers both contrast and coordinates; on failure, step defocus or magnification, or refit the transform, before tiling.",
  "repair_plan": [
    "1. Stop forcing defocus to 0: on the central field take a short 1024-px underfocus bracket (e.g. 0, -2, -5 µm), keep the setting with the highest size-matched particle SNR and repeatable count, then restore focus on exit; insert an objective aperture only if the API exposes one.",
    "2. Replace the lo/15 px Gaussian plus 3.2σ pixel threshold with a size-matched DoG/LoG bank over [size_lo, size_hi], threshold at z≥5–6 against the MAD of the filtered image, take polarity from the repeatable responses, and vectorise peak picking so there is no Python loop over thousands of noise labels.",
    "3. Drop 2048-px frames: choose magnification so the smallest particle spans at least 6 px at 1024 readout, time the first frame, and size the tile grid and exposure from that measured cost to finish under about 60 s; set exposure by the particle SNR needed, not a 24k-count target.",
    "4. Fit a full 2×2 camera-to-stage matrix (rotation, flip, scale) by least squares from the survey tiles' own overlaps, using steps of at least 0.4 field approached from one direction to take up backlash and each frame's metadata pixel size; delete the separate two-attempt calibration and the identity fallback.",
    "5. Gate the output on the overlap repeatability check: return only detections confirmed in two fields, or single-field detections above a stricter z, and report reliable=False with the measured repeat rate when the gate fails instead of emitting unregistered positions."
  ],
  "experience_note": "When contrast×√mean stays constant across exposures the frame is pure shot noise: gain particle contrast (underfocus, magnification, matched filter) first, and accept only detections that repeat across stage-shifted overlaps."
}
```

Not checked: the micrographs themselves, the scorer's match tolerance and coordinate convention, the requested `size_nm`/`aspect` values, whether the twin models defocus contrast or exposes an objective aperture, and what the bright outliers (max 33–40k counts) are. The 20 s compute stall in seed 1 is attributed to the label loop by inference, not by profiling.
