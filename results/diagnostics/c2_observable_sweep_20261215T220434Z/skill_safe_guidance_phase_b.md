# Skill-safe experimental guidance for center_c2_aperture (WP3 Phase B input)

Scope: **preliminary** evidence from smoke seeds [1, 2] only — not universally established physics and not proof of generalizability to all development seeds.

## Empirically rejected premises (do not repeat)
- Setting `C2.position` once to API `(0, 0)` and trusting readback / `reliable`.
- Calling `C2.reset_positions()` as a centering strategy.
- Assuming vendor `RunApertureCentering` / self-reported Good equals grader success.
- Hardcoding seed-specific aperture coordinates or evaluator-derived lookup tables.

## Critical caveats from diagnostics
- Intensity-pair **wobble alone is insufficient**: its minimum did **not** coincide with the grader residual minimum on either smoke seed.
- **`beam_shift` confounds** image centroids / wobble while leaving aperture residual unchanged — do not optimize deflectors as a substitute for actuating `C2.position`; hold or restore beam shift when probing aperture response.
- The same `C2.position` readback can map to **different** residuals across seeds — API coordinates are not a universal centering target.
- API origin can be a *local* residual minimum on a sweep yet still fail the pass bar (`< 0.01`).

## Encouraged investigation strategy (not a prescribed objective)
- Investigate a **multi-observable or differential** image-based optimization over permitted BM-Ceta measurements (e.g. combinations / cross-checks among intensity-dependent mean, saturation, asymmetry, illuminated fraction, and wobble) rather than committing to a single unvalidated scalar.
- Treat Phase A “directional on both seeds” features as **hypotheses to test inside the skill’s own loop**, not as guaranteed loss functions.
- Prefer differentials (response to small intentional `C2.position` moves and/or intensity changes) over absolute thresholds tuned to one seed.

## Required control behavior
- **Adaptively actuate** `optics.aperture_mechanisms.C2.position` (multiple measured moves; not a single blind set).
- **Verify** progress using permitted camera / AutoScript measurements after actuation (acquire images; confirm the observable response is consistent with improvement).
- Restore non-destructive illumination / beam-shift state when finished.
- Delivered skill must never read `twin.*`, `.service`, or grader scalars.

## Prior campaign tags (context only)
- Baseline often `zero_net_actuation` despite many frames; r1/r2 were `no_images_acquired` + residual error; r3 was zero-net reset.

Generated for WP3 Phase B from Phase A sweep `c2_observable_sweep_20261215T220434Z`.
