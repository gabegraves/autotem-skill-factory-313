1. **Illumination & FOV geometry:** Uniform full-frame illumination across all panels (`dark=0%`; no circular beam disc, dark border, or clipped aperture). Physical FOV stays constant per seed (~3.4 µm in seed 1; ~5.5 µm in seed 2); only detector binning changes (512/1024/2048).
2. **Specimen & contrast cues:** Very low global contrast (`c=0.01–0.02`, 0% saturation) dominated by uniform background noise on featureless support (no holey carbon edges or visible Fresnel fringes). Only 3–4 tiny dark features emerge—one elongated rod/needle and 2–3 pinprick specks—while smaller or fainter particles are buried in noise, especially in #0 (0.012 s exposure) and at 5.4–10.8 nm/px.
3. **Frame-to-frame motion / focus change:** Specimen features rigidly translate across frames (seed 1 drifts left #1→#5, then jumps upper-right in #11; seed 2 shifts around lower/mid-right), unmasked by any stationary beam edge, with no visible focus change.
4. **Actionable optical fix:**
   - Avoid 2048×2048 / 2.08 s captures (9–30 s/frame); stay at 1024×1024 (~0.5 s exposure, ~1.5 s wall time) to fit the wall budget.
   - Increase optical magnification (not just pixel count) and boost contrast (objective aperture / slight underfocus) so small particles clear the noise floor.
   - Track per-frame `pixel_size_nm` and stage offsets across binning changes to prevent scale/coordinate mismatches.
