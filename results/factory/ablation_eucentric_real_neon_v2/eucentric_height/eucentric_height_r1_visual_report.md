1. **Illumination & FOV geometry:** The beam is tightly condensed and strongly astigmatic: a tiny ~45°-tilted ellipse slightly left of center covering only ~1–2% of the FOV (matching `saturated_frac` 1.1–1.3%). The rest of the detector is unilluminated black.
2. **Specimen & contrast cues:** Zero specimen features, particles, or support film are visible. The beam core is flat-white saturated (~2.06M max); the ~9–10 contrast comes purely from the beam-to-dark edge, not specimen contrast.
3. **Frame-to-frame motion / focus change:** Frames #0–#2 are static (mean 18.7k). Frames #4, #5, and #12 widen slightly (mean up to 24.4k, contrast down to 8.9) from minor beam/focus change, with negligible centroid shift. Tracking locks onto the stationary beam envelope instead of tilt-induced specimen motion.
4. **Actionable optical fix:**
   - **Beam:** Expand C2 intensity, correct condenser stigmation, and center beam shift to overfill the FOV uniformly.
   - **Exposure:** Reduce exposure or spot current until unsaturated (`saturated_frac = 0%`).
   - **Cropping:** Do not crop the current spot (tiny, saturated, featureless); crop an interior ROI only after spreading reveals unsaturated specimen texture.
   - **Mag & tilt:** Confirm visible specimen landmarks at ~2–7 kx before starting the alpha-tilt wobbler (±10–15°, 2–5 µm Z steps).
