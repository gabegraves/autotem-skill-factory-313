```json
{
  "root_cause": "The frames are bright-on-dark (about 3 counts of background, particle peaks of 1,200–10,000 counts), but `read()` only accepts a frame when the 95th-percentile block mean reaches 250 (512 px) or 1800 (1024 px) counts, which a dark background cannot reach at the 0.7 s cap. The lit-fraction and corner tests then read the sparse particle map as beam clipping and spread the beam (seed 1 peak fell 6006→2677→1342), so both pilots used up their 5 attempts and `_features` never ran on clearly visible particles. This is a gate failure, not a blank hole or low specimen signal.",
  "broken_assumption": "That every usable frame is bright-field, with a bright uniform background whose level measures dose and whose spatial extent measures beam coverage. Here the background carries no signal, so `level`, `lit_fraction` and `corner_ratio` describe particle density, not illumination.",
  "orthogonal_check": "Dose linearity plus constellation repeat at a fixed stage position: after an exposure change of factor k, the pedestal-subtracted bright tail (p99.9 minus median) must scale by about k, and at least 70% of the 6-sigma peaks must recur at the same pixels. If the signal stays flat (seed 2 at 17,500x: max 35–38 over five frames while the code escalated exposure), no specimen signal is reaching the camera, so backtrack by retracting the objective aperture, restoring the intensity and changing magnification. If the peaks do not repeat, it is noise.",
  "repair_plan": [
    "1. Take a control frame before inserting the objective aperture and classify polarity from tail asymmetry of (image − median)/MAD. Keep the 10 um aperture only if a paired frame shows higher particle-peak SNR; otherwise retract it. The skill currently inserts it blind, so whether it causes the dark background is untested.",
    "2. In bright-on-dark mode, replace the `level` gate with S = (p99.9 − median)/MAD on a 2x2-binned frame. Accept when S >= 25 and there are at least 10 connected components of >= 4 px above 6 sigma. Scale exposure by target/S, raise the cap to 1.0 s, and shorten only on saturation.",
    "3. Skip the lit-fraction and corner tests unless the median background exceeds about 50 counts, and never spread the beam in response to them on a dark background. If dose is still short at maximum exposure, condense the beam toward field-filling instead.",
    "4. Add the dose-linearity and repeat guard after each exposure change, and bound the pilot by time (about 12 s) rather than 5 attempts, so exposure-ramp frames do not consume the retry budget.",
    "5. In `_features`, use (image − local median)/local robust sigma instead of dividing by a 3-count background, fix polarity once from step 1 instead of per frame, and survey at <= 5.5 nm/px with 0.5–1.0 s exposures."
  ],
  "experience_note": "Determine contrast polarity from the first frame and set exposure on particle-peak SNR; mean background brightness and lit-fraction gates are meaningless when the background is dark."
}
```

Not checked: I did not run the skill or the twin, and worked only from the telemetry, the analyst report and the code. Three things remain unknown:
- Whether the dark background comes from the 10 um aperture or is how the twin always renders.
- Why seed 2's first five frames stayed flat.
- Whether detection, registration and the stage-offset calibration work once the gate passes.
