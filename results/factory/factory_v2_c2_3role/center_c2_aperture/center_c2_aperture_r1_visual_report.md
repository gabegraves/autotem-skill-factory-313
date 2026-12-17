1. **Illumination & FOV geometry**
   - At 20 kx (`15.84 nm/px`), only converged `#1` (`dark=56%`) fits inside the FOV; it is off-center and elliptical (strong C2 astigmatism in seed 1, mild in seed 2).
   - Intermediate discs (`#0`, `#4`, seed 2 `#2`; `dark=2–27%`) clip 2–3 frame borders, biasing raw centroids.
   - Spread frames (seed 1 `#2`, `#5`, `#39`/`#43`; `dark=0%`) completely overfill the FOV—no visible beam edge, only noise.

2. **Intensity / exposure cues**
   - Converged `#1` (`mean=5728–6832`, `c=8.6–9.1`) saturates into a flat white core, erasing flux gradients.
   - Partial discs (`#4`, `mean~5000`) are bright and uniform; over-spread frames drop to `mean=939–1822` (`c=0.06–0.08`), showing featureless noise.

3. **Frame-to-frame motion / expansion symmetry**
   - Expansion is non-concentric: varying C2 intensity drives lateral drift and border clipping (seed 1 shifts upper-left `#0` to lower-left `#1`/`#4`; seed 2 flips lower-left `#0` to lower-right `#1`/`#2`/`#4`), confirming off-axis C2 misalignment.

4. **Actionable optical fix**
   - Lower magnification (~2–5 kx) so both focus discs stay unclipped (~25–70% FOV diameter; reject border-touching frames) and shorten exposure to prevent crossover saturation.
   - Center crossover with `beam_shift`, then toggle C2 symmetrically across crossover (underfocus vs. overfocus).
   - Fit unclipped ellipse centers (astigmatism-robust) and adjust C2 aperture X/Y to zero the underfocus-vs-overfocus displacement, using `beam_shift` only to keep crossover centered.
