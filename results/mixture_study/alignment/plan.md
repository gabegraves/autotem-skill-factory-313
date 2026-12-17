# Aligning the survey to a weak starting image

We kept the first detector revision as a failed candidate. It improved both new powders in the [first experiment](../README.md) but missed a required needle control. On start 57, 10 of 16 predicted positions matched 24 targets. The original failure has counts only. In an [older run](../../particle_study/development/before_rims/targeted.json) 11 of 16 predictions matched the same 24 targets. Neither record tells us which pixels produced the error.

## Evidence used to design the next experiment

We recorded the needle specimen on six development starts and made four new diagnostic recordings of start 57. All four matched 16 positions. We can explain a source of position error without claiming to have recovered the original failure. In the new recordings the survey tiles agreed, but the estimated origin shifted. The median signed displacement of the returned centers from their nearest requested particles had magnitude 15 to 19 nm. Across the six other starts it was below 4 nm.

We tried smoothing and several ways to weight the edge in the recorded images. Matching absolute contrast reduced this offset to under 4 nm in all four diagnostic recordings, but pushed it above 10 nm in three other recordings. We therefore test absolute contrast only when signed contrast gives weak evidence. We will leave the detector, acquisition settings, tile count, size and shape filters, and other skills unchanged. This addresses the reference image, independently of the earlier change to particle measurement.

## Comparison

Use the same Chrome twin, grader, starting states and metric as in the [first plan](../plan.md). Compare the previous submission in df8bed7 against the new combination, with a fresh twin for every reading. Do not retest layouts 37 and 81. The two new [powders](recipes.json) use generator values 11 and 64. Their recipes differ in concentration, strand width, size and aspect ratio. The starts still request compact particles and two size ranges of rods. Freeze the procedure and recipes before measuring either powder. Keep all results, including empty fields and failed controls. Do not change the procedure in response to either new powder.

1. On the ten needle recordings, require the magnitude of the median displacement to be below 5 nm in each of the four repeats. No other start may lose a pass. This is a development check on fixed images.
2. On layout 7 require an increase of at least 0.10 in mean unrounded F₁, a mean of at least 0.58 and no decrease greater than 0.03 on either film. Require an increase of at least 0.05 across the two additional layouts and no decrease greater than 0.03 on either. Report both repeats and the separate means. Each arm has 36 readings on 18 fields.
3. On each earlier targeted panel require at least 12 of 15 passes, mean F₁ of at least 0.72 and no material below its earlier pass count in both repeats. On each random panel require two of six nonempty cases and five correct empty answers out of nine. Keep the random score including the unavoidable empty-query failures.
4. Run all five skills in isolation on development and local validation. Require all six development localization starts and no change to the other four procedure files. Repeat the unmodified organizer benchmark on three and six local validation starts. Require 15 of 15 and 30 of 30, both time-adjusted scores at least 0.970, and six-start locator time no more than 5 seconds above the prior 11.7167 seconds.
5. Use one AutoTEM simulator for timing, with no concurrent model generation, media encoding or other simulation by this project. Record any overlapping run separately. Since execution time enters the score, compare with the previous submission remeasured in the same session on the same CPU cores. Keep its time and score even if it is slower than the earlier measurement. Never replace a failing score with an estimate adjusted for machine load.

Keep the previous submission if these checks fail. No jury data or sealed sets enter this comparison.
