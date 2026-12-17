# When a weak reference shifts the whole survey

We tested a change to image registration after the [first fitted detector](../) failed one of the required checks. We froze the new procedure and two more [powder recipes](recipes.json) before testing either new specimen. The [plan](plan.md), [code hashes](freeze.json) and both camera runs are included.

## A position error on needles

One run returned 16 positions on a field with 24 needles, but only ten matched. We saved counts for that failure. We do not have its image, so we cannot attribute it to one cause with certainty.

In four new recordings of that start we observed the same count of 16 predictions. All 16 matched on all four recordings. Their positions moved together. We paired each prediction with its nearest eligible reference particle, took the median horizontal and vertical residuals and measured the length of that vector. This estimates the common displacement of the survey. Individual particles can have larger or smaller errors.

| Recorded field, start 57 | Original registration | Revised registration | Matches before and after |
|---|---:|---:|---:|
| 1 | 16.56 nm | 2.65 nm | 16 of 24 |
| 2 | 17.79 nm | 1.61 nm | 16 of 24 |
| 3 | 15.40 nm | 3.14 nm | 16 of 24 |
| 4 | 18.97 nm | 1.64 nm | 16 of 24 |

The survey uses a different focus from the first image. A bright and dark edge can switch places, so matching the strongest signed feature can put the origin on either side of a needle. We kept the existing alignment between survey tiles. When the best agreeing reference peak was weak, we also matched the absolute contrast. We used the alternative only when at least two views agreed and their summed peak strengths were higher. A strong peak still uses the original signed match.

We tested [other filters](alternatives.json) on saved development images. A wider filter reduced the error on the four repeats but raised it to 21.01 nm on development start 1. The conditional change left that start at 3.56 nm. On 30 other recorded surveys it left 29 first-tile origins unchanged to 0.001 nm. The remaining one shifted by 1.79 nm. Those 30 distances compare two estimates of the origin. They are not errors against a known origin.

The [replay](../../../scripts/replay_alignment.py) reads the actual reference and the first three survey images binned by summing each square of four pixels. It changes only the common translation of the same predictions. The [measured residuals](residuals.json) show better agreement on the four recordings without any change in their pass count. The procedure never sees reference particles or image offsets from the evaluator.

## Paired powder tests

We compared the [previous submission](../previous/find_particles.py) with the [combined procedure](../../../skills/find_particles.py) on the same queries, one fresh Chrome twin per reading. Both the detector and registration changed. These results do not isolate their individual contributions. Each row covers two carbon thicknesses and three queries per thickness. We repeated the six readings with new camera noise. Each pair of counts gives the successful queries in the first and second runs, out of six each. Each field has equal weight. Precision is zero for an empty prediction.

| Layout | Previous passes | Revised passes | Previous mean F₁ | Revised mean F₁ | Revised precision | Revised recall |
|---|---:|---:|---:|---:|---:|---:|
| [7, development](layout_7.json) | 2 + 2 | 6 + 6 | 0.485 | 0.816 | 0.980 | 0.709 |
| [11](layout_11.json) | 1 + 1 | 2 + 2 | 0.233 | 0.390 | 0.645 | 0.305 |
| [64](layout_64.json) | 2 + 2 | 4 + 4 | 0.458 | 0.703 | 0.944 | 0.580 |

On layout 7 the earlier locator averaged 0.573 in the first study and 0.485 here. Both baselines passed 4 of 12. The earlier experiments on the original powder included a single pass out of six. Scores are sensitive to camera noise when only a few rods satisfy a query. We kept both cold comparisons and used a baseline measured alongside each revision.

Across the two new powders, **passes rose from 6 to 12 of 24 and mean F₁ rose from 0.346 to 0.546**. Each of the 12 combinations of layout, film and query was measured twice. Repeated questions can select the same particles. These measurements do not represent 24 different specimens.

| Carbon film, both new powders | Previous passes | Revised passes | Previous mean F₁ | Revised mean F₁ |
|---|---:|---:|---:|---:|
| 8 nm | 4/12 | 10/12 | 0.437 | 0.666 |
| 40 nm | 2/12 | 2/12 | 0.255 | 0.426 |

Every additional pass came on thin carbon. The thicker film still improved on average but the extra matches seldom got a query past F₁ of 0.60.

Layout 11 had a single eligible rod in the 40 to 120 nm range. Both versions missed it on both films in every repeat. For the 20 to 60 nm rods, the revised locator correctly found 11 of 18 on 8 nm carbon in each repeat. On 40 nm carbon it returned only two and three. All those positions were correct. Missed detections still dominate this specimen.

On layout 64 the revised locator passed the compact query on both films in both repeats. For the two rod queries on 8 nm carbon, it found 11 of 21 and 10 of 12 in both repeats. At 40 nm it found eight and six of 21, and five of 12 twice. None of those four readings passed. Across both new powders, the revised locator matched 64 of 104 requested rod positions at 8 nm and 29 of 104 at 40 nm. This total counts repeated readings and rods eligible for both size ranges. Mean recall over all queries on the thicker support across the two new powders was 0.311. The procedure can return precise positions for the particles we see and still miss most of a requested population.

## Five-material controls

We asked one material-specific question on three starts per specimen, then repeated the same questions. The locator received the requested size and aspect range. Only the evaluation script knew the material. The same five materials had already informed development.

| Material | First mean F₁ | Repeat mean F₁ | Passes per run |
|---|---:|---:|---:|
| Iron oxide | 0.943 | 0.942 | 3 and 3 |
| Magnesium oxide cubes on lacey carbon | 0.427 | 0.405 | 0 and 0 |
| Small magnesium oxide cubes | 0.834 | 0.823 | 3 and 3 |
| Silver nanoprisms | 0.734 | 0.734 | 3 and 3 |
| Needles on holey carbon | 0.801 | 0.801 | 3 and 3 |

The [first run](revised/targeted.json) and [repeat](revised/repeat/targeted.json) each passed 12 of 15. The mean F₁ values were 0.748 and 0.741. On the needle case both runs matched all 16 returned positions and missed eight of 24 targets.

We also ran the [original random queries](revised/random.json) and a [repeat](revised/repeat/random.json). Three queries repeat across five materials. Nine cases have no targets. The grader assigns F₁ of zero even for a correct empty prediction, so at most six cases can pass. The locator passed four and three of the six nonempty cases and correctly returned nothing in eight of nine empty cases in both runs.

## Benchmark and development cost

The [short replay](revised/upstream_val3.json) and [long replay](revised/upstream_val6.json) use the organizer's evaluator. All five procedures passed every check. The same start sometimes produced different particle lists. For example, start 54 contained 303 and 304 targets in these two runs. We used each run's own reference data.

We kept a second set of timings from the first clean installation of the reviewed archive (`4a8c952`). These are the same five procedure files, grader, simulator revision and validation starts. We used headless Chrome on a Linux workstation with a 64-core AMD engineering sample (128 logical CPUs). The reference grader starts its clock after preparing the microscope, stops it when the procedure returns, and rounds each duration to 0.1 s before averaging. The table reports mean elapsed time in seconds for one procedure. The last row sums those times for one start.

| Procedure | [First three](revised/upstream_val3.json) | [Repeat three](clean/upstream_val3.json) | [First six](revised/upstream_val6.json) | [Repeat six](clean/upstream_val6.json) |
|---|---:|---:|---:|---:|
| Autofocus | 2.20 | 4.93 | 2.13 | 5.33 |
| Eucentric height | 6.53 | 13.80 | 6.52 | 15.58 |
| Aperture alignment | 5.43 | 15.03 | 5.48 | 10.10 |
| Particle localization | 12.60 | 36.23 | 12.82 | 21.30 |
| Raster counting | 11.30 | 26.30 | 12.17 | 28.08 |
| All five | 38.07 | 96.30 | 39.12 | 80.40 |

The first runs passed 15/15 and 30/30 at 0.97540 and 0.97476. The clean installation passed the same checks at 0.94075 and 0.94974. It used 771.3 s of additional procedure time. These repeat scores fall below the study’s 0.970 timing criterion. We report them separately because the study used a paired timing control and the clean check ran later on a shared host. Reinstalling the software and changing the load together prevent attribution to either. The pass counts repeated. The timing criterion did not.

For the original timed comparison, both the [previous submission](../timing_control/upstream_val6.json) and the revision ran on the same set of 12 logical CPUs. The system launcher recorded that CPU assignment. It did not reserve those CPUs for this experiment. The previous locator took 12.95 s and the revision took 12.82 s per start. The [plan](plan.md) also checks the revised locator against 11.72 s from the earlier experiment, allowing five extra seconds. The later clean repeat took 21.30 s.

The [isolated development](revised/isolated_dev_seeds.json) and [isolated validation](revised/isolated_val_seeds.json) runs started a separate twin per task and start. All 60 passed. The locator used five camera frames in all 12 isolated cases. In all 12 autofocus cases the archived call lists show two advanced camera acquisitions. The old trace summary counted only the basic camera method and reported zero images. We corrected the logger for future runs. The reference evaluator uses final defocus to assess success. These development and validation results informed the decision. We have no independent jury measurements.

| Additional work for this revision | Number of trials | Sum of procedure times |
|---|---:|---:|
| Needle recordings for diagnosis | 10 | 160.7 s |
| Powder comparisons, both versions | 72 | 2,053.5 s |
| Two targeted and two random panels | 60 | 1,216.0 s |
| Five standard tasks in separate twins | 60 | 533.5 s |
| Sequential benchmark with three and six starts | 45 | 348.9 s |

The totals count simultaneous trials separately. For the sequential benchmark we added the grader's rounded execution times. A [fixed-image check](cost.json) timed only initial registration and detection. It did not include image acquisition or stage motion. The mean across six development surveys was 1.37 CPU seconds for the previous code and 1.36 seconds for the revision. We did not meter model calls and tokens for this separate development session.

## Reproduction

After [setup](../../../README.md#reproduce-the-results), run the following from the repository root. The first two commands work from saved data. The remaining commands launch new Chrome twins. Use fresh output directories. The recorded runs stay unchanged.

```bash
.venv/bin/python scripts/replay_alignment.py
.venv/bin/python scripts/check_receipts.py
.venv/bin/python scripts/mixture_study.py --study alignment --out results/tmp/paired
for run in first repeat; do
  .venv/bin/python scripts/particle_study.py --skills skills --panels targeted random \
    --out "results/tmp/control-$run"
done
```
