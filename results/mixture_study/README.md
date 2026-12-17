# Measuring particle outlines on carbon

On the 40 nm support, the old locator reported no rods in a field containing five. The new detector found three, with no false calls, in the [same four camera views](example/field.json). It refits particle outlines on the raw image and checks both ends of a possible rod. This first version missed a control on a separate needle specimen. The [follow-up](alignment/) tests the change to image registration that we kept in the submission.

![A recorded zinc oxide rod, fitted tips and average localization F1 by carbon thickness](../../docs/figures/powder.png)

**Figure 1.** The scale bars span 50 nm. The two images show the same crop from the third survey tile, with yellow marks at the measured tips and center. Circles and squares compare the old and fitted detectors in the first experiment. Each point averages three questions asked twice on the same powder. The recorded example illustrates the mechanism and is separate from the repeat measurements.

## Where the detections went

A carbon strand can cut through a particle. Removing the strand leaves a short, narrow patch. Measuring only that patch makes a compact grain look too small or too long. The earlier method also rejected elongated patches on the strand network because they often came from the carbon itself.

We saved six surveys on [one powder](../particle_study/powder.json) and verified that offline analysis reproduced the old detections and positions exactly. The compact query requested diameters of 20 to 60 nm and aspect ratios of 1 to 1.6. We first assigned each correct match once. For each missed target we checked the nearest candidate within the grader's tolerance and recorded the first applicable reason for exclusion. Aspect precedes size in this breakdown.

| Carbon thickness | Targets | Matched | No nearby candidate | Wrong aspect | Wrong size | Other | Matched after fitting |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 nm | 233 | 172 | 27 | 19 | 13 | 2 | 189 |
| 40 nm | 233 | 95 | 58 | 40 | 36 | 4 | 135 |

On the thicker film, 80 of 138 missed particles had a nearby candidate. The size and shape filters had rejected 76 of those 80. We measured the dark-to-bright edge along 32 rays in the original image. When at least 90% of the rays supported an edge, the fitted center, mean radius and elongation replaced the fragment measurements. This recovered 40 of the 76 without losing any of the 95 earlier matches. The other 58 targets without a candidate remained out of reach of that change.

For rods we measured parallel sides and looked for an intensity transition at each end. We rejected a segment if the contrast continued beyond the tips. This distinguishes some straight sections of carbon from finite rods. It still misses rods at crossings. The two rod queries on this field contained five and nine targets, four in common.

| Same six saved surveys | Mean F₁ |
|---|---:|
| Original detections and filter | 0.487 |
| Accept compact aspect ratios up to 2 and lower the compact diameter floor by 30% | 0.520 |
| Fit outlines and measure rod ends | 0.811 |

The [development record](development.json) also gives 0.452 for a first attempt at the simple comparison that lowered the size floor for rods too. We corrected that comparison by using unchanged rod results. The two diagnostic substitutions there use known geometry or missing positions outside the procedure to investigate the errors. They are excluded from all scores.

## Paired live comparison

The [plan](plan.md) specifies the comparison and acceptance criteria. We kept the same 20,000-fold initial magnification and four 14,000-fold survey views. We alternated the order of the two programs and started a fresh Chrome twin for every reading. The grader used a distance tolerance of half the equivalent particle diameter plus 5 nm. It required F₁ of at least 0.60. We recomputed the metric from unrounded precision and recall and weighted each query equally.

Each layout has three queries on two film thicknesses. Each was read twice. The repetitions measure camera variation. They share targets. All three starts were familiar. We fixed the [code and recipes](freeze.json) before looking at the two additional layouts. Both new powders contain more rods by number and change several properties at once, so we cannot isolate a single cause of the difference between layouts.

| Layout | Previous passes | Fitted passes | Previous mean F₁ | Fitted mean F₁ | Fitted mean precision | Fitted mean recall |
|---|---:|---:|---:|---:|---:|---:|
| [7, used for development](layout_7.json) | 2 + 2 | 6 + 6 | 0.573 | 0.798 | 0.972 | 0.689 |
| [37](layout_37.json) | 1 + 1 | 4 + 3 | 0.509 | 0.560 | 0.893 | 0.457 |
| [81](layout_81.json) | 2 + 2 | 4 + 4 | 0.453 | 0.666 | 0.961 | 0.546 |

On layout 7 the mean increased from 0.686 to 0.835 on 8 nm carbon and from 0.460 to 0.761 on 40 nm carbon. On the other two layouts together it rose from 0.481 to 0.613, with passes rising from 6 to 15 of 24. The fitted detector was usually right about what it reported, but on these two layouts it recovered only half the requested particles on average.

## Why this version failed the controls

On the five earlier materials we required at least 12 of 15 targeted checks on **both** repetitions. The [first](revised/targeted.json) passed 12 with mean F₁ of 0.751. The [repeat](revised/repeat/targeted.json) passed 11 with mean F₁ of 0.736. The large magnesium oxide cubes failed all three starts both times. On start 57 of the needle specimen, both runs returned 16 positions for 24 targets. The first matched all 16 and the second matched ten. An [older version](../particle_study/development/before_rims/targeted.json) had matched 11 of 16 on this same case. We retained the failed result.

The [random questions](revised/random.json) and their [repeat](revised/repeat/random.json) each yielded three passes on six nonempty queries and eight correct empty answers on nine empty ones. Empty target sets receive zero even for a correct empty answer. The earlier [counting procedure](../../skills/raster_count.py) did not change.

## Timing the same procedures

During our first timing run a separate set of three AutoTEM development simulators ran part of the time. We preserved both [overlapping runs](revised/concurrent/) and started the comparison over with one simulator. We tested the [previous submission](timing_control/) first, then the fitted detector on the same CPU cores. The four other files were identical. Time is mean elapsed time for the locator. The score includes all five procedures.

| Measurement | Three starts | Score | Locator | Six starts | Score | Locator |
|---|---:|---:|---:|---:|---:|---:|
| Initial replay with overlapping work | 15/15 | 0.96693 | 17.13 s | 30/30 | 0.96393 | 19.58 s |
| Previous code, separate simulator | 15/15 | 0.97313 | 13.03 s | 30/30 | 0.97360 | 12.95 s |
| Fitted detector, separate simulator | 15/15 | 0.97512 | 12.40 s | 30/30 | 0.97508 | 12.02 s |

The separate timing runs cleared the 0.970 minimum. The first version still failed the required needle control. In a separate [offline check](alignment/cost.json) we timed just initial registration across three views and detection on four stored images per start. The previous and fitted versions each used about 1.37 CPU seconds per survey on the six development starts. This comparison excludes acquisition, stage motion, registration of the fourth view and final filtering.

To recreate each timing arm, copy the five files from `skills/` to a new directory. Replace its locator with [the previous version](previous/find_particles.py) or [the fitted version](revised/find_particles.py). Pass the directory to `scripts/replay_organizer.py --skills` with the same output and seed options as in the main instructions.

## Reproduce the comparison

After the [installation steps](../../README.md), run these commands from the repository root. The first three work offline. The last runs all 72 Chrome trials and requires a new destination.

```bash
.venv/bin/python scripts/replay_powder_field.py
.venv/bin/python scripts/plot_powder.py --out results/tmp/powder.png
.venv/bin/python scripts/check_receipts.py
.venv/bin/python scripts/mixture_study.py --out results/tmp/powder-replay
```

## Additional development work

The first 12 Chrome trials comprise six original captures and six cold pilot runs. They used 490.5 seconds inside the skills and 595.2 seconds summed over trials including startup. A separate focus sweep acquired 27 probe images on three starts. The first probe launcher failed during import, before taking an image. Offline tests used stored pixels. We tried different contrast thresholds, diameter corrections, smoothing and projected shapes. Simply accepting more elongated objects let carbon fragments through. On a single projection, even a long rod can look compact when it points along the beam.

In parallel, Gemini 4 Neon tried a rod detector in a [separate experiment](alternate.json) on six development starts. It checked fringes on both sides of a rod as well as the tips, and used a wider filter to align images recorded at different focus settings. Twelve capture trials took 139.5 seconds of wall time. The 34 live tests took 525.6 seconds. The prototype passed six of six reference powder cases, but only two of six queries for larger rods on thick carbon and neither compact query there. We did not use this code in the submitted procedure. The queries and starting states differ from those in the table.

The 72 paired powder trials used 4,901 seconds summed over skill calls. They ran concurrently with other work and were not used to compare execution times. The two targeted and two random panels added 60 trials and 3,268 seconds summed over skill calls. Each of the 60 isolated checks on the five standard tasks used a separate twin. We retained the overlapping timing runs and repeated the timing checks with one AutoTEM simulator. The development sessions after the bounded repair loop did not meter model requests or tokens consistently. These counts cover the recorded measurements only.
