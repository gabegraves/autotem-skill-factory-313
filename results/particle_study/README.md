# Particle transfer study

This study predates the [powder and reference-image experiments](../mixture_study/). Here “current” refers to the [locator from this study](../mixture_study/previous/find_particles.py) paired with the same [counter](../../skills/raster_count.py) we still use. The [main report](../../README.md) identifies the final procedures.

## Plan fixed before the paired runs

We want a procedure that finds, measures and counts individual particles across different backgrounds. A detector can miss a particle entirely, mismeasure its dimensions or locate it in the wrong frame. Counting can also split one object into several bright or dark spots. We will test those errors separately. Only the evaluator knows the specimen and the reference particles.

We archived the two procedures from `72d1177` in [baseline/skills](baseline/skills/). The [first transfer runs](../checked_2286959/transfer/) informed development. They used three random size and shape queries per material. Nine of 15 queries selected nothing. The experiment below keeps that test and adds a separate one.

| Panel | Seeds | Cases per version | Question |
|---|---|---:|---|
| Original localization | 51, 53, 54 | 15 | What happens when the original random query has targets or is empty? |
| Targeted localization | 55, 57, 68 | 15 | How well can we find a population expected to exist? |
| Counting | 51, 53, 54 | 15 | Can we count a two-micrometer square on different supports? |

The new localization queries use the materials' nominal shapes and dimensions and the same ranges as the challenge. We chose them before measuring these cases. The stage, optics, scoring, matching tolerance and camera noise follow the same simulator settings in both versions. The query is fixed for all three starts per specimen. We retain any unexpectedly empty case and report it separately.

| Specimen | Diameter range (nm) | Aspect ratio |
|---|---|---|
| FeOx core-shell particles | 10–30 | 1–1.6 |
| MgO cubes on lacey carbon | 20–60 | 1–1.6 |
| Small MgO cubes | 10–30 | 1–1.6 |
| Silver nanoprisms | 20–60 | 1–1.6 |
| Needles on holey carbon | 40–120 | 3–50 |

Use fresh Chrome twins and the same pins for each pair. Retain failures. Count localization successes at F1 ≥ 0.60. Track matches, predictions and references, false alarms on empty queries and the original F1 convention. Report count successes at relative error ≤ 15% and absolute errors for sparse fields. The two localization panels answer different questions and their results must stay separate. All seeds are reused local validation seeds. These five materials are now development materials.

Select procedures using development images first. Keep a change only if it preserves all official development and validation passes and shows an improvement on alternate materials. Check timing and the worst errors alongside the pass count. The original five-task replay and camera traces remain available for comparison.

## Isolating the position error

In the first targeted run, the baseline reported 739 centers for 801 iron oxide particles at one start. Only 12 matched. On the two neighboring starts, every reported center matched. We recorded fresh images at the problematic start and at a successful start, and repeated the experiment with small MgO cubes. We used these diagnostics during development.

The initial image and the survey use different focus settings. An edge that appears bright in one image can be dark in the other. The old registration chose the strongest positive correlation. We compared it with the strongest negative correlation while keeping every local detection, relative tile displacement and rotation fixed. The change moves the mosaic as a unit before applying the search boundary. For this test the sign with the stronger correlation wins, using camera data alone.

| Repeated case | Positive peak strength | Negative peak strength | F1 with positive sign | F1 with negative sign |
|---|---:|---:|---:|---:|
| Iron oxide, seed 55 | 23.62 | 10.04 | 0.9381 | 0.0093 |
| Iron oxide, seed 57 | 7.67 | 18.52 | 0.0053 | 0.9426 |
| Small cubes, seed 57 | 6.95 | 11.12 | 0.0000 | 0.3770 |

The negative peak moved the second mosaic by 1,649 nm. Matches rose from 4 to 715. The first row shows why always reversing the contrast fails. The third shows what the correction leaves unsolved. After alignment 46 of 48 reported centers matched, yet the field contained 196 targets.

Run `.venv/bin/python scripts/registration_ablation.py` after installation. The [paired captures](registration/) store the 512-pixel reference and first survey image binned by summing each 2×2 block, with a constant offset removed losslessly. They include the baseline's per-tile detections and geometric transforms. Only the offline grader uses reference offsets. This experiment isolates the initial translation. A live run can take a different path and acquire additional images.

## Reproducing the panels

From the repository root after setup, run the following commands. Both write to scratch directories. Each command evaluates 45 cases. A new run may differ because of camera noise.

```bash
.venv/bin/python scripts/particle_study.py --skills results/particle_study/baseline/skills --out results/tmp/before
study_skills=$(mktemp -d)
cp results/mixture_study/previous/find_particles.py skills/raster_count.py "$study_skills/"
.venv/bin/python scripts/particle_study.py --skills "$study_skills" --out results/tmp/after
```

## A live check of the sign change alone

We made one change to the archived locator. We tested both signs on the first tile and used the sign with the stronger correlation for all matches back to the starting image. The [15 Chrome runs](sign_only_replay.json) passed all six development cases on the standard powder. On the targeted transfer queries the change passed 3/3 on iron oxide, 0/3 on small cubes and 1/3 on silver nanoprisms. These were diagnostic reruns on selected materials. They prompted separate work on the detector.

The [patch](sign_only.patch) applies to the archived locator. To reproduce the intermediate source without changing any evaluated file, run these commands from the repository root.

```bash
mkdir -p results/tmp/sign-only
patch -o results/tmp/sign-only/find_particles.py results/particle_study/baseline/skills/find_particles.py results/particle_study/sign_only.patch
sha256sum results/tmp/sign-only/find_particles.py
```

## Replication decision

The first archived count panel and the baseline rerun both passed three cases. Individual counts moved by as many as nine particles. We therefore added a second independent camera run of every paired panel before checking the final candidates. Report both runs in order, including all misses. Camera repeats share the same specimens, starting states and queries. They measure sensitivity to noise and do not increase the number of distinct starts.

The random panel uses three queries shared by all five materials. A query with no targets can never pass the official F1 rule. The first nine empty cases cap the possible score at 6/15, and we separately count empty answers. The targeted panel uses different starts, including two materials whose query ranges were already tested at another position. Iron oxide contributes most of the targets, so results by material matter more than pooled recall. This study measures development progress on known materials. It does not estimate jury performance.

## Three views of the same origin

On the small-cube images the winning peak was weak. A single patch of unrelated texture can look like a match. We estimated the shift between consecutive survey tiles first. Each tile then gives an estimate of the starting point, once for each sign. We add the strengths of peaks whose sign agrees and whose implied origins are within three binned pixels. The winning group sets the origin. A single high peak can still win if the images disagree.

The [geometry-only change](consensus.patch) kept the archived detector. In [21 further Chrome trials](consensus_replay.json) it passed the six standard development cases and 8 of 15 targeted cases. Iron oxide passed three times, silver twice and needles three times. Neither set of cubes passed. All 104 positions reported on small cubes matched, but there were 573 targets. Better alignment alone could not recover the missing particles. The sign and agreement rules were developed on these materials. Both examples of reversed contrast used the same starting seed.

## A separate test of the support

The five existing examples change particle geometry, material, density and support together. To test the influence of background contrast we also specified a [new mixture](powder.json) before running either procedure on it. It combines cubes, spheres and rods on lacey carbon. Only the thickness of the support changes, from 8 to 40 nm. We use the three original random queries and counting regions on starts 51, 53 and 54. We compared the archived and selected versions for each combination, 24 trials in total, after selecting the procedures. We retained failures without tuning on these results. This is one additional synthetic mixture of familiar constituents, on familiar starts.

## Which fix did the work?

We kept six [raw survey images](registration/small_cube_images.npz) of the same small MgO cubes. We changed the detection method and the sign of the first registration independently. The positions of the tiles relative to each other, rotation, size filter and matching rule are identical across all four rows. Use the registration replay above to recompute the [results](registration/MgO_small_cubes57.json).

| Detection | Reference contrast | Positions reported | Matched out of 196 | F1 |
|---|---|---:|---:|---:|
| Original | Same | 54 | 0 | 0.000 |
| Revised | Same | 152 | 0 | 0.000 |
| Original | Reversed | 48 | 46 | 0.377 |
| Revised | Reversed | 143 | 137 | 0.808 |

The original mask filled holes in the support film. A particle enclosed by a carbon strand could become part of one enormous connected component. We now limit the area of holes we fill and estimate the background along curved strands. A compact particle can stand out from that background. Solid cores and hollow rims need different diameter corrections. In this example the detector recovered 91 additional matches once the images were aligned. Changing detection alone still gave zero matches. The deployed procedure estimates the origin from three views. This controlled replay varies the sign on the first view alone.

## Localization development record

Gemini 4 Neon tested detection, sizing and the final stage move. GPT-6.3 Astra tested the two signs and agreement between tiles, integrated the changes and ran the paired checks. Both sessions were outside the factory. Their model call and token counts were unavailable. Times below are elapsed seconds per group of Chrome trials, with up to three twins running together. Offline processing is separate.

| Experiment | Chrome trials | Wall seconds | Outcome |
|---|---:|---:|---|
| [Archive and inspect development images](development/locator_baseline.json) | 18 | 210.15 | Six standard passes and three of twelve nonempty transfer cases. Included 36 additional focus-probe frames. |
| Reject weak isolated correlation peaks on all images | 20 | 152 | Two failures at the reference image, including one small-cube case. |
| [Limit rejection to weaker peaks](development/locator_intermediate.json) | 20 | 152.52 | Seven of twelve nonempty transfer passes. One sparse needle image still failed registration. |
| Apply the peak test to the fourth and later views only | 5 | 111 | Both powder checks and two compact-particle checks passed. One needle field still missed all targets. |
| [Change only the sign rule](sign_only_replay.json) | 15 | 114.78 | Six powder passes. All three small-cube cases failed. |
| [Use agreement across three views](consensus_replay.json) | 21 | 299.18 | Six powder passes and eight of fifteen targeted cases. |
| [Combine alignment and detection](development/locator_combined.json) | 12 | 124.42 | Six powder and three small-cube passes. Three larger-cube cases on thick lacey carbon failed. |

During approximately 510 seconds of offline development the first strand subtraction reduced the powder passes to five of six. It left narrow strand fragments that resembled rods. Restricting the second detector to compact shapes protected the rod search. Coarsening the images lost fine edge detail. The final method uses the original camera grid. It still misses weak particles at strand crossings, and the volume-equivalent diameter of a flat platelet is hard to infer from its projection.

## Removing false detections at strand crossings

Our [first combined version](development/before_rims/) passed 8 and 9 of the 15 targeted cases, up from 7 and 7. But it dropped from two silver passes to zero in both runs. It found more true prisms and also reported carbon edges. This regression prompted a further change. These panels were used in development.

On saved development images we examined the intensity along rays from the center of each candidate. A dark feature may resemble a particle after background subtraction, yet have no surrounding bright rim in the original image. The revised detector checks for that transition along at least three quarters of 48 rays. It applies the test to extra compact detections on a support web whose radius is at least two pixels. It leaves smaller candidates alone because they lack a resolved interior.

In [nine Chrome development checks](development/locator_rims.json) the revision passed all three silver and all three small-cube cases. It failed all three larger-cube cases on thick carbon. Those runs took 103.15 seconds of wall time. The two [original random panels](development/before_rims/random.json) each passed 2/15 before this revision. One small-cube result displayed F1 of 0.6000. The organizer's precision and recall calculation gave 0.5999999999999999 before rounding. We counted that case as a failure.

The [revised locator](../mixture_study/previous/find_particles.py) passed six development and six reused validation cases on the specified powder. The separate pilot took 46.61 and 117.16 seconds of wall time. On validation all six trials used five images. The later three took 71–78 seconds each under concurrent load, compared with 17–18 seconds for the first three. We run the organizer timing replays separately from the parallel studies.

**What changed on the other materials.** Targeted localization passed 12/15 in both runs, up from 7/15 in each. The larger MgO cubes on thick lacey carbon accounted for all three misses. One silver case scored exactly 0.60 in both runs. On the original random queries, six cases had targets. The locator passed 3/6 and 2/6, up from 1/6 and 1/6. Across nine empty cases it returned no positions seven and five times, compared with eight and six for the baseline. The extra detections improved recall at a cost in false alarms. We did not change the grader to credit empty answers.

## Paired results on Chrome

Each cell shows passes out of three starts, with the repeat after the slash. Each repetition uses new camera noise on the same cases. Mean F1 gives each case equal weight. We compute it from match, prediction and target counts before rounding. Read the panels separately.

### Targeted localization

| Material | Baseline passed | Revised passed | Baseline mean F1 | Revised mean F1 |
|---|---:|---:|---:|---:|
| Iron oxide | 2 / 2 | 3 / 3 | 0.632 / 0.635 | 0.943 / 0.942 |
| MgO, lacey support | 0 / 0 | 0 / 0 | 0.022 / 0.022 | 0.363 / 0.367 |
| Small MgO cubes | 0 / 0 | 3 / 3 | 0.175 / 0.147 | 0.803 / 0.820 |
| Silver prisms | 2 / 2 | 3 / 3 | 0.520 / 0.478 | 0.756 / 0.756 |
| Needles | 3 / 3 | 3 / 3 | 0.801 / 0.801 | 0.801 / 0.801 |
| All 15 cases | 7 / 7 | 12 / 12 | 0.430 / 0.416 | 0.733 / 0.737 |

[Baseline](baseline/targeted.json) · [Baseline repeat](baseline/repeat/targeted.json) · [Revised](current/targeted.json) · [Revised repeat](current/repeat/targeted.json)

### Original random localization

| Material | Baseline passed | Revised passed | Baseline mean F1 | Revised mean F1 |
|---|---:|---:|---:|---:|
| Iron oxide | 0 / 0 | 1 / 1 | 0.189 / 0.190 | 0.280 / 0.279 |
| MgO, lacey support | 0 / 0 | 0 / 0 | 0.000 / 0.000 | 0.146 / 0.143 |
| Small MgO cubes | 0 / 0 | 1 / 0 | 0.080 / 0.060 | 0.214 / 0.192 |
| Silver prisms | 0 / 0 | 0 / 0 | 0.061 / 0.061 | 0.190 / 0.190 |
| Needles | 1 / 1 | 1 / 1 | 0.205 / 0.205 | 0.222 / 0.222 |
| All 15 cases | 1 / 1 | 3 / 2 | 0.107 / 0.103 | 0.211 / 0.205 |

[Baseline](baseline/random.json) · [Baseline repeat](baseline/repeat/random.json) · [Revised](current/random.json) · [Revised repeat](current/repeat/random.json)

### Counting

| Material | Baseline passed | Revised passed | Baseline total absolute error | Revised total absolute error |
|---|---:|---:|---:|---:|
| Iron oxide | 3 / 3 | 3 / 3 | 4 / 3 | 4 / 6 |
| MgO, lacey support | 0 / 0 | 2 / 2 | 88 / 86 | 8 / 9 |
| Small MgO cubes | 0 / 0 | 2 / 1 | 141 / 165 | 8 / 9 |
| Silver prisms | 0 / 0 | 0 / 1 | 103 / 93 | 4 / 3 |
| Needles | 0 / 0 | 3 / 3 | 74 / 71 | 0 / 0 |
| All 15 cases | 3 / 3 | 10 / 10 | 410 / 418 | 24 / 27 |

[Baseline](baseline/count.json) · [Baseline repeat](baseline/repeat/count.json) · [Revised](current/count.json) · [Revised repeat](current/repeat/count.json)

## Counting development record

The original multiscale detector treated separate corners of a crystal, needle tips and bends in the support as independent particles. The [revised procedure](../../docs/stitching.md) follows straight objects to their endpoints and measures localized contrast above connected strands. Gemini 4 Neon developed the image processing. Astra compared intermediate versions and verified the two camera repetitions. Model calls and tokens in the development sessions were unmetered.

The [experiment log](development/count_experiments.tsv) records 36 Chrome cases for the image cache, five recaptures, 20 additional focus-probe images and six further live trials. The live groups took 592.2 seconds of elapsed time in total. The offline groups took 1,049.7 seconds on cached data. Experiment names in the log identify local development scripts. The repository includes the final procedures, measurements and regression tests. The original scratch scripts and full cache are omitted.

Reducing defocus lost contrast. Rigid lines missed curved strands. Smoothing and shrinking the image before tracing paths left fragments along strand edges. A single image cannot distinguish projected phase from absorption reliably. The detector uses the inverse Laplacian only to find broad directional structures. It measures localized contrast on the full grid and combines nearby corners. Before the last stitching correction it passed [26 of 36 cached development cases](development/count_cached.json) and [five of six fresh checks](development/count_smoke.json).

An [earlier revision](development/count_pilot.json) passed 9 and 10 of 15 transfer cases and all six gold cases on both splits. Yet it counted only nine of 75 synthetic particles when a dense population lay outside the box. It mistook dense dots for a connected support. We kept the stricter test for directional structure and more conservative merging of adjacent objects, despite an initial drop of one transfer pass in one run. The selected procedure counted 74 of 75 on that same image sequence. All [stitching](../../tests/test_raster_stitch.py) and [shape](../../tests/test_particle_transfer_count.py) tests passed with the selected procedure.

The [first selected version](development/before_joint_stitching/) passed 9/15 twice. Review exposed a separate error. Finding a rod in one view caused the stitcher to discard peaks in another, even if the rod was outside the box. We reproduced it on synthetic fields and corrected how two kinds of detection are combined. The [regression test](../../tests/test_particle_transfer_count.py) verifies that an independent particle survives and a peak lying on the same rod is counted only once. The correction did not change acquisition or the per-image detectors.

The new camera runs both passed 10/15. Individual counts moved even on fields without rods. We cannot attribute a one-case change to the stitching fix. Across 15 alternate fields the sum of absolute count errors fell from 410 to 24 and from 418 to 27. The needle counts were exact on all three starts in both runs. The silver fields contained just one or two targets. One mistake exceeds the 15% tolerance. Only one of six silver measurements passed. The improved count totals do not establish that each counted object was the right one.

## What transferred to a new mixture?

The [support study](support.json) used the preselected powder recipe. We measured the four combinations after selecting the code, without changing the skills in response. The random requests were identical. Both thicknesses had 233, 5 and 9 targets for localization and 34, 42 and 47 particles in the counting regions. The [first comparison](development/before_joint_stitching/) preceded the synthetic stitching correction. We then repeated all 24 checks on the same mixture and show the new results below. The second comparison therefore reuses the mixture. We did not tune to its scores. Each version has one camera run per combination. These are six repeated task and start combinations under two support conditions.

| Carbon | Procedure | F1 on seeds 51, 53, 54 | Localization passes | Counts on seeds 51, 53, 54 | Counting passes | Wall seconds |
|---|---|---|---:|---|---:|---:|
| 8 nm | Earlier | 0.255, 0.400, 0.235 | 0/3 | 145, 276, 212 | 0/3 | 73.7 |
| 8 nm | Revised | 0.839, 0.600, 0.571 | 2/3 | 23, 38, 29 | 1/3 | 90.2 |
| 40 nm | Earlier | 0.000, 0.000, 0.200 | 0/3 | 64, 156, 98 | 0/3 | 56.7 |
| 40 nm | Revised | 0.589, 0.000, 0.462 | 0/3 | 33, 40, 41 | 3/3 | 61.1 |

The revised counter passed four of six cases in each comparison. The locator passed one in the first and two in the repeat, with the same code. One repeat landed at the 0.60 cutoff. On the round-particle query the repeat matched 172 of 233 targets on thin carbon and 98 on thick carbon. The two rod queries matched seven of 14 on thin carbon and three of 14 on thick carbon. The strand correction deliberately accepts only compact shapes, so rod localization depends on the original segmentation. A future test could fit rods directly on the support network. These results offer little evidence of reliable localization on mixed specimens.

Using the temporary directory from the panel instructions above, repeat the 24 trials with `.venv/bin/python scripts/support_study.py --current-skills "$study_skills" --out results/tmp/powder.json`. The extra timings are elapsed wall seconds for six trials with up to three simulators. Each trial in the JSON also reports its own skill time.

## What to verify

The recorded revision identifies the evaluation harness. We ran candidate files from scratch directories while development continued. To identify the procedure itself use its SHA-256, which can differ from the procedure in that harness commit. The isolated checks record the first 12 characters of each hash. The organizer runs record all 64. The [receipt checker](../../scripts/check_receipts.py) checks both against the files in the repository and recalculates transfer decisions and scores, including scores in the original Harbor comparison. It uses only the saved measurements.

The [three-seed](current/upstream_val3.json) and [six-seed](current/upstream_val6.json) timing replays each started a new Chrome twin. We ran one at a time after the parallel experiments. The [isolated development](current/isolated_dev_seeds.json) and [isolated validation](current/isolated_val_seeds.json) groups used a separate twin per case and ran concurrently, taking 181.12 and 180.86 seconds respectively. Camera noise, host load and instrumentation can all change the measured times. The [earlier measurements](../checked_2286959/) remain available.
