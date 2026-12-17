# AutoTEM

Gabe Graves and Chloe Isabella Tsang · Microscopy Hackathon 3 · [Challenge 3.13](https://github.com/christophys/MLM3_Challenges/tree/e87da644bd550933a3cc0ddb9ec11f6263c3587f/skill_factory), HU Berlin site

[Two-minute film](docs/autotem.mp4) · [Paper](docs/one_page_writeup.pdf) · [Five Python procedures](skills/) · [Model comparison](docs/harbor_comparison.md) · [Development logs](docs/per_task_development_logs.md) · [Contributions](DISCLOSURE.md)

The built-in alignment routine reported “Good” on six starts of a simulated transmission electron microscope. It brought the aperture closer to the center each time, but all six errors still exceeded the 0.01 limit. AutoTEM passed all six checks from the same starting conditions.

AutoTEM writes a Python file, tests it on the EDMORE digital twin, and returns measurements from the failed run to the writer. **The repair loop produced or improved working procedures for four tasks.** It failed to locate particles in six attempts. We built that procedure separately. All five run through AutoScript without a language model, network requests or access to simulator truth.

## December 17 grader update

The organizers made stage moves exact for particle localization and counting. We reran all five procedures unchanged on the updated grader and twin. They passed [30 of 30](results/checked_e87da64/upstream_val6.json) local checks on six reused starts at **0.96929**. A separate run on the first three starts passed [15 of 15](results/checked_e87da64/upstream_val3.json) at **0.97191**. [Scoring rules, per-task results and run files](REWARD_CARD.md) · [Failed attempts and controls](PITFALLS.md)

## Results in the paper and film

These measurements used grader `2286959` with EDMORE `aaf8d5f`, before the stage change.

We tested the files in [skills/](skills/) with the [organizers' evaluator](https://github.com/christophys/MLM3_Challenges/blob/22869598d4662abd09d95ef509d1f6e68bbcf054/mlm3/skills.py) on one Chrome twin. The [three-start run](results/mixture_study/alignment/revised/upstream_val3.json) passed **15 of 15** and scored **0.97540**. The [six-start run](results/mixture_study/alignment/revised/upstream_val6.json) passed **30 of 30** and scored **0.97476**. These are local measurements on starts we reused during development. The first three also appear in the longer run. The jury chooses its own three.

| Procedure | What it measures | Passed | Mean time | Score |
|---|---|---:|---:|---:|
| [Autofocus](skills/tem_autofocus.py) | Fit contrast rings from two images and adjust objective focus | 6/6 | 2.13 s | 0.99294 |
| [Eucentric height](skills/eucentric_height.py) | Measure displacement at opposite tilts and move the stage vertically | 6/6 | 6.52 s | 0.97874 |
| [C2 aperture](skills/center_c2_aperture.py) | Separate tilt from image shift, then measure the opening and move it | 6/6 | 5.48 s | 0.98205 |
| [Particle localization](skills/find_particles.py) | Register survey images and filter particles by size and shape | 6/6 | 12.82 s | 0.95903 |
| [Raster counting](skills/raster_count.py) | Merge repeated detections and count centers inside the requested box | 6/6 | 12.17 s | 0.96103 |

The grader divides each task’s pass fraction by one plus its mean execution time in seconds divided by 300, then averages the five scores. The times in the table sum to **39.12 seconds per start**. After a clean installation, identical procedure files again passed [15 of 15](results/mixture_study/alignment/clean/upstream_val3.json) and [30 of 30](results/mixture_study/alignment/clean/upstream_val6.json). Their scores fell to **0.94075** and **0.94974**. The longer run averaged **80.40 seconds per start**. The [timing comparison](results/mixture_study/alignment/#benchmark-and-development-cost) shows how the machine affects the score. We have only measured elapsed time on the simulator. We have not run these procedures on a physical microscope.

## Two experiments that changed the procedures

### A dark image still has a center

In an [early experiment](results/diagnostics/c2_observable_sweep_20261215T220434Z/report.md) Chloe held the aperture fixed and shifted the beam by 20 µm. The distance between the image centers at two intensity settings fell from 26.61 to 0.39 pixels. The aperture error stayed at 0.551.

We [repeated her measurement](results/diagnostics/c2_signal/) on the earlier simulator and deliberately turned the beam off for comparison. Both shifted images averaged about 3.19 counts per pixel, just like the blanked images. The algorithm was finding the center of camera noise. The current challenge starts with the beam on the lens axis.

The [first repair](results/factory/factory_v2_c2_3role/center_c2_aperture/center_c2_aperture_r1.py) followed bright ellipses and failed both initial tests. The [second repair](results/factory/factory_v2_c2_3role/center_c2_aperture/center_c2_aperture_r2.py) used two camera lengths to separate beam tilt from image shift. In scanning mode a known aperture move then gives the conversion from pixels to micrometers.

Over the six paired development starts, the [built-in routine](results/checked_2286959/vendor_c2.json) reduced the error from 0.271–0.357 to 0.021–0.050. [AutoTEM](results/checked_2286959/matched_c2.json) reached 0.00017–0.00065. On start 1 the two routines began at 0.34131 and ended at 0.04606 and 0.000232, respectively. The seven frames in the [film](docs/demo_storyboard.md) come from a separate recording of that start.

### Carbon strands hid the shape of particles

![Microscope view of a zinc oxide rod with fitted tips, and mean localization F1 on two film thicknesses](docs/figures/powder_aligned.png)

**Figure 1.** The same recorded zinc oxide rod before and after fitting. Yellow marks indicate both tips and the center. The plot compares the previous locator (circles) with the delivered one (squares) on our development mixture. Each point averages three queries on one film, each run twice.

On one 40 nm carbon field we missed 138 of 233 compact particles. Of those misses, 80 had a detection near the right position. The size filter rejected 36 of them and the shape filter rejected 40. We refitted outlines on the original image and checked for a bright rim at both ends of each rod, where the carbon strand often continued. On the [recorded four-view survey](results/mixture_study/example/field.json) we went from zero of five rods to three of five without a false call.

The [first revision](results/mixture_study/) improved mean F₁ from 0.573 to 0.798 on the original mixture and from 0.481 to 0.613 across two additional powders. It missed a required control on a separate needle specimen. The [follow-up](results/mixture_study/alignment/) tests whether the starting image and survey agree when the contrast is weak. The locator passed **all six original queries twice**, up from two per run. Mean F₁ rose from 0.485 to 0.816.

On two new powders specified before we measured them, the locator passed **12 of 24 checks**, up from 6. All six gains came on 8 nm carbon (4 to 10 of 12). On 40 nm carbon the pass count stayed at 2 of 12. The locator matched 64 of 104 requested rod positions on the thin film and only 29 of 104 on the thick one. The totals include two readings of each query and rods in both size ranges. On a separate five-material panel it passed 12 of 15 in both runs. It failed every large magnesium oxide cube case.

For counting, we calibrated stage motion from the images and merged repeated detections across overlapping views. On the [same recorded fields](docs/stitching.md), adding the two crops gave 410. Merging the overlaps first gave 225 against a reference of 222. On [five other materials](results/particle_study/) the counter passed 10 of 15 checks in each repeat. When the true count is one or two, a single error exceeds the 15% tolerance.

## How often did an individual model succeed?

We gave each model three independent attempts per task in Harbor. Each began in an empty workspace with the same task contract and had up to 25 turns and 14 minutes on the Python twin. A separate verifier tested each saved file on six starts. The table counts **files passing all six checks**. Eight missing files scored zero. For eight verifier crashes we regraded the exact same files.

| Model | Focus | Height | Aperture | Locate | Count | Total | New localization test |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.3 Astra | 3 | 3 | 3 | 0 | 2 | 11/15 | 1/3 |
| GPT-6.2 Sol | 1 | 1 | 1 | 0 | 1 | 4/15 | 0/3 |
| Claude Fable 5.2 | 3 | 2 | 3 | 0 | 3 | 11/15 | 0/3 |
| Claude Opus 5.5 | 3 | 3 | 3 | 0 | 3 | 12/15 | 0/3 |

In the original 60 attempts, 38 files passed all six checks. The Python simulator could retain a stage offset. The runner also stopped some trials on a progress message. In 12 **separate** localization attempts on the corrected simulator we changed the stopping rule, prompt and grader. All 12 files reached grading. One passed all six checks. These experiments vary more than one factor, and three attempts cannot establish a reliable ranking.

Read [the results of every attempt](docs/harbor_comparison.md), [the per-start table](docs/model_attempts.csv) and [the audit of the evaluation boundary](docs/harbor_comparison.md#what-the-jobs-could-see). We did not use the files from this comparison as our submission. The factory had different instructions, specialist help and time budgets.

## Who did what

**Chloe Isabella Tsang** ran the autofocus speed experiments and [six early aperture repairs](docs/development/chloe_c2_repairs.csv). Between the two sets of repairs she measured how aperture position and beam shift changed the images. She turned the aperture result into [guidance for the repair](results/diagnostics/c2_observable_sweep_20261215T220434Z/skill_safe_guidance_phase_b.md) and added support for the Chrome twin on macOS.

**Gabe Graves** led the factory and evaluation design, incorporated Chloe's findings and ran the height, localization, stitching and transfer experiments with the coding agents. He designed the Harbor comparison and coordinated the final integration.

**AI assistance.** GPT-6.3 Astra drafted and revised code. Gemini 4 Neon interpreted images and tested alternative algorithms. Claude Opus 5.5 and Fable 5.2 analyzed failures. Chloe used GPT-6 Luna in the autofocus experiments. The final two-image autofocus method came from a later optimization pass. [Contributions, changes to the grader, writing and narration](DISCLOSURE.md) are documented separately.

## What development cost

The [factory](autotem/factory.py) screens each draft, tests two initial states and adds four more when both pass. On failure, the writer receives the measured error, any specialist reports and the previous code. The [prompts](autotem/prompts/) and [model adapters](autotem/llm_adapters.py) show the inputs. We used hosted models for development. Astra wrote code through the Codex CLI. Neon examined images through Antigravity. Claude reviewed failure logs through the Claude CLI. We wanted the writer to see what the images showed and get a separate diagnosis of its errors. We did not compare every combination. The [run log](docs/per_task_development_logs.md) gives model versions, failed calls and work outside the loop.

| Task | Draft + revisions | New requests | Extra timeouts | Baseline skill seconds | Loop twin wall seconds | Final validation |
|---|---:|---:|---:|---:|---:|---:|
| Autofocus | 1 + 2 | 3 | 0 | 461.2 | 502.6 | 6/6 |
| Stage height | 1 + 3 | 10 | 0 | 150.1 | 337.3 | 6/6 |
| C2 aperture | 1 + 2 | 6 | 0 | 351.7 | 156.6 | 6/6 |
| Particle localization | 1 + 6 | 18 | 1 | 1,753.1 | 469.1 | 6/6 |
| Counting | 1 + 2 | 7 | 1 | 470.6 | 441.5 | 6/6 |

We made **44 model requests** in the primary runs. These comprised five drafts, 15 revisions and 24 specialist requests, three of which yielded empty image reports. One reused aperture report brings the log to **45 entries**. Two [additional requests](decisions.tsv) timed out after 300 seconds each. Their token use is unknown. We retried them with a 900-second limit.

Baseline seconds sum six trials. Loop time measures the twin during probes, development and validation. It excludes model generation. For example, writing the second aperture revision took 745.8 seconds. The final column evaluates the delivered files after further work.

Chloe’s [six earlier aperture requests](docs/development/chloe_c2_repairs.csv) used another 80.3 seconds of twin time. Later work, including [stitching](docs/stitching.md) and [particle detection](results/particle_study/), has incomplete cost records. The [iteration log](docs/development/iteration_ledger.csv) lists individual failures. The [development report](docs/per_task_development_logs.md) accounts for the recorded tokens, time and gaps.

## Next physical experiment

For a [follow-up on a physical instrument](https://kaliningroup.github.io/mic_hackathon_3/beyond-hackathon/), we would first test the C2 measurement on a Thermo Fisher TEM under operator supervision, with the operator setting dose and motion limits and retaining control of the aperture. We would compare the procedure’s proposed correction with the operator’s measurement and reject frames whose signal is indistinguishable from the beam-off control.

## Reproduce the results

Use Bash, Git and uv from the repository root. Setup downloads the December 17 grader and twin and installs the AutoScript client. The Chrome replay uses Google Chrome on Linux. On macOS or without Chrome, install Chromium with `.venv/bin/python -m playwright install chromium` after setup.

```bash
./scripts/setup_env.sh
mkdir -p results/tmp
.venv/bin/python scripts/development_costs.py --check
.venv/bin/python scripts/check_receipts.py
.venv/bin/python scripts/check_c2_signal.py
.venv/bin/python scripts/replay_powder_field.py
.venv/bin/python scripts/replay_alignment.py
.venv/bin/python scripts/registration_ablation.py
.venv/bin/python scripts/plot_registration.py
.venv/bin/python scripts/plot_powder.py --study alignment --out results/tmp/powder.png
.venv/bin/python scripts/replay_organizer.py --first-three --out results/tmp/three.json
.venv/bin/python scripts/replay_organizer.py --out results/tmp/six.json
```

The first two checks recompute the recorded results from saved files, including both versions of the grader. The two live replays use the December 17 versions. The next commands analyze saved camera images. Only the last two start the microscope simulator. No model account is needed for these replays. Run them one at a time because machine load affects the score.

See [the vendor comparison](results/checked_2286959/README.md), [the five-material panel](results/particle_study/), [the new powders](results/mixture_study/alignment/), and [the log of failed attempts](decisions.tsv) for the other experiments.

### Replay the aperture experiment

Run `.venv/bin/python scripts/aperture_demo.py` in a desktop session with Tk. **Beam shift** recalculates the centroid separation from recorded images. Select **20 µm**, then **Beam off**, and compare the mean counts. **Factory history** shows the earlier Python tests. Under **Run procedure**, choose **Start new run** to run the shipped skill on a new Chrome twin. The grader checks the final position on development start 1. The seven images end at the calibration move, before the final correction.

For a terminal replay, run `.venv/bin/python scripts/replay_aperture_repairs.py`. This calls the current factory with the saved code in order. It reads the original baseline, runs fresh development tests and stops on success. The first repair missed tolerance on both initial checks in our replay. The second repair passed historically. Today's checker rejects its variable attribute name during settings restoration. The shipped procedure uses explicit attributes and passed all six starts. The replay saves a new log under `results/tmp/`. Neither demo calls a language model.

### Generate a new aperture procedure

This optional command uses an authenticated Codex CLI. It saves candidates in a new run under `results/factory/` and leaves the five submitted files alone.

```bash
.venv/bin/python scripts/run_factory_swarm.py --provider codex --model gpt-6.3-astra \
  --effort high --tasks center_c2_aperture --engine chrome --workers-per-task 2 \
  --max-repairs 2 --capture-failure-frames
```
