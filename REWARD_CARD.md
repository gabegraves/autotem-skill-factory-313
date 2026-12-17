# How the five TEM procedures are scored

The factory writes a procedure once. The test asks whether that file can use camera images and AutoScript controls to solve the task from a new starting state, and how long it takes. A technician reading a “Good” flag and a grader measuring the residual can reach different conclusions. Here the residual determines success.

## What the procedure can see and do

The [challenge contract](https://github.com/christophys/MLM3_Challenges/blob/e87da644bd550933a3cc0ddb9ec11f6263c3587f/skill_factory/README.md) supplies a microscope client and task parameters. The procedures read camera pixels, image metadata and instrument settings through AutoScript. Only the evaluator sees the simulated state used for scoring. Models can draft and repair code during development. During execution the five files use no language model, external network requests or simulator-only calls.

| Procedure | Observation and action | Reference check |
|---|---|---|
| Autofocus | Use contrast rings in two images to adjust objective focus | Absolute defocus below 50 nm |
| Eucentric height | Compare images at opposite tilts and adjust stage height | Absolute height error below 0.5 µm |
| C2 aperture | Measure the disk at two camera lengths and calibrate an aperture move | Misalignment below 0.01 |
| Locate particles | Register the survey and report centers matching the requested size and aspect ranges | F₁ of at least 0.60 |
| Count particles | Register overlapping views and count distinct centers in the requested 2 µm square | Relative error at most 15% |

The [organizers’ code](https://github.com/christophys/MLM3_Challenges/blob/e87da644bd550933a3cc0ddb9ec11f6263c3587f/mlm3/skills.py#L208-L285) matches each reported position to at most one unused particle within half its equivalent diameter plus 5 nm. F₁ is the harmonic mean of precision and recall. A query with no reference particles scores zero even for an empty answer. The count error divides the absolute difference by the reference count or by one if the reference count is zero.

## Speed and success

For task $i$, let $p_i$ be the fraction of starts that pass and $\bar{t}_i$ the mean elapsed time for the procedure on the simulator. The grader rounds each time to 0.1 seconds before averaging. It excludes setup and grading time. A missing procedure scores zero.

$$
S_i = \frac{p_i}{1 + \bar{t}_i / (300\,\mathrm{s})}, \qquad
S = \frac{1}{5}\sum_{i=1}^{5} S_i .
$$

## December 17 local replay

The [grader change](https://github.com/christophys/MLM3_Challenges/commit/e87da644bd550933a3cc0ddb9ec11f6263c3587f) and [EDMORE change](https://github.com/ben-mengz/EDMORE/commit/4d8f5d606af7915a44ecdff2b3c5c902c5bc9d9b) turn off backlash and move-scale error for localization and counting. The other three tasks retain stage errors. We ran the unmodified grader on a Chrome twin. All five source hashes match the [earlier study](results/mixture_study/alignment/revised/upstream_val6.json).

| Procedure | Passed | Mean time | Score |
|---|---:|---:|---:|
| Autofocus | 6/6 | 6.75 s | 0.97800 |
| Eucentric height | 6/6 | 8.97 s | 0.97098 |
| C2 aperture | 6/6 | 6.58 s | 0.97853 |
| Locate particles | 6/6 | 13.45 s | 0.95709 |
| Count particles | 6/6 | 11.90 s | 0.96185 |

The [six-start replay](results/checked_e87da64/upstream_val6.json) passed 30 of 30 checks at **0.96929**, averaging 47.65 seconds per start. The lowest localization F₁ was 0.707. The largest counting error was 3 particles out of 234, or 1.28%.

The [replay list](protocol/replay.json) contains development and reused validation starts. The [short replay](results/checked_e87da64/upstream_val3.json) repeated the first three validation starts and passed 15 of 15 at **0.97191**. The jury uses three unseen starts. We have no jury score. After a clean install the [same six starts](results/checked_e87da64/clean/upstream_val6.json) passed 30 of 30 checks at **0.97273**, averaging 42.27 seconds per start. The corresponding [three-start replay](results/checked_e87da64/clean/upstream_val3.json) passed 15 of 15 at **0.96512**. The article and film compare the two six-start runs. The [previous study](results/mixture_study/alignment/) used an earlier stage model. A comparison across grader versions also includes timing differences.

## Where the evidence stops

On [two additional powders](results/mixture_study/alignment/) the locator passed 12 of 24 checks, including just 2 of 12 on thick carbon. The [model comparison](docs/harbor_comparison.md) measures how often individual models wrote passing files under a time limit. Its 60 original attempts and 12 follow-ups are separate from these five procedures. Neither test demonstrates performance on a physical microscope.

[Reproduce the measurements](README.md#reproduce-the-results) · [Controls and failure cases](PITFALLS.md) · [Development cost](docs/per_task_development_logs.md)
