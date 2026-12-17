# Can a single model write a working microscope procedure?

In 60 independent attempts, the four models wrote 38 procedures that passed all six checks. **None of the 12 original attempts at particle localization passed a single check.** Three attempts produced no file. A fourth file returned an empty list. Most of the remaining files reported too few positions, even before the grader checked their coordinates.

[All 72 attempts, including the follow-up](model_attempts.csv) · [Original grades](../results/harbor_tem313b.json) · [Localization follow-up](../results/harbor_tem313loc.json) · [Launcher](../scripts/run_harbor_matrix.py)

## What we compared

Each model started from an empty workspace three times per task. It received the same task description and AutoScript contract, up to 25 turns and 14 minutes to explore the Python twin, write a file and test it. A separate verifier ran the saved file on six local validation starts. A complete success required all six. A missing file scored zero. We also report the mean time-adjusted score because a file can pass some checks and fail others.

The development loop that produced the submission used different roles, guidance and budgets. We never selected a submitted procedure from these 60 attempts. We tested the delivered files separately in Chrome.

## Read all three attempts

Each entry gives the checks passed out of six by attempts 1, 2 and 3 in order. A dash means no file. A **†** marks a verifier recovery using the same file. A zero means a file reached grading and passed no checks. For example, Sol's autofocus attempts passed five, six and zero checks, so one attempt passed all six.

| Model | Focus | Height | C2 | Locate | Count | Complete files | Mean score |
|---|---|---|---|---|---|---:|---:|
| GPT-6.3 Astra | 6 6 6 | 6 6 6 | 6 6 6 | – – 0 | 6 – 6 | 11/15 | 0.7260 |
| GPT-6.2 Sol | 5 6 0 | 6 0 – | 6 – – | – 0† 0† | 1 6 – | 4/15 | 0.3245 |
| Claude Fable 5.2 | 6 6 6 | 4 6 6 | 6 6 6 | 0† 0 0† | 6 6 6† | 11/15 | 0.7462 |
| Claude Opus 5.5 | 6 6 6 | 6 6 6 | 6 6 6 | 0† 0† 0† | 6 6 6 | 12/15 | 0.7693 |

Eight files were missing. The 52 saved files passed 238 of 312 checks. None failed compliance or task matching. The [attempt ledger](model_attempts.csv) gives every outcome by start, model, turn count, time, tokens and source hash. Blank result cells mean no file reached the verifier.

Three writing attempts per model and task give a rough idea of difficulty. Repeated checks on one file measure how that file behaves across initial states. They do not provide six independent samples of the model's ability to write it. The experiment varies providers and models together. Opus had one more full success than Astra and Fable. That difference alone gives little reason to prefer one writer.

## Development cost of the comparison

A turn is a completed response from the model. Token counts use provider reporting and include repeated context. The wall times are medians of the original Harbor trials, including setup, model calls, tool execution and grading. Recovery jobs are separate.

| Hosted model ID | Attempts | Turns | Input tokens | Output tokens | Median minutes |
|---|---:|---:|---:|---:|---:|
| `gpt-6.3-astra` | 15 | 135 | 1,947,206 | 89,316 | 6.4 |
| `gpt-6.2-sol` | 15 | 133 | 2,392,296 | 126,243 | 7.8 |
| `claude-fable-5-2` | 15 | 128 | 1,981,617 | 422,406 | 11.9 |
| `claude-opus-5-5` | 15 | 193 | 3,148,706 | 367,192 | 10.5 |

The four queues ran concurrently. The original jobs took 2 hours 51 minutes from the first start to the last finish. Summing time across those jobs gives 9.44 hours, including 4.30 hours executing actions, 3.64 hours waiting for model responses and 1.00 hour in the verifier. Setup and other overhead account for the balance.

## What the jobs could see

Harbor 0.28.0 used a separate queue per model, rotating the first task. Each trial started in a fresh non-root container with the AutoScript contract, a task description and scientific Python. The agent could run shell commands and inspect images. We used high effort, a 25-turn cap and an 840-second agent budget. A pending tool operation or the final verifier can extend total time. The [host transport](../autotem/harbor_subscription.py) used a tool-free Claude subscription CLI or a loopback OpenAI-compatible subscription endpoint with returned model checks. The shared text action protocol is part of the experiment.

The development twin had an internal-only connection. An offline verifier graded the submitted file separately on six validation seeds. The main container did not mount host instructions, home-directory skills or the grader. We found an earlier route to simulator state through development probes. We removed development notes and prompts from the twin image, narrowed the verifier inputs and blocked the observed access patterns. The [earlier nine trials](../results/harbor_cleanroom_ablation_0a7f657.json) used different tooling and are excluded here.

The [scanner](../autotem/harbor_audit.py) examined 60 saved transcripts and 52 Python files. It found 0 matching occurrences in agent actions, 0 in submitted code, 0 in prompts and 33 in tool responses, including 31 within tracebacks. The other two were installation paths in phase-correlation warnings. The scanner covers known text patterns. It cannot prove arbitrary Python code is isolated.

## How we treated failures

Eight verifiers lost their simulator connection. Kernel logs recorded out-of-memory kills during each affected grading window. We [raised the verifier memory limit](../scripts/regrade_harbor.py) from 6 GiB to 24 GiB and replayed the byte-identical files on the same seeds and verifier image. We kept the first complete grade. No model received another turn. Only the third Fable counting attempt gained credit, scoring 0.93298. We retained all eight missing submissions as zeros, including one that ended with an unpaired action tag.

**Why the first Opus localization file still failed.** It matched just one to four particles per case. Even perfect coordinates could not rescue four of those cases. If the skill returns P particles and the reference contains T, at most the smaller of P and T can match. That caps $F_1$ at $\frac{2\min(P,T)}{P+T}$. On seed 51 the file returned 120 positions for 407 particles, so the best possible F1 was 0.455. Passing requires 0.60. It matched only three, which also points to poor spatial agreement.

## Why all four models scored 0/3 on localization

We reconstructed the stopping point from the saved actions and inspected the submitted files. The old harness treated any reply without an action as the end of the trial. Astra described its next step in all three attempts. Two had no file and the third still returned an empty list. Sol’s first attempt also ended without a file. It explicitly reported that it had saved nothing. These four attempts ended with more than two minutes of the nominal budget left. We cannot know whether more turns would have produced working code.

The other eight attempts spent 398–527 seconds executing actions out of an 840-second budget. A costly feedback loop left little time to measure image geometry, identify particles and test repairs. All eight saved real implementations. Their failure went beyond the position of the coordinate origin.

Of the 54 graded cases, six came from the empty stub. In 33 more the file returned too few positions to reach F1 of 0.60 even with perfect matching. Five returned too many. Only ten had enough positions and few enough false candidates to make a pass mathematically possible. None matched enough targets. These bounds follow from the submitted and reference counts in the [original results](../results/harbor_tem313b.json). They cannot distinguish poor segmentation from errors in diameter or shape filtering.

## Twelve fresh localization attempts

We made 12 new attempts on the same six validation starts using updated software. Its results do not replace any of the original 60. The [follow-up](../results/harbor_tem313loc.json) used the same four models and budgets on the corrected Python twin (EDMORE `aaf8d5f`, grader `2286959`). We asked each model to save a first version early. Ending a run early now requires a separate `<finish/>` line and a nonempty skill file at the expected path. Expiration still sends any saved file to the verifier. The timer covers model requests and limits the time given to commands.

| Model | Cases passed per attempt (out of six) | Full passes | Turns | Input tokens | Output tokens | Median minutes |
|---|---|---:|---:|---:|---:|---:|
| Astra 6.3 | 6, 4, 4 | 1/3 | 45 | 1,273,095 | 27,439 | 15.9 |
| Sol 6.2 | 0, 0, 0 | 0/3 | 32 | 589,012 | 46,198 | 17.4 |
| Fable 5.2 | 1, 0, 0 | 0/3 | 27 | 421,416 | 100,375 | 15.7 |
| Opus 5.5 | 0, 0, 0 | 0/3 | 34 | 558,566 | 89,051 | 15.1 |

All 12 files reached the verifier. They passed 15 of 72 checks. Astra accounted for 14, Fable for one. Only the first Astra file passed all six. In 40 cases the number of reported positions precluded a pass, including one empty prediction. Seventeen more had too few matches. The only full pass kept magnification fixed, moved through nine fields, estimated rotation from consecutive moves and registered adjacent views to the starting image. This provides an alternative to the five-frame procedure in the submission.

A replay of the four earlier stops showed that the revised runner asked for another action each time. In the live comparison five agents signaled completion, seven ran out of time and none needed that reminder. The instructions, deadline handling and simulator changed together. The comparison shows file delivery improved on this run. It cannot establish that the stopping rule caused the score change.

Four parallel queues took 53 minutes 20 seconds. Across jobs, actions occupied 6,042 seconds, completed model calls 3,588 seconds and verification 1,894 seconds. Token and latency totals omit unfinished responses. Other simulator work shared the machine. The [preflight](../results/particle_study/harbor_controls.json) blocked the three known probes and passed the archived locator on all six checks. The audit found no matching patterns in prompts, actions or files. All 15 matches in tool responses were traceback text. The first recovery monitor started before the plan existed. We restarted the monitor, fixed the startup race and regenerated the report after all jobs finished. No verifier needed a retry.

## Reproduction boundary

The original 60-attempt study started before the simulator update. It used code from `2721994`, the Python twin from EDMORE `82263a1` and grader `0a7f657`. The old twin did not reliably clear a stage-calibration offset. The same seed can therefore produce different particle sets across jobs. These are descriptive results under the earlier environment. The submitted procedures were evaluated separately on the corrected Chrome twin.

Run `.venv/bin/python scripts/check_receipts.py` to recalculate the published scores from the per-seed measurements. Full local transcripts and generated code stay outside the submission. The exported records retain outcomes, source hashes, timing, recovery status and scan locations.

To preview the design without creating a job or contacting a provider, run the following command from the repository root.

```bash
.venv/bin/python scripts/run_harbor_matrix.py --prefix comparison --api-base http://127.0.0.1:49395/v1 --dry-run
.venv/bin/python scripts/run_harbor_matrix.py --prefix localization --tasks find_particles --api-base http://127.0.0.1:49395/v1 --dry-run
```

A new live comparison needs Docker Compose, Harbor 0.28.0, the two authenticated transports and images built with `./scripts/build_harbor_images.sh`. Use a fresh prefix. The current setup script installs the corrected dependencies. A new run with these defaults tests a different environment.
