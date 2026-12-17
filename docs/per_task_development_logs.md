# Challenge 3.13 — Per-Task Development Logs & Cost Accounting

This log reconstructs the per-task development history, failures, model calls, recorded tokens, and twin time from primary files in `results/`, `decisions.tsv`, and commit `bf684ac`.

The [main report](../README.md) gives the current five procedures. The [specimen study](../results/particle_study/), [outline experiment](../results/mixture_study/) and [reference alignment study](../results/mixture_study/alignment/) record subsequent trials and failures. Scores from grader `0a7f657` below are historical local measurements at `bf684ac`.

Machine-readable tables recomputed from the same receipts live in [`docs/development/`](development/) (`task_cost_summary.csv`, `iteration_ledger.csv`, `phase_accounting.csv`) via [`scripts/development_costs.py`](../scripts/development_costs.py).

## What the repair loop did

The first autofocus draft already passed. The repair loop improved it and produced working procedures for three more tasks. We developed the locator separately, then tested all five after further work.

1. **Metered baseline + bounded factory loop (`results/baselines/`, `results/factory/`):**
   - The 1-shot `gpt-6.3-astra` baseline passed **1/5** tasks (`tem_autofocus` 6/6 on Chrome dev seeds; 4/5 failed 0/6).
   - The loop solved or improved four tasks including `tem_autofocus` (Chloe's 2-step Chrome speed polish from the passing 1-shot draft), `eucentric_height` (Gabe's 3-role loop, though its 3 vision calls failed with empty reports), `center_c2_aperture` (joint 3-role loop assisted by Chloe's pre-loop C2 observable sweep and 1 precomputed vision report), and `raster_count` (cold run on the frozen factory tag `factory-frozen-pre-particles`).
   - The factory loop **failed `find_particles` 0/6 across 6 consecutive repair attempts** (`cold_particles_frozen_v1` r1–r3 and `find_particles_followup_v2` r1–r3). Perfect detections in image coordinates failed all six checks on the earlier grader (`MLM3_Challenges@7043f1d`, mean F1 0.0083). The starting frames differed by 62.8–446.6 nm.
2. **Unmetered outside-the-loop work (tracked in `decisions.tsv` and git history, without per-call token logs):**
   - **Standalone `find_particles` synthesis (`fp-obs-001`):** GPT-6.3 Astra wrote `skills/find_particles.py` outside `autotem/factory.py` after the six failed repairs. It passed our image-frame checks before the organizers changed the grader.
   - **Sequential carryover fix (`seq-001`):** After the first 4-skill sequential Chrome test exposed `raster_count` failing 0/3 under carried-over `beamShift=0.54`, we added beam-shift centroid recovery outside the loop.
   - **Separate parallel Gemini speed pass (`speedopt-001`):** Five parallel Gemini 4 Neon (`high`) agents optimized all five skills in `results/speed_opt/`.
   - **Carryover and upstream-grader adaptations (`d6834ac-001`, `0a7f657-001`):** Small targeted patches to `tem_autofocus`, `eucentric_height`, `find_particles`, and `raster_count` (`center_c2_aperture` stayed byte-identical to its speed-opt candidate).

## 1. Per-Task Summary Table (Metered Baseline + Primary Factory Loop)

The **45 primary entries** comprise 44 model requests (five drafts, 15 revisions and 24 specialist requests) and one reused aperture report. We counted two additional timed-out requests separately. Three of the 24 specialist requests yielded empty reports. Twin wall time excludes model generation. The second aperture revision alone took 745.8 seconds to generate. The first localization and counting requests each timed out after 300 seconds. We retried each with a 900-second limit. The original launcher overwrote the failed records. We reconstructed both rows from [baseline-001](../decisions.tsv) and left their token counts blank. Neither produced a draft or used twin time. The [baseline launcher](../scripts/run_launch_baseline.py) now appends every new request to `attempts.jsonl`. The entries column marks the reused report with `pre` and empty reports with `err`.

Only **metered** baseline and primary factory-loop runs appear in the call, token, and loop twin-time columns. Every task also had separate **unmetered** post-loop work listed in the last two columns. Two diagnostic eucentric ablations (`ablation_eucentric_real_neon_r1`, `ablation_eucentric_real_neon_v2`) and Chloe's pre-loop C2 sweep are accounted for separately in Section 2.

| Task | Loop Engine | Metered Iters (Base + Loop, Smoke Fails) | Entries (draft + coder / vision / analyst) | Recorded Tokens: Base + Loop Coder + Loop Spec (In / Out) | Twin Time: Base 6-Seed Sum / Loop Wall (Probe + Dev + ValGate) | Loop Result (Pre-SpeedOpt Chrome Val) | Post-Loop Unmetered Work | Historical `bf684ac` (`0a7f657`) Dev / Reused Val |
|---|---|---:|---|---:|---|---|---|---|
| `tem_autofocus` | `chrome` | 1 + 2 (0 fail) | 1 + 2 / 0 / 0 | 149,037 / 21,697 | 461.2s / 502.6s (0.0+502.6+0.0) | PASS (6/6 val, 0.8767, 42.2s) | Gemini speed pass; `d6834ac` tilt restore | 6/6 (0.9918, 2.48s) / 6/6 (0.9919, 2.46s) |
| `eucentric_height` | `python` | 1 + 3 (2 fail) | 1 + 3 / 0+3err / 3 | 4,983,455 / 67,616 | 150.1s / 337.3s (37.9+211.9+87.5) | PASS (6/6 val, 0.8267, 62.9s) | Gemini speed pass; `d6834ac` tilt settle | 6/6 (0.9786, 6.55s) / 6/6 (0.9779, 6.76s) |
| `center_c2_aperture` | `python` | 1 + 2 (1 fail) | 1 + 2 / 1+1pre / 2 | 7,389,356 / 53,832 (+2 V unrec.) | 351.7s / 156.6s (84.0+62.1+10.5) | PASS (6/6 val, 0.9523, 15.0s) | Pre-loop C2 sweep; Gemini speed pass | 6/6 (0.9802, 6.06s) / 6/6 (0.9798, 6.21s) |
| `find_particles` | `python` | 1 + 6 (6 fail) | 1 + 6 / 5 / 6 | 13,912,645 / 202,505 (+5 V unrec.) | 1753.1s / 469.1s (233.3+235.8+0.0) | **FAIL 0/6** (never passed in loop) | Oracle audit; **standalone Astra skill**; Gemini speed pass; `d6834ac` anchor fix | 6/6 (0.9601, 12.44s) / 6/6 (0.9609, 12.22s) |
| `raster_count` | `python` | 1 + 2 (1 fail) | 1 + 2 / 2 / 2 | 183,771 / 70,698 (+2 V unrec.) | 470.6s / 441.5s (81.6+252.6+107.3) | PASS (6/6 val, 0.6686, 148.7s) | Carryover fix; Gemini speed pass; `0a7f657` focus guard | 5/6 (0.8195, 5.07s) / 6/6 (0.9835, 5.04s) |
| **Metered 5-Task Total** | `1 chrome, 4 python` | **5 + 15** (10 fail) | **5 + 15 / 8+3err+1pre / 13** | **26,618,264 / 416,348** (+9 V unrec.) | **3186.7s** (394.0s 10W wall) / **1907.2s** (436.8+1265.1+205.3) | **4/5 solved in loop** | **All 5 had unmetered post-loop work** | **29/30 (0.9461) / 30/30 (0.9788)** |

**Token breakdown note (why totals differ from older summaries):** Earlier reports summed only coder rows in `factory_log.jsonl` and dropped Claude failure-analyst tokens recorded in `swarm_summary.json`. Recomputing from both files gives:
- One-shot baseline (5 Astra calls): `138,364` input / `53,046` output tokens.
- Primary factory loop coder calls (15 calls): `25,399,272` input / `252,697` output tokens.
- Primary factory loop recorded specialist calls (`swarm_summary - coder`, Claude Opus 5.5 & Fable 5.2 failure analysts): `1,080,628` input / `110,605` output tokens.
- Gemini 4 Neon image reports via `t3-antigravity` (9 reports across primary loops, including 1 reused and 1 new on C2, 5 new on `find_particles` and 2 new on `raster_count`): **`0/0` recorded by adapter (unrecoverable)**.
- On `eucentric_height`, the 3 `codex:gemini-4-neon:medium` vision calls (`3err`) passed an invalid model name to Codex CLI and wrote empty 1-byte visual reports (`\n`). They are kept in the log and never counted as working vision calls.
- Codex CLI `input_tokens` sums across internal multi-turn tool and cached-prompt events inside `codex exec --json` (`autotem/llm_adapters.py`), which is why single repair calls reach 1.2M–7.25M input tokens. Claude CLI `input_tokens` sums `input_tokens + cache_read_input_tokens`.

## 2. Phase-by-Phase Accounting (Metered vs. Unmetered Work)

| Phase | Tasks | LLM Metering | New requests (coder / specialist) | Recorded Tokens (In / Out) | Twin wall time (s) | Recorded Trial Sum (s) | Split Status & Scope |
|---|---|---|---:|---:|---:|---:|---|
| `1_oneshot_baseline` | all_5 | `5 logged plus 2 timeouts with unknown tokens` | 5 / 0 | 138,364 / 53,046 | 394.0 s | 3186.7 s | shared 10-worker Chrome wall / sum of 30 trials; dev_seeds only |
| `2_primary_factory_loops` | all_5 (4 solved, find_particles 0/6) | `partial_vision_tokens_unrecorded` | 15 / 24 | 26,479,900 / 363,302 | 1907.2 s | unrecorded | sum of twin wall times excluding model inference (AF=chrome 502.6s; EH/C2/FP/RC=python 1404.6s incl. probes+val_gate); per-seed sum unlogged; initial val_gate on val_seeds (no per-seed tuning; EH/C2/RC) |
| `3_preloop_sweeps_and_ablations` | tem_autofocus; eucentric_height; center_c2_aperture; find_particles | `partial_vision_tokens_unrecorded` | 2 / 2 | 3,880,889 / 37,867 | 201.9 s | 295.9 s | wall=python (EH ablations 134.8s + C2 sweep 62.2s + FP seed_r3 5.0s); trial_sum=AF Chrome dirty-Z carryover compare (295.9s); smoke_seeds / dev_seeds only |
| `4_upstream_grader_oracle_audit` | find_particles | `unmetered_script_authoring` | unmetered | unmetered | unrecorded | unrecorded | unrecorded in find_particles_oracle_ceiling.json; dev_seeds only |
| `5_standalone_astra_find_particles` | find_particles | `unmetered` | unmetered | unmetered | unrecorded | 677.7 s | verification receipts only (4 observable-frame JSONs omitted wall time; exploratory twin probes unmetered); initial observable-frame val_seeds check (6/6, 0.9179; old official 0/6) |
| `6_sequential_carryover_fix` | raster_count (verified with 4-skill sequence) | `unmetered` | unmetered | unmetered | 1373.8 s | 1822.1 s | verification receipts only (3 Chrome JSONs: 605.0s fail + 660.4s fix + 108.3s iso val; exploratory probes unmetered); REUSED val_seeds (51,53,54 used to diagnose 0/3 carryover fail and verify beam-shift recovery) |
| `7_gemini_physics_speed_pass` | all_5 (5 parallel agents) | `unmetered` | unmetered | unmetered | 980.0 s | 799.6 s | verification receipts only (wall excludes speed_opt/find_particles & raster_count carryover which omitted wall; trial_sum covers all saved speed_opt + seq speedopt JSONs; exploratory calls unmetered); REUSED val_seeds (historical pre-patch check; holdouts sealed) |
| `8_grader_and_carryover_adaptations_bf684ac` | tem_autofocus; eucentric_height; find_particles; raster_count (C2 unchanged) | `unmetered` | unmetered | unmetered | 1077.2 s | 1364.1 s | verification receipts only (official_d6834ac 4 Chrome runs=522.1s wall + official_0a7f657 4 Chrome runs=555.2s wall); REUSED val_seeds (historical snapshot at bf684ac; holdouts remained sealed) |

**Separate Chrome verification receipts for pre-speed-opt factory skills (zero LLM calls):**
- `tem_autofocus` WP5 (`results/factory/wp5_val_chrome_20261215/`): `speed2` Chrome val `289.7 s` wall (`6/6`, `0.8767`, `42.17 s` mean); matched 1-shot baseline control `380.9 s` wall (`6/6`, `0.8390`, `57.56 s` mean). Dirty-Z carryover probe (`carryover_comparison.json`): `153.2 s` baseline + `142.6 s` candidate (both `0/2` under dirty Z).
- `eucentric_height` (`results/factory/factory_v2_eucentric_3role/chrome_verify/`): Chrome dev `70.9 s` wall (`5/6`, `0.7019`, `56.20 s`); Chrome val `72.2 s` wall (`6/6`, `0.8267`, `62.89 s`).
- `center_c2_aperture` (`results/factory/factory_v2_c2_3role/chrome_verify/`): Chrome dev `21.8 s` wall (`6/6`, `0.9500`, `15.81 s`); Chrome val `21.2 s` wall (`6/6`, `0.9523`, `15.04 s`).
- `raster_count` (`results/factory/cold_particles_frozen_v1/chrome_verify/`): unmodified cold `r2` Chrome dev `108.2 s` wall (`6/6`, `0.7608`, `94.33 s`); unmodified cold `r2` Chrome val `158.2 s` wall (`6/6`, `0.6686`, `148.72 s`); post-`seq-001` carryover-safe Chrome val `108.3 s` wall (`6/6`, `0.7483`, `100.91 s`).

**Chloe’s earlier campaigns, outside the primary loop**

The [six repair records](development/chloe_c2_repairs.csv) come from commit `5a15863`. Before the sweep, three GPT-6 Luna requests used 176,754 input and 7,722 output tokens and 9.084 s of twin wall time. After the sweep, three GPT-6 Luna requests used 88,307 input and 16,165 output tokens and 71.212 s of twin wall time. Each failed both initial checks. Seeded baseline rows reused existing files. None of these six requests is included in the primary table.

An earlier Chrome autofocus launch (`af_speed_wp4_20261215T222306Z`) stopped before the first model call because the Playwright Chromium binary was missing.

## 3. Validation Split Hygiene (Initial Check vs. Reused `val_seeds`)

The [local replay list](../protocol/replay.json) contains the original six development starts and six reused validation starts. The first two development starts formed the smoke test. We excluded the private split definitions from the release.

- **Initial clean validation checks:** `val_seeds` was initially unseen during the factory `val_gate` and first Chrome checks for `tem_autofocus` (`wp5_val_chrome_20261215`), `eucentric_height` (`factory_v2_eucentric_3role`), `center_c2_aperture` (`factory_v2_c2_3role`), unmodified cold `raster_count` (`cold_particles_frozen_v1`), and the initial observable-frame check of standalone `find_particles` (`fp-obs-001`).
- **Where `val_seeds` became reused:** During `seq-001`, we ran `official-sequential` on `val_seeds` `[51, 53, 54]`, diagnosed the `0/3` `raster_count` beam-shift carryover failure on those seeds, patched `skills/raster_count.py`, and re-checked `val_seeds`. Later checks (`speedopt-001`, `seq-002`, `d6834ac-001`, `0a7f657-001`) all re-evaluated the same `val_seeds`.
- **Reporting rule:** Every `val_seeds` score from `seq-001` onward is labeled **reused validation** here, never unseen. See [`../README.md`](../README.md) for the final results on these same validation starts.

## 4. Attempt-by-Attempt Failure & Repair Logs (All 5 Tasks)

### `tem_autofocus`
- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Passed **6/6** (`0.7961`, mean `76.87 s`, residuals `-12.9` to `-6.3 nm`, 23 images/seed, `461.2 s` sum across 6 seeds).
- **Metered factory loop (`af_speed_wp4_20261215T222544Z`, Chloe, `codex:gpt-6-luna:high`, `--engine chrome`, 0 specialists):** Guided by `results/diagnostics/af_speed_guidance_wp4.md` with a 2-call budget.
  - `speed1` (`speed_polish_1`): **6/6** pass but regressed wall time (`97.28 s` mean, `0.7551`, 21 images/seed, `319.9 s` loop twin wall).
  - `speed2` (`speed_polish_2`): **6/6** pass, improved to `54.40 s` dev mean (`0.8465`, 17 images/seed, `182.7 s` loop twin wall). Initial Chrome `val_seeds` (`wp5_val_chrome_20261215/val_speed2_chrome.json`): **6/6**, `42.17 s` mean, `0.8767` (mean `|d| = 5.51 nm`). Target `<= 45 s` on dev was not met inside 2 calls; dirty-Z carryover check failed `0/2` for both baseline and `speed2`.
- **Unmetered post-loop work:** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/tem_autofocus/`) replaced the 17-frame scan with 2 HALF-readout 512 px frames + analytical CTF fit (`2.51 s` reused Chrome val, `0.9917`). Post-speed-opt adaptation for `d6834ac`: +11/-2 lines vs speed-opt candidate (`git:bf684ac`) (restored stage tilt `a=0.0`).
- **Historical `bf684ac` (`0a7f657`) snapshot:** Isolated dev `6/6` (`0.9918`, `2.48 s`), isolated reused val `6/6` (`0.9919`, `2.46 s`), sequential reused val6 `6/6` (`0.9930`, `2.11 s`).

| Class | Run | Attempt | Stage | Engine | Coder Model | Coder Tokens (In / Out) | Vision / Analyst | Twin (s) | Smoke / Score | Failure Tags |
|---|---|---|---|---|---|---:|---|---:|---|---|
| `baseline` | `oneshot_codex_gpt63astra_dev6` | `tem_autofocus_baseline` | `oneshot` | `chrome` | `codex:gpt-6.3-astra:high` | 28,197 / 11,757 | — | 461.2 sum | PASS / dev=0.7961 (100%) | — |
| `primary_loop` | `af_speed_wp4_20261215T222544Z` | `tem_autofocus_speed1` | `speed_polish_1` | `chrome` | `codex:gpt-6-luna:high` | 60,225 / 4,617 | — | 319.9 | PASS / dev=0.7551 (100%) | — |
| `primary_loop` | `af_speed_wp4_20261215T222544Z` | `tem_autofocus_speed2` | `speed_polish_2` | `chrome` | `codex:gpt-6-luna:high` | 60,615 / 5,323 | — | 182.7 | PASS / dev=0.8465 (100%) | — |

### `eucentric_height`
- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Failed **0/6** (`0.0000`, `25.01 s` mean, `150.1 s` sum). Zero net Z actuation on every seed (`start_um == end_um`, ranging `-40.7` to `+44.8 µm`): a clipped, saturated beam disc stayed fixed on the camera while tilting, locking high-pass registration to zero shift and failing the `>= 0.35` Z-response gate.
- **Metered primary factory loop (`factory_v2_eucentric_3role`, Gabe, `--engine python`, `gpt-6.3-astra` coder + `claude-opus-5-5` analyst + broken `codex:gemini-4-neon:medium` vision):**
  - **Vision adapter bug:** All 3 vision calls wrote empty 1-byte visual reports (`\n`) because Codex CLI rejected `gemini-4-neon`. Recorded specialist tokens (`135,084 / 11,528`) came from the 3 Claude Opus 5.5 failure-analyst calls.
  - `r1` (`repair_1`): **FAIL 0/2 smoke** (`17.0 s` twin wall, `zero_net_actuation`). Every attempt stopped at the Y-translation pilot gate under washed-out defocused contrast (`0.04–0.14`) and `60–65 nm` return backlash; fallback beam-tilt autofocus refused to act.
  - `r2` (`repair_2`): **PASS smoke, 5/6 python dev** (`0.6776`, `68.97 s` mean, `163.6 s` twin wall; seed 4 missed). Python `val_gate`: **6/6** (`0.8017`, `74.21 s` mean, `87.5 s` wall). Separate Chrome verify: dev **5/6** (`0.7019`, `56.20 s`, seed 26 residual `+0.576 µm` vs `0.5 µm` bar); initial Chrome `val_seeds` **6/6** (`0.8267`, `62.89 s`, residuals `-0.114` to `+0.070 µm`). Promoted `r2`.
  - `r3` (`premise_escalation`): **FAIL 0/2 smoke** (`31.3 s` twin wall, `residual_calibration_error, zero_net_actuation`); candidate experience note `exp_003` rejected.
- **Metered diagnostic vision ablations (`ablation_eucentric_real_neon_r1`, `ablation_eucentric_real_neon_v2`, `--engine python`, not part of promoted lineage):**
  - `r1` ablation (`OrchestratorMcpFailure` on vision): `1` coder + `1` Opus analyst (`2,069,430 / 19,432` tokens, `57.4 s` twin wall incl. `32.2 s` probe), **0/2 smoke** (`zero_net_actuation`).
  - `v2` ablation (precomputed Neon vision report, vision tokens unrecorded): `1` coder + `1` Opus analyst (`1,811,459 / 18,435` tokens, `77.4 s` twin wall incl. `33.1 s` probe), **0/2 smoke**, but broke zero-actuation on seed 1 (`44.84 -> 2.97 µm`, 93.4% reduction; seed 2 remained at `-18.42 µm`).
- **Unmetered post-loop work:** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/eucentric_height/`) cut to 3 tilt pairs (6 frames) + readback `sin(a2)-sin(a1)` backlash compensation (`7.09 s` reused Chrome val, `0.9769`). Post-speed-opt adaptation for `d6834ac`: +2/-0 lines vs speed-opt candidate (`git:bf684ac`) (second `a=0.0` tilt settle).
- **Historical `bf684ac` (`0a7f657`) snapshot:** Isolated dev `6/6` (`0.9786`, `6.55 s`), isolated reused val `6/6` (`0.9779`, `6.76 s`), sequential reused val6 `6/6` (`0.9785`, `6.60 s`).

| Class | Run | Attempt | Stage | Engine | Coder Model | Coder Tokens (In / Out) | Vision / Analyst | Twin (s) | Smoke / Score | Failure Tags |
|---|---|---|---|---|---|---:|---|---:|---|---|
| `baseline` | `oneshot_codex_gpt63astra_dev6` | `eucentric_height_baseline` | `oneshot` | `chrome` | `codex:gpt-6.3-astra:high` | 28,190 / 6,393 | — | 150.1 sum | FAIL / dev=0.0000 (0%) | illuminated_fov_clipping; detector_saturation; zero_net_actuation |
| `primary_loop` | `factory_v2_eucentric_3role` | `eucentric_height_r1` | `repair_1` | `python` | `codex:gpt-6.3-astra:high` | 1,912,396 / 14,770 | V:failed_empty_report, A:claude-opus-5-5:high | 17.0 | FAIL (0/2) | zero_net_actuation |
| `primary_loop` | `factory_v2_eucentric_3role` | `eucentric_height_r2` | `repair_2` | `python` | `codex:gpt-6.3-astra:high` | 1,715,397 / 18,619 | V:failed_empty_report, A:claude-opus-5-5:high | 163.6 | PASS / dev=0.6776 (83%) | slow_wall_budget; residual_calibration_error |
| `primary_loop` | `factory_v2_eucentric_3role` | `eucentric_height_r3` | `premise_escalation` | `python` | `codex:gpt-6.3-astra:high` | 1,192,388 / 16,306 | V:failed_empty_report, A:claude-opus-5-5:high | 31.3 | FAIL (0/2) | residual_calibration_error; zero_net_actuation |
| `primary_loop` | `factory_v2_eucentric_3role` | `eucentric_height_r2` | `val_gate` | `python` | `—` | — | — | 87.5 | val=0.8017 (100%) | — |
| `diagnostic_ablation` | `ablation_eucentric_real_neon_r1` | `eucentric_height_r1` | `repair_1` | `python` | `codex:gpt-6.3-astra:high` | 1,983,571 / 15,025 | V:error, A:claude-opus-5-5:high | 25.2 | FAIL (0/2) | zero_net_actuation |
| `diagnostic_ablation` | `ablation_eucentric_real_neon_v2` | `eucentric_height_r1` | `repair_1` | `python` | `codex:gpt-6.3-astra:high` | 1,743,918 / 15,186 | V:precomputed_tokens_unrecorded, A:claude-opus-5-5:high | 44.3 | FAIL (0/2) | residual_calibration_error; zero_net_actuation |

### `center_c2_aperture`
- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Failed **0/6** (`0.0000`, `58.62 s` mean, `351.7 s` sum). Four seeds had zero net aperture motion, seed 2 only partially improved (`1.258 -> 0.716`), and seed 4 diverged (`0.624 -> 0.972`) because clipped/saturated beam discs corrupted circle fits.
- **Pre-loop physics sweep (`results/diagnostics/c2_observable_sweep_20261215T220434Z/`, Chloe, zero LLM, `62.2 s` python wall):** On the two development starts, minimizing centroid motion across the sweep did not minimize aperture error. Chloe wrote the guidance for the next repair. The [later beam-off control](../results/diagnostics/c2_signal/) shows why a small reading on dark frames needs a signal check. (Chloe also archived 2 earlier failed 3-repair `gpt-6-luna` loops on `origin/chloe-microscopy-skills`; see Section 2.)
- **Metered primary factory loop (`factory_v2_c2_3role`, Joint, `--engine python`, `gpt-6.3-astra` coder + `claude-opus-5-5` analyst + `t3-antigravity:gemini-4-neon-high` vision):**
  - `r1` (`repair_1`, used 1 precomputed Neon visual report + 1 Opus analyst): **FAIL 0/2 smoke** (`39.5 s` twin wall, `illuminated_fov_clipping, residual_aperture_error`). Nulled intensity wobble to `0.02 px` yet hit an identical `0.290` true-error floor on both seeds (`0.55` and `1.26` start). The analyst proposed residual C2 astigmatism or beam shift and tilt. This run did not isolate their contributions.
  - `r2` (`repair_2`, live Neon vision + Opus analyst): **PASS 6/6 python dev** (`0.9758`, `7.44 s` mean, `22.6 s` twin wall) by switching to 2-camera-length diffraction + STEM pupil centering. Python `val_gate`: **6/6** (`0.9765`, `7.24 s`, `10.5 s` wall). Separate Chrome verify: dev **6/6** (`0.9500`, `15.81 s`, errors `0.0007–0.0010`); initial Chrome `val_seeds` **6/6** (`0.9523`, `15.04 s`, errors `0.0004–0.0031`). Promoted `r2`.
  - **Note on baseline probe:** Even though `r1` used a precomputed vision report, `factory.py` still ran the baseline failure-frame probe (`84.0 s` inside `156.6 s` total loop twin wall). Vision tokens for both Neon reports are unrecorded (`0/0`).
- **Unmetered post-loop work:** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/center_c2_aperture/`) cut acquisition to 7 frames via conformal 1-axis STEM calibration (`6.01 s` reused Chrome val, `0.9803`). Post-speed-opt adaptation: 0 lines changed (byte-identical to speed-opt candidate).
- **Historical `bf684ac` (`0a7f657`) snapshot:** Isolated dev `6/6` (`0.9802`, `6.06 s`), isolated reused val `6/6` (`0.9798`, `6.21 s`), sequential reused val6 `6/6` (`0.9822`, `5.43 s`).

| Class | Run | Attempt | Stage | Engine | Coder Model | Coder Tokens (In / Out) | Vision / Analyst | Twin (s) | Smoke / Score | Failure Tags |
|---|---|---|---|---|---|---:|---|---:|---|---|
| `baseline` | `oneshot_codex_gpt63astra_dev6` | `center_c2_aperture_baseline` | `oneshot` | `chrome` | `codex:gpt-6.3-astra:high` | 28,181 / 8,190 | — | 351.7 sum | FAIL / dev=0.0000 (0%) | illuminated_fov_clipping; detector_saturation; zero_net_actuation; residual_aperture_error; slow_wall_budget; wrong_direction_or_divergence |
| `primary_loop` | `factory_v2_c2_3role` | `center_c2_aperture_r1` | `repair_1` | `python` | `codex:gpt-6.3-astra:high` | 43,122 / 12,478 | V:precomputed_tokens_unrecorded, A:claude-opus-5-5:high | 39.5 | FAIL (0/2) | illuminated_fov_clipping; residual_aperture_error |
| `primary_loop` | `factory_v2_c2_3role` | `center_c2_aperture_r2` | `repair_2` | `python` | `codex:gpt-6.3-astra:high` | 7,250,510 / 20,897 | V:ok_tokens_unrecorded, A:claude-opus-5-5:high | 22.6 | PASS / dev=0.9758 (100%) | — |
| `primary_loop` | `factory_v2_c2_3role` | `center_c2_aperture_r2` | `val_gate` | `python` | `—` | — | — | 10.5 | val=0.9765 (100%) | — |

### `find_particles`
- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Failed **0/6** (`0.0000`, `292.18 s` mean, `1,753.1 s` sum). Severe underdetection (`0–9` found vs `37–437` true, `0` matched, F1 `0.000`): condensed `~1.2 µm` beam left >90% of frames dark and 4096 px frames burned ~300 s.
- **Metered factory loop Run 1 (`cold_particles_frozen_v1`, unchanged `factory-frozen-pre-particles`, `--engine python`, `gpt-6.3-astra` + `gemini-4-neon` vision + `claude-fable-5-2` analyst) — 0/3 PASSED:**
  - Baseline frame probe consumed `228.5 s` wall (`356.5 s` total loop twin wall). Recorded specialist tokens (`503,980 / 26,725`) are Claude Fable 5.2 only; 3 live Neon vision calls have unrecorded tokens.
  - `r1` (`repair_1`): **FAIL 0/2 smoke** (`102.6 s`, `severe_underdetection, coordinate_or_scale_mismatch, slow_wall_budget`) — forced zero defocus produced pure shot noise (`contrast * sqrt(mean) ~ 2.3–2.4`), stage calibration rejected, 2048 px frames burned budget.
  - `r2` (`repair_2`): **FAIL 0/2 smoke** (`20.5 s`, `low_specimen_signal_or_blank_hole, severe_underdetection`) — bright-on-dark frame rejected by background brightness gate (`read()` required 95th-percentile block mean >= 250/1800 counts).
  - `r3` (`premise_escalation`): **FAIL 0/2 smoke** (`4.9 s`, `runtime_exception, severe_underdetection`) — uncaught `ApplicationServerException('Aperture mechanism is retracted.')` at `0.2 s` before acquiring any frame.
- **Metered factory loop Run 2 (`find_particles_followup_v2`, seeded from `cold_r3`, `--engine python`) — 0/3 PASSED:**
  - `seed_r3/eval.json` took `5.0 s` wall; loop baseline probe took `4.8 s` (`112.7 s` total loop twin wall). Recorded specialist tokens (`305,120 / 35,276`) are Claude Fable 5.2 only; 2 live Neon vision calls (`r2`, `r3`) have unrecorded tokens (`r1` had no failure frame because `seed_r3` crashed before imaging).
  - `r1` (`repair_1`): **FAIL 0/2 smoke** (`43.3 s`, `illuminated_fov_clipping, detector_saturation, severe_underdetection, coordinate_or_scale_mismatch`) — camera axes rotated/transposed ~90° vs stage axes; high thresholds dropped small particles (`0/16` and `2/75` matched).
  - `r2` (`repair_2`): **FAIL 0/2 smoke** (`28.5 s`, `severe_underdetection`) — fragile particle-recurrence calibration gate raised `_Incomplete` and returned `[]` on both seeds.
  - `r3` (`premise_escalation`): **FAIL 0/2 smoke** (`36.1 s`, `low_specimen_signal_or_blank_hole, severe_underdetection, coordinate_or_scale_mismatch`) — only `3/199` matched despite visible particles.
- **Upstream grader diagnosis (`diag-001`, unmetered):** Perfect image-frame detections (`results/diagnostics/find_particles_oracle_ceiling.json`) scored **0/6** on `MLM3_Challenges@7043f1d` (mean F1 `0.0083` cal ON, `0.0069` cal OFF) due to a `62.8–446.6 nm` hidden `t=0` `calStage + HY.mag` offset. Reported upstream -> patched in `d6834ac`.
- **Standalone Astra synthesis AFTER 6 loop failures (`fp-obs-001`, UNMETERED):** GPT-6.3 Astra wrote `skills/find_particles.py` outside `autotem/factory.py` (`im0` anchor + direction-only orthogonal `R` + chained stitching + underfocus). Recorded verification receipts: observable-frame Chrome dev **6/6** (`0.9119`, F1 `0.8218`, `28.98 s`, sum `173.9 s`); initial observable-frame Chrome val **6/6** (`0.9179`, F1 `0.8550`, `26.82 s`, sum `160.9 s`); old `7043f1d` official `0/12`.
- **Further unmetered post-loop work:** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/find_particles/`) cut to 5 stitched frames (`10.77 s` reused Chrome val, `0.9654` obs). Post-speed-opt adaptation for `d6834ac`: +16/-8 lines vs speed-opt candidate (`git:bf684ac`) (acquired anchor before `-15 µm` defocus to eliminate a `34.1 nm` beam-tilt carryover shift + flux-adapted exposure).
- **Historical `bf684ac` (`0a7f657`) snapshot:** Isolated dev `6/6` (`0.9601`, `12.44 s`), isolated reused val `6/6` (`0.9609`, `12.22 s`), sequential reused val6 `6/6` (`0.9637`, `11.29 s`).

| Class | Run | Attempt | Stage | Engine | Coder Model | Coder Tokens (In / Out) | Vision / Analyst | Twin (s) | Smoke / Score | Failure Tags |
|---|---|---|---|---|---|---:|---|---:|---|---|
| `baseline_timeout` | `baseline-001` | `find_particles_timeout` | `generation` | `—` | `codex:gpt-6.3-astra:high` | — | — | 0.0 | Timeout before evaluation | timeout_300s_tokens_unknown |
| `baseline` | `oneshot_codex_gpt63astra_dev6` | `find_particles_baseline` | `oneshot` | `chrome` | `codex:gpt-6.3-astra:high` | 25,608 / 12,954 | — | 1753.1 sum | FAIL / dev=0.0000 (0%) | illuminated_fov_clipping; detector_saturation; severe_underdetection; slow_wall_budget; coordinate_or_scale_mismatch |
| `primary_loop` | `cold_particles_frozen_v1` | `find_particles_r1` | `repair_1` | `python` | `codex:gpt-6.3-astra:high` | 2,878,722 / 19,234 | V:ok_tokens_unrecorded, A:claude-fable-5-2:high | 102.6 | FAIL (0/2) | severe_underdetection; coordinate_or_scale_mismatch; slow_wall_budget |
| `primary_loop` | `cold_particles_frozen_v1` | `find_particles_r2` | `repair_2` | `python` | `codex:gpt-6.3-astra:high` | 6,138,459 / 28,231 | V:ok_tokens_unrecorded, A:claude-fable-5-2:high | 20.5 | FAIL (0/2) | low_specimen_signal_or_blank_hole; severe_underdetection |
| `primary_loop` | `cold_particles_frozen_v1` | `find_particles_r3` | `premise_escalation` | `python` | `codex:gpt-6.3-astra:high` | 39,337 / 16,827 | V:ok_tokens_unrecorded, A:claude-fable-5-2:high | 4.9 | FAIL (0/2) | runtime_exception; severe_underdetection |
| `primary_loop` | `find_particles_followup_v2` | `find_particles_r1` | `repair_1` | `python` | `codex:gpt-6.3-astra:high` | 41,548 / 17,946 | A:claude-fable-5-2:high | 43.3 | FAIL (0/2) | illuminated_fov_clipping; detector_saturation; severe_underdetection; coordinate_or_scale_mismatch |
| `primary_loop` | `find_particles_followup_v2` | `find_particles_r2` | `repair_2` | `python` | `codex:gpt-6.3-astra:high` | 1,409,444 / 23,945 | V:ok_tokens_unrecorded, A:claude-fable-5-2:high | 28.5 | FAIL (0/2) | severe_underdetection |
| `primary_loop` | `find_particles_followup_v2` | `find_particles_r3` | `premise_escalation` | `python` | `codex:gpt-6.3-astra:high` | 2,570,427 / 21,367 | V:ok_tokens_unrecorded, A:claude-fable-5-2:high | 36.1 | FAIL (0/2) | low_specimen_signal_or_blank_hole; severe_underdetection; coordinate_or_scale_mismatch |

### `raster_count`
- **Baseline (1-shot `codex:gpt-6.3-astra:high`, Chrome dev):** Failed **0/6** (`0.0000`, `78.44 s` mean, `470.6 s` sum). Severe underdetection (`1–5` counted vs `200–234` true, `97.5–99.6%` error) because condensed beam edges inflated threshold floor ~10× at zero defocus.
- **Metered primary factory loop (`cold_particles_frozen_v1`, unchanged `factory-frozen-pre-particles`, `--engine python`, `gpt-6.3-astra` + `gemini-4-neon` vision + `claude-fable-5-2` analyst):**
  - Baseline frame probe took `81.6 s` wall (`441.5 s` total loop twin wall). Recorded specialist tokens (`68,901 / 24,809`) are Claude Fable 5.2 only; 2 live Neon vision calls have unrecorded tokens.
  - `r1` (`repair_1`): **FAIL 0/2 smoke** (`60.3 s`, `severe_overdetection`) — pilot maximized raw count at `-4 µm` defocus on unbinned 1 nm/px frames and merged poorly (`478` vs `210` on seed 2).
  - `r2` (`repair_2`): **PASS 6/6 python dev** (`0.7700`, `89.62 s` mean, `192.3 s` twin wall). Python `val_gate`: **6/6** (`0.7441`, `103.16 s`, `107.3 s` wall). Separate Chrome verify of unmodified `r2`: dev **6/6** (`0.7608`, `94.33 s`, `1.0–11.0%` err); initial Chrome `val_seeds` **6/6** (`0.6686`, `148.72 s`, `2.6–9.5%` err). Promoted `r2`.
- **Unmetered sequential carryover fix (`seq-001`):** First 4-skill `official-sequential` Chrome test (`605.0 s` wall) failed `raster_count` `0/3` (`count=0`) after `center_c2_aperture` left `beamShift=0.54`. Added pure-AutoScript beam-shift centroid recovery + intensity fallback outside the loop -> sequential val3 **3/3** (`0.7492`, `100.43 s`, `660.4 s` 4-skill wall) and isolated reused val6 **6/6** (`0.7483`, `100.91 s`, `108.3 s` wall).
- **Unmetered Gemini speed pass (`speedopt-001`) & `0a7f657` focus guard (`0a7f657-001`):** Parallel Gemini 4 Neon (`high`) speed pass (`results/speed_opt/raster_count/`) cut to 4×512 px tiles + opposite-ring ridge rejection (`4.97 s` reused Chrome val, `0.9838`; sequential reused val3 missed seed 54 at `15.79%`, sequential reused val6 `6/6`). After upstream `0a7f657` added slight starting defocus offsets (`+1.35/+1.31 µm` on dev seeds 1 & 20), an unmetered patch (+15/-1 lines vs speed-opt candidate (`git:bf684ac`)) switched from fixed `-1.2 µm` to relative `initial_focus - 3.0 µm` plus a `-5.5 µm` low-contrast guard.
- **Historical `bf684ac` (`0a7f657`) snapshot:** Isolated dev `5/6` (`0.8195`, `5.07 s` — dev seed 12 counted `249` vs `214`, `16.36%` error vs `15%` limit), isolated reused val `6/6` (`0.9835`, `5.04 s`), sequential reused val6 `6/6` (`0.9841`, `4.85 s`). *(Note: later stitched `raster_count` updates and replays on these same starts are reported in [`../README.md`](../README.md).)*

| Class | Run | Attempt | Stage | Engine | Coder Model | Coder Tokens (In / Out) | Vision / Analyst | Twin (s) | Smoke / Score | Failure Tags |
|---|---|---|---|---|---|---:|---|---:|---|---|
| `baseline_timeout` | `baseline-001` | `raster_count_timeout` | `generation` | `—` | `codex:gpt-6.3-astra:high` | — | — | 0.0 | Timeout before evaluation | timeout_300s_tokens_unknown |
| `baseline` | `oneshot_codex_gpt63astra_dev6` | `raster_count_baseline` | `oneshot` | `chrome` | `codex:gpt-6.3-astra:high` | 28,188 / 13,752 | — | 470.6 sum | FAIL / dev=0.0000 (0%) | severe_underdetection; slow_wall_budget |
| `primary_loop` | `cold_particles_frozen_v1` | `raster_count_r1` | `repair_1` | `python` | `codex:gpt-6.3-astra:high` | 43,544 / 14,370 | V:ok_tokens_unrecorded, A:claude-fable-5-2:high | 60.3 | FAIL (0/2) | severe_overdetection |
| `primary_loop` | `cold_particles_frozen_v1` | `raster_count_r2` | `repair_2` | `python` | `codex:gpt-6.3-astra:high` | 43,138 / 17,767 | V:ok_tokens_unrecorded, A:claude-fable-5-2:high | 192.3 | PASS / dev=0.7700 (100%) | slow_wall_budget |
| `primary_loop` | `cold_particles_frozen_v1` | `raster_count_r2` | `val_gate` | `python` | `—` | — | — | 107.3 | val=0.7441 (100%) | — |

## 5. Unmetered Work & Unrecoverable Fields

The saved results omit the following measurements.

| Missing / Unrecoverable Field | Affected Scope | Why It Is Unrecoverable |
|---|---|---|
| Tokens for two baseline timeouts | Localization and counting | Original requests timed out before the CLI returned usage. |
| Gemini 4 Neon vision tokens | Nine reports in the primary loop, one of them reused, plus one reused report in `ablation_eucentric_real_neon_v2` | `AntigravityVisionAdapter._run_t3_acp_neon()` (`autotem/llm_adapters.py`) hardcodes `input_tokens=0, output_tokens=0` and precomputed vision reports saved text only. |
| Standalone `find_particles` LLM calls, tokens, and exploratory twin time | `fp-obs-001` (`skills/find_particles.py`) | Authored by GPT-6.3 Astra outside `autotem/factory.py`; only final verification receipts (`results/diagnostics/find_particles_observable_*.json`) were saved. |
| Parallel Gemini speed-opt LLM calls, tokens, and exploratory twin time | `speedopt-001` (all 5 skills in `results/speed_opt/`) | Run as 5 parallel delegated sessions outside `factory.py`; only candidate files and benchmark receipts were saved. |
| Carryover & grader-fix LLM calls, tokens, and exploratory probes | `seq-001`, `d6834ac-001`, `0a7f657-001` | Applied as targeted outside-loop patches; only git diffs, `decisions.tsv`, and Chrome verification receipts exist. |
| Per-task baseline parallel wall time | 1-shot baseline (`oneshot_codex_gpt63astra_dev6/eval.json`) | All 30 baseline trials shared one 10-worker pool (`394.0 s` total wall); only per-seed execution sums are separable by task. |
| Wall-clock seconds on observable-frame and diagnostic receipts | `find_particles_oracle_ceiling.json`, `find_particles_observable_*.json`, `speed_opt/find_particles/*.json`, `speed_opt/raster_count/carryover_chrome.json` | Those scripts saved per-seed `seconds` (or F1/offsets only), not `total_wall_seconds`. |
| Per-call split of Claude failure-analyst tokens | `factory_v2_*`, `cold_particles_frozen_v1`, `find_particles_followup_v2`, `ablation_eucentric_*` | `factory_log.jsonl` stored coder tokens per row; `swarm_summary.json` stored only the run-level sum `(coder + specialist)`. Run-level specialist totals are exact by subtraction, but per-iteration analyst tokens are not separable. |

## 6. Standalone Harbor Benchmark & Later Updates

The [Harbor comparison](harbor_comparison.md) measures how often each model could write a procedure from scratch. The [README](../README.md) links the benchmark, stitching, transfer and mixed-powder records for the five final procedures.

## 7. Recompute & Verify

Recompute the three primary tables and the two earlier aperture campaign totals from the saved records.

```bash
.venv/bin/python scripts/development_costs.py --check
```
