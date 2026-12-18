# AutoTEM repairs microscope procedures by changing what they measure

Gabe Graves (Trained Matter) and Chloe Isabella Tsang (University of Southern California)

Microscopy Hackathon 3, Challenge 3.13, HU Berlin site

## Abstract

The built-in routine on a simulated transmission electron microscope reported “Good” on six aperture alignments. All six missed the tolerance. Our first repair also passed its own image test with the aperture still off center. AutoTEM returned the simulator’s independent error measurement to a language model. The next repair measured the aperture directly and passed six development tests. The final five Python procedures passed all 30 local checks twice on six starts reused during development.

## How the factory tests a repair

GPT-6.3 Astra drafted the five skills. AutoTEM screens for forbidden calls and tests each revision on two starts of the EDMORE simulator [1, 2]. If both pass, it tests four more. The model receives the failed code, the true error measured by the grader and any image analysis. The loop keeps the best-scoring candidate and stops at six passes or its repair limit.

Only autofocus passed all six starts on the first draft. The loop improved it and produced working procedures for height, aperture centering and counting. We revised all five outside the loop. The final files use AutoScript controls and images without a language model, external network requests or hidden simulator settings.

**Table 1. Development costs and execution times of the submitted skills on the December 17 grader**

| Procedure | Pass criterion | Revisions | Requests | Loop (s) | First (s) | Clean (s) |
|---|---|---:|---:|---:|---:|---:|
| Autofocus | \|Defocus\| < 50 nm | 2 | 3 | 502.6 | 6.75 | 2.63 |
| Eucentric height | Height error < 0.5 µm | 3 | 10 | 337.3 | 8.97 | 8.17 |
| C2 centering | Error < 0.01 | 2 | 6 | 156.6 | 6.58 | 7.00 |
| Particle location | F₁ ≥ 0.60 | 6 | 18 | 469.1 | 13.45 | 13.20 |
| Raster count | Count error ≤ 15% | 2 | 7 | 441.5 | 11.90 | 11.27 |

The 44 model requests cover five drafts, 15 revisions and 24 specialist calls. Three reports were empty. Two timeouts and one reused report are separate. Loop time counts only simulator use during repair. Later costs are incomplete. First and Clean give the final files’ mean runtimes over six starts, all passing.

## When a stationary beam gives the wrong answer

A misaligned second condenser aperture (C2) can make the beam move as intensity changes. In a replay on two earlier simulator starts, our first repair reduced this motion to 0.066 and 0.018 pixels. It declared both results reliable. The aperture was still 5.8 µm off center in each case, 29 times the tolerance.

The next repair separated beam tilt from image shift using two camera lengths. We later reduced the sequence to seven frames. Five diffraction images established the beam axis. Two in scanning mode showed the aperture opening before and after a known move. This calibrated the correction. Only the grader checked the final position.

![Aperture offsets for six paired starts](figures/aperture.png)

**Figure 1.** Six matched starts on an earlier simulator. The grader divides the true offset by 20 µm. The built-in routine left errors of 0.021–0.050 (412–998 nm). AutoTEM reached 0.00017–0.00065 (3–13 nm), below the 0.01 limit on all six starts.

## Particle localization on new powders

After six failed repairs we built the locator separately. Refitting particle outlines, checking rod tips and aligning survey images raised mean F₁, the harmonic mean of precision and recall, from 0.485 to 0.816 on the development mixture. On two additional powders, our revised locator passed 12 of 24 checks, up from 6. Every additional pass came on 8 nm carbon. Both versions passed only 2 of 12 on 40 nm carbon.

## Local validation

The December 17 grader makes stage motion exact for localization and counting only. In Chrome the five tasks took 47.65 s per start (score 0.96929) and 42.27 s after a clean install (0.97273). The grader discounts each pass rate for runtime and averages the five scores. The jury uses three unseen starts. On a physical instrument we would add an independent image after the final move.

[Replay instructions](https://github.com/gabegraves/autotem-skill-factory-313#reproduce-the-results), [first repair replay](https://github.com/gabegraves/autotem-skill-factory-313/blob/main/results/diagnostics/c2_signal/first_repair.json), [plotting script](https://github.com/gabegraves/autotem-skill-factory-313/blob/main/scripts/plot_aperture.py) and [development logs](https://github.com/gabegraves/autotem-skill-factory-313/blob/main/docs/per_task_development_logs.md). AI-assisted text (Astra, Inkling, Smaug) and synthetic narration.

[1] C. Koch, M. Kumar and M. Zhao, [AI skill factory for autonomous microscopy](https://github.com/christophys/MLM3_Challenges/tree/e87da644bd550933a3cc0ddb9ec11f6263c3587f/skill_factory) (2026). [2] [EDMORE digital twin](https://github.com/ben-mengz/EDMORE/tree/4d8f5d606af7915a44ecdff2b3c5c902c5bc9d9b) (2026).
