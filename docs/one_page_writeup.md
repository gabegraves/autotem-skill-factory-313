# Development of microscope procedures on a TEM simulator

Gabe Graves and Chloe Isabella Tsang

Microscopy Hackathon 3, Challenge 3.13, HU Berlin site

[One-page PDF](one_page_writeup.pdf) · [Video](autotem.mp4) · [Model attempts](model_attempts.csv) · [Attribution](../DISCLOSURE.md)

## Abstract

AutoTEM is our software package for developing reusable Python procedures on a simulated transmission electron microscope. We used AutoTEM to align the second condenser aperture from six matched initial conditions. The built-in procedure returned 6 "Good" results, none within tolerance. Our AutoTEM procedure brought all 6 trials within tolerance.

## Methods

GPT-6.3 Astra generates the code. We check for forbidden functions and run it on the EDMORE [1, 2] microscope simulator. Errors are sent back to the language model for correction. Each valid draft was first tested on two states, and when successful, it was then tested on four additional states (six in total). GPT-6 Luna also contributed to the revision of the autofocus software. The final scripts in Python do not invoke any language models. They exclusively interface with AutoScript commands and camera images. They do not access network resources nor consult the simulator's internals during execution. The loop for drafting and main repair used 44 model requests plus one reused report. Two additional requests timed out. Later cost records are incomplete.

## Development results

Chloe's diagnostic experiment on the earlier simulator set a fixed aperture and shifted the beam by 20 µm. The separation between the two centroid locations for the two intensities dropped from 26.61 to 0.39 pixels. We repeated this experiment, and found that both shifted frames were as dark as the beam-off control. To distinguish tilt from image shift, beam position was measured for two camera lengths, 235 mm and 1150 mm. We calibrate the correction with a known aperture movement. The built-in alignment procedure lowered the normalized aperture error to 0.021–0.050 in 6 matched development runs, while AutoTEM lowered it to 0.00017–0.00065 within a 0.01 tolerance.

In Harbor, four models wrote independent code from scratch in the Python simulator with a limit of 25 turns and 14 minutes per attempt for three attempts per model per task. 38 out of 60 attempts passed all six checks. Eight files that remained unchanged were regraded after verifier crashes. For particle localization we performed a separate retest with changes in prompt, stop criterion, simulator, and grader. Only one of twelve solutions passed all six checks, and it was written by Astra.

**Table 1.** The groups of three numbers are counts of successful checks out of six for successive runs. A dash indicates a missing file (zero points scored). Total is the number of original attempts that passed all six checks.

| Model | Focus | Height | Aperture | Locate | Count | Total | Locate retest |
|---|---|---|---|---|---|---:|---|
| GPT-6.3 Astra | 6, 6, 6 | 6, 6, 6 | 6, 6, 6 | –, –, 0 | 6, –, 6 | 11/15 | 6, 4, 4 |
| GPT-6.2 Sol | 5, 6, 0 | 6, 0, – | 6, –, – | –, 0, 0 | 1, 6, – | 4/15 | 0, 0, 0 |
| Claude Fable 5.2 | 6, 6, 6 | 4, 6, 6 | 6, 6, 6 | 0, 0, 0 | 6, 6, 6 | 11/15 | 1, 0, 0 |
| Claude Opus 5.5 | 6, 6, 6 | 6, 6, 6 | 6, 6, 6 | 0, 0, 0 | 6, 6, 6 | 12/15 | 0, 0, 0 |

The factory loop developed or improved four of five procedures. Particle localization was unsuccessful after six attempts at repair and required independent implementation with Astra. In one field on 40 nm carbon, size or shape filters rejected detections near 76 of 138 missed compact particles. We have refit the particle boundaries, checked both ends of the rods and used absolute contrast to align the images where the reference signal was weak. Mean F₁ for the development mixture increased from 0.485 to 0.816.

![Recorded rod, fitted ends and mean F₁ by carbon thickness](figures/powder_aligned.png)

**Figure 1.** (a, b) ZnO rod on 40 nm carbon. Yellow marks at fitted tips and center. (c) Mean F₁ before (circles) and after (squares) revision. As localization metric, we use F₁, the harmonic mean of precision and recall, with a passing threshold of 0.60. We ran three size and shape queries for each carbon thickness. Every query was run twice.

## Discussion

We ran the modified locator on two additional powder mixtures. The original locator passed 6 out of 24, and the modified locator passed 12 out of 24. The extra 6 successes were all on 8 nm carbon. Both original and modified versions passed 2 out of 12 on 40 nm carbon.

**Local validation.** The Dec 17 grader update removed backlash and move-scale error for the particle localization and counting tasks only. We ran the same 5 procedures on the same 6 starting states that we used for development. All 30 checks passed in both runs. The first run took 47.65 seconds per start (score 0.96929) and a clean install took 42.27 seconds per start (score 0.97273). No physical microscope tests were conducted.

The code, prompts, and logs are linked in the project README. The prose and synthetic narration are AI-generated.

## References

1. C. Koch, M. Kumar and M. Zhao. [AI skill factory for autonomous microscopy](https://github.com/christophys/MLM3_Challenges/tree/e87da644bd550933a3cc0ddb9ec11f6263c3587f/skill_factory) (2026).
2. [EDMORE, TEM digital twin](https://github.com/ben-mengz/EDMORE/tree/4d8f5d606af7915a44ecdff2b3c5c902c5bc9d9b) (2026).
