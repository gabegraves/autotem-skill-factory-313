# AutoTEM repairs microscope procedures by changing what they measure

Gabe Graves and Chloe Isabella Tsang · Microscopy Hackathon 3 · Challenge 3.13

[Film](autotem.mp4) · [Captions](autotem.vtt) · [One-page paper](one_page_writeup.pdf) · [Disclosure](../DISCLOSURE.md)

All microscope images come from the EDMORE simulator. The film uses synthetic narration. Quoted text below follows the audio.

## 0:00 · When “Good” misses the tolerance

On development start 1, the [built-in routine](../results/checked_2286959/vendor_c2.json) reported `quality=Good`. Its normalized aperture error fell from 0.34131 to 0.04606, still above the 0.01 limit. The drawing shows how the second condenser aperture (C2) selects part of the beam. The drawing is schematic.

> This is a simulated electron microscope with a built-in routine that says it's aligned correctly. In this case, the aperture error was over four times the limit.

> The aperture is a small hole that selects part of the electron beam.

## 0:17 · How the factory tests a repair

The numbered excerpts come from [the factory](../autotem/factory.py). AutoTEM checks the generated Python for forbidden calls, then tests it on two simulated starting states. If both pass, it tests the remaining four. After a failure, the model receives the code, the measured errors and available image analysis.

> In our project, AutoTEM, we let a language model write Python procedures and try them out on a simulated electron microscope.

## 0:26 · Measuring the center of camera noise

With the aperture fixed on an earlier simulator, the [original experiment](../results/diagnostics/c2_observable_sweep_20261215T220434Z/raw_trials.json) measured the distance between image centers at two intensities. Shifting the beam 20 µm reduced that distance from 26.61 to 0.39 pixels. The normalized aperture error stayed at 0.551.

The [viewer](../scripts/aperture_demo.py) shows a [repeat with a beam-off control](../results/diagnostics/c2_signal/). The corresponding distances were 26.59 and 0.41 pixels. Both shifted frames averaged about 3.19 counts per pixel, consistent with the beam-off readings. A small separation alone could make a misaligned aperture look centered.

> We tried this with an earlier simulator. We kept the aperture fixed and moved the beam sideways.

> The two pictures shown have centres separated by less than a pixel and are equally dark as with the beam off.

## 0:41 · Changing the measurement

In the [recorded repair loop](../results/factory/factory_v2_c2_3role/center_c2_aperture/factory_log.jsonl), the first revision followed bright ellipses as intensity changed and failed both initial tests. In a [diagnostic replay](../results/diagnostics/c2_signal/first_repair.json), that revision judged both alignments reliable with less than 0.07 pixels of motion. Both aperture offsets still measured about 5.8 µm. The next revision established a reference at two camera lengths, then imaged the aperture directly. It passed all six development tests at the time. The current compliance check rejects a variable attribute name in that historical draft. The [replay script](../scripts/replay_aperture_repairs.py) distinguishes both drafts from the finished procedure.

> The first repair failed. The software forwards the incorrect code, error size, and image analysis to the model again for another try.

> We instead measured the beam position at two camera lengths, and all six checks passed.

## 0:56 · Separating tilt from image shift

The first five frames establish a beam reference in TEM diffraction. The first two use the same crop and separate contrast scales. At camera lengths of 235 and 1,150 mm the fitted horizontal positions were −2.77 and +4.57 pixels relative to the detector center. The schematic explains why changing camera length reveals the tilt contribution. Its vertical scale is illustrative.

> You can see from the plot that at the longer camera length the tilted beam will drift further on the detector and that the fixed image shift stays the same.

## 1:06 · Seven images and one calibration move

The recording shows the [finished procedure](../skills/center_c2_aperture.py) on a fresh Chrome simulation at development start 1. We cut the wait for simulator startup. The camera sequence plays at its original speed. The procedure switches to STEM diffraction to image the C2 aperture. Frame 6 shows the aperture before a known 14 µm move and frame 7 shows it afterward. The disk displacement calibrates the final correction. The procedure makes that correction without taking another image. The independent grader measured a final normalized error of 0.000290 in this run.

> Then we run the procedure without the language model. We use a sequence of seven camera images and the procedure moves the aperture.

> We deliberately displace the aperture by a known distance.

## 1:20 · Six matched development starts

[Figure 1 of the paper](figures/aperture.png) plots the same six pairs in nanometers. Run `.venv/bin/python scripts/plot_aperture.py --out results/tmp/aperture.png` from the repository root after setup to redraw it.

The [built-in routine](../results/checked_2286959/vendor_c2.json) and [AutoTEM](../results/checked_2286959/matched_c2.json) began at the same six offsets in this separate comparison. The built-in routine reported “Good” six times but finished above 0.01 every time. AutoTEM passed all six. The horizontal scale is logarithmic. The paired run on start 1 ended at 0.000232.

> The built-in routine missed the tolerance every time. Our procedure passed all six.

## 1:27 · Where the repair loop stopped

The [development logs](per_task_development_logs.md) record revisions for autofocus, eucentric height, aperture centering, raster counting and particle localization. The first four benefited from the loop. After six failed repairs we built the locator separately. All five underwent further work outside the loop. At runtime the procedures use camera images and AutoScript controls without a language model or network access.

> The factory loop developed or improved four of five procedures. We implemented the particle locator separately, after six failed repairs.

## 1:36 · Checking both ends of a rod

[The recorded field and paired scores](figures/powder_aligned.png) show a zinc oxide rod on 40 nm carbon. The locator aligns survey images to the starting view, refits outlines and checks rod tips. On the [development mixture](../results/mixture_study/alignment/layout_7.json), mean F₁ rose from 0.485 to 0.816. Each plotted point averages three queries run twice. F₁ is the harmonic mean of precision and recall.

> The yellow marks are the tips and center of the rod.

## 1:40 · Where the gains stopped

On [one additional powder](../results/mixture_study/alignment/layout_11.json) and [a second](../results/mixture_study/alignment/layout_64.json), we tested three queries twice for each film thickness. A pass required F₁ of at least 0.60. The revised locator passed 12 of 24 checks, up from 6. On 8 nm carbon, passes rose from 4 to 10 of 12. On 40 nm carbon both versions passed only 2 of 12.

> We ran the locator on two other powder mixtures.

> All six additional successes were on eight nanometer carbon. For forty nanometer carbon, both versions passed two out of twelve.

## 1:53 · December 17 local validation

The [December 17 grader](../REWARD_CARD.md) makes stage moves exact for localization and counting. The five procedures passed on all six reused starts in both the [first run](../results/checked_e87da64/upstream_val6.json) and the [clean install](../results/checked_e87da64/clean/upstream_val6.json). Mean times per start were 47.65 and 42.27 seconds, with scores of 0.96929 and 0.97273. The aperture and powder experiments used their earlier conditions. These results cover local simulations only.

> The organizers updated the grader. All 30 checks passed in both runs.
