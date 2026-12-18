# AutoTEM repairs microscope procedures by changing what they measure

Gabe Graves (Trained Matter) and Chloe Isabella Tsang (University of Southern California) · Microscopy Hackathon 3 · Challenge 3.13

[Film](autotem.mp4) · [Captions](autotem.vtt) · [One-page paper](one_page_writeup.pdf) · [Disclosure](../DISCLOSURE.md)

All microscope images come from the EDMORE simulator. The film uses synthetic narration. Quoted text below follows the audio. In the recorded viewer the code-generator field shows the role, “Language model”. The [disclosure](../DISCLOSURE.md) names the models.

## 0:00 · When “Good” misses the tolerance

On development start 1, the [built-in routine](../results/checked_2286959/vendor_c2.json) reported `quality=Good`. Its normalized aperture error fell from 0.34131 to 0.04606, still above the 0.01 limit. The drawing shows how the second condenser aperture (C2) selects part of the beam. The drawing is schematic.

> Hi, I'm Gabe Graves from Trained Matter, and this is work with Chloe Isabella Tsang at the University of Southern California. Before an electron microscope can image anything, someone has to align it, and those procedures are written by hand.

> Could a language model write them, so they then run without it? Here's the difficulty. This simulated microscope's own aperture routine reports "Good", with the error still over four times the limit.

> That's the C2 aperture, a small hole that selects the part of the beam reaching the specimen.

## 0:32 · How the factory tests a repair

The numbered excerpts come from [the factory](../autotem/factory.py). AutoTEM checks the generated Python for forbidden calls, then tests it on two simulated starting states. If both pass, it tests the remaining four. After a failure, the model receives the code, the measured errors and available image analysis.

> AutoTEM is our factory. A model drafts a Python procedure, the EDMORE simulator tests it, and each failure goes back with the measured error.

## 0:39 · Measuring the center of camera noise

With the aperture fixed on an earlier simulator, the [original experiment](../results/diagnostics/c2_observable_sweep_20261215T220434Z/raw_trials.json) measured the distance between image centers at two intensities. Shifting the beam 20 µm reduced that distance from 26.61 to 0.39 pixels. The normalized aperture error stayed at 0.551.

The [viewer](../scripts/aperture_demo.py) shows a [repeat with a beam-off control](../results/diagnostics/c2_signal/). The corresponding distances were 26.59 and 0.41 pixels. Both shifted frames averaged about 3.19 counts per pixel, consistent with the beam-off readings. A small separation alone could make a misaligned aperture look centered.

> The obvious signal is how the beam moves as its intensity changes. On an earlier simulator, we held the aperture fixed and shifted the beam.

> The motion fell below a pixel, with the aperture still off centre. Those frames are as dark as with the beam off. That's the centre of camera noise.

## 0:55 · Changing the measurement

In the [recorded repair loop](../results/factory/factory_v2_c2_3role/center_c2_aperture/factory_log.jsonl), the first revision followed bright ellipses as intensity changed and failed both initial tests. In a [diagnostic replay](../results/diagnostics/c2_signal/first_repair.json), that revision judged both alignments reliable with less than 0.07 pixels of motion. Both aperture offsets still measured about 5.8 µm. The next revision established a reference at two camera lengths, then imaged the aperture directly. It passed all six development tests at the time. The current compliance check rejects a variable attribute name in that historical draft. The [replay script](../scripts/replay_aperture_repairs.py) distinguishes both drafts from the finished procedure.

> The factory's first repair trusted that kind of signal, called the alignment reliable, and failed.

> The second changed the measurement: beam position at two camera lengths. It passed all six development starts.

## 1:07 · Separating tilt from image shift

The first five frames establish a beam reference in TEM diffraction. The first two use the same crop and separate contrast scales. At camera lengths of 235 and 1,150 mm the fitted horizontal positions were −2.77 and +4.57 pixels relative to the detector center. The schematic explains why changing camera length reveals the tilt contribution. Its vertical scale is illustrative.

> A tilted beam lands further out at the longer camera length, while a fixed image shift stays put. That separates the two.

## 1:14 · Seven images and one calibration move

The recording shows the [finished procedure](../skills/center_c2_aperture.py) on a fresh Chrome simulation at development start 1. We cut the wait for simulator startup. The camera sequence plays at its original speed. The procedure switches to STEM diffraction to image the C2 aperture. Frame 6 shows the aperture before a known 14 µm move and frame 7 shows it afterward. The disk displacement calibrates the final correction. The procedure makes that correction without taking another image. The independent grader measured a final normalized error of 0.000290 in this run.

> Here's the finished skill, with no language model and no network. Seven camera frames, the last two before and after a known aperture move, then one correction.

## 1:25 · Six matched development starts

[Figure 1 of the paper](figures/aperture.png) plots the same six pairs in nanometers. Run `.venv/bin/python scripts/plot_aperture.py --out results/tmp/aperture.png` from the repository root after setup to redraw it.

The [built-in routine](../results/checked_2286959/vendor_c2.json) and [AutoTEM](../results/checked_2286959/matched_c2.json) began at the same six offsets in this separate comparison. The built-in routine reported “Good” six times but finished above 0.01 every time. AutoTEM passed all six. The horizontal scale is logarithmic. The paired run on start 1 ended at 0.000232.

> On six matched starts, the built-in routine said "Good" and missed tolerance every time. Our skill passed all six.

## 1:31 · Where the repair loop stopped

The [development logs](per_task_development_logs.md) record revisions for autofocus, eucentric height, aperture centering, raster counting and particle localization. The first four benefited from the loop. After six failed repairs we built the locator separately. All five underwent further work outside the loop. At runtime the procedures use camera images and AutoScript controls without a language model or network access.

[The recorded field and paired scores](figures/powder_aligned.png) show a zinc oxide rod on 40 nm carbon. The locator aligns survey images to the starting view, refits outlines and checks rod tips. On the [development mixture](../results/mixture_study/alignment/layout_7.json), mean F₁ rose from 0.485 to 0.816. Each plotted point averages three queries run twice. F₁ is the harmonic mean of precision and recall.

> The loop has limits. It developed or improved four of our five skills, but particle location, here marking a zinc oxide rod, failed six repairs. We built it separately.

## 1:42 · Where the gains stopped

On [one additional powder](../results/mixture_study/alignment/layout_11.json) and [a second](../results/mixture_study/alignment/layout_64.json), we tested three queries twice for each film thickness. A pass required F₁ of at least 0.60. The revised locator passed 12 of 24 checks, up from 6. On 8 nm carbon, passes rose from 4 to 10 of 12. On 40 nm carbon both versions passed only 2 of 12.

> On two more powder mixtures, passes doubled, from six to twelve of twenty-four. But every gain was on eight nanometre carbon film. On forty nanometres, both versions passed two of twelve.

## 1:53 · December 17 local validation

The [December 17 grader](../REWARD_CARD.md) makes stage moves exact for localization and counting. The five procedures passed on all six reused starts in both the [first run](../results/checked_e87da64/upstream_val6.json) and the [clean install](../results/checked_e87da64/clean/upstream_val6.json). Mean times per start were 47.65 and 42.27 seconds, with scores of 0.96929 and 0.97273. The aperture and powder experiments used their earlier conditions. These results cover local simulations only.

> On the organizers' updated grader, all thirty local checks passed in both runs, on starts reused in development. Unseen seeds are the real test.

## 2:02 · What we would check on an instrument

The closing card repeats that every result in the film comes from simulation. We ran no procedure on a physical microscope.

> Everything here is simulation. On a real microscope, we'd first add an independent image after the final move.
