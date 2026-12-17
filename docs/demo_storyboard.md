# AutoTEM aperture demonstration

Gabe Graves and Chloe Isabella Tsang · Microscopy Hackathon 3 · Challenge 3.13

[Film](autotem.mp4) · [Captions](autotem.vtt) · [One-page paper](one_page_writeup.pdf) · [Contributions and AI disclosure](../DISCLOSURE.md)

The screen recording combines a historical experiment, a fresh simulator run and the earlier matched comparison. The narration is synthetic. All images of the microscope beam came from EDMORE.

## 0:00 · The microscope’s own result

The [built-in routine](../results/checked_2286959/vendor_c2.json) reported `quality=Good` on development start 1. Its final normalized error was 0.046058. The threshold was 0.01. The column drawing illustrates the aperture in cross section. Its distances are schematic.

> This is a simulated electron microscope with a built-in routine that says it's aligned correctly. In this case, the aperture error was over four times the limit.

> The aperture is a small hole that selects part of the electron beam.

## 0:17 · The factory

The line numbers refer to [the repair loop](../autotem/factory.py). The film shows selected statements. Development used a language model. The finished code takes camera measurements and sends AutoScript commands.

> In our project, AutoTEM, we let a language model write Python procedures and try them out on a simulated electron microscope.

## 0:26 · Fixed aperture and blanked beam

The [interactive viewer](../scripts/aperture_demo.py) recomputes values from the [recorded control](../results/diagnostics/c2_signal/). This repeats Chloe Isabella Tsang’s [earlier measurement](../results/diagnostics/c2_observable_sweep_20261215T220434Z/report.md) with additional beam-off images. At a beam shift of 20 µm the separation was 0.41 pixels. Both images had about 3.19 counts per pixel, consistent with the beam-off control. An image centroid alone cannot establish alignment here.

> We tried Chloe's test on an old simulator. We held the aperture still and moved the beam sideways to see what happens to the centre when you change the brightness.

> The two pictures shown have centres separated by less than a pixel and are equally dark as with the beam off.

## 0:45 · The two recorded repairs

The viewer reads the [development log](../results/factory/factory_v2_c2_3role/center_c2_aperture/factory_log.jsonl). The first repair used an intensity sweep and missed tolerance. The second used two camera lengths and passed all six development starts at the time. The current checker rejects a variable attribute name in the second draft’s restoration code. [Replay both drafts and the shipped procedure](../scripts/replay_aperture_repairs.py) to see the difference. The replay uses saved model responses and new simulator tests.

> The first repair failed. The software forwards the incorrect code, error size, and image analysis to the model again for another try.

> We instead measured the beam position at two camera lengths, and all six checks passed.

## 1:00 · Tilt and image shift

The diagram illustrates the two contributions to detector position. Camera lengths of 235 and 1150 mm come from the run. The slope and vertical scale are schematic.

> You can see from the plot that at the longer camera length the tilted beam will drift further on the detector and that the fixed image shift stays the same.

## 1:09 · Running the shipped procedure

The screen recording shows [the current skill](../skills/center_c2_aperture.py) on a fresh Chrome twin at development start 1. We cut the wait for the simulator to start. The camera sequence runs at original speed. The sixth and seventh images bracket a 14 µm calibration move. The measured response gives the correction. The last image precedes that correction. The grader measured the final normalized error as 0.000290 in this recording.

> Then we run the procedure without the language model. We use a sequence of seven camera images and the procedure moves the aperture.

> We deliberately displace the aperture by a known distance.

## 1:24 · Matched development starts

The plot uses the [built-in procedure](../results/checked_2286959/vendor_c2.json) and [AutoTEM](../results/checked_2286959/matched_c2.json) on the same six starting conditions. The horizontal scale is logarithmic. The earlier paired run on start 1 ended at 0.000232. Camera noise changes the final digits across runs.

> The built-in routine missed the tolerance every time. Our procedure passed all six.

## 1:31 · Earlier model comparison

[All 72 Harbor attempts](model_attempts.csv) include the original 60 and a separate 12-attempt retest. A dash denotes a missing file, scored zero. Each number is the number of checks passed out of six. The final procedures came from separate development work. See the [protocol and failures](harbor_comparison.md) and [per-task logs](per_task_development_logs.md).

> We had four models attempt five problems, three times each. Each model had to write code from scratch. Out of sixty attempts, thirty eight passed all six tests.

## 1:42 · Earlier localization study

The [powder study](../results/mixture_study/alignment/) compared the original and revised locator. The marked zinc oxide rod comes from the development image. The adjacent table reports separate tests on two additional mixtures. On 8 nm carbon, passes rose from 4 to 10 out of 12. On 40 nm carbon both versions passed 2 of 12.

> The factory loop developed or improved four of five procedures. We implemented the particle locator separately, after six failed repairs.

## 1:52 · December 17 grader

The organizers removed backlash and move-scale error for localization and counting. On the [updated grader](../REWARD_CARD.md), all five procedures passed the same six reused validation starts in the [first run](../results/checked_e87da64/upstream_val6.json) and [clean installation](../results/checked_e87da64/clean/upstream_val6.json). The local scores were 0.96929 and 0.97273. Mean execution times were 47.65 and 42.27 seconds per start. The jury chooses its own starts. The microscope footage, aperture comparison, Harbor attempts and powder study retain their earlier conditions.

> The organizers updated the grader. All 30 checks passed in both runs.
