# What went wrong in the microscope tests

## A dark frame has a centroid

Chloe Isabella Tsang held the C2 aperture fixed on an earlier simulator and shifted the beam by 20 µm. The distance between the two intensity centroids fell from 26.61 to 0.39 pixels while the aperture error stayed at 0.551. In a [repeat with a beam-off control](results/diagnostics/c2_signal/), the shifted images and the deliberately blanked images both averaged about 3.19 counts per pixel. A centroid near the center of a dark camera frame tells us little about alignment.

Before interpreting a change in centroid, check for a visible disk and compare its signal with the camera background. In the [recorded procedure](docs/demo_storyboard.md), two camera lengths, 235 and 1,150 mm, let us separate beam tilt from image shift. The procedure then measures how far the image moves for a known aperture adjustment.

## “Good” can still miss the target

In a separate [matched comparison](results/checked_2286959/README.md) the built-in routine reported “Good” on all six development starts. It reduced the error from 0.271–0.357 to 0.021–0.050. The grader required less than 0.01. AutoTEM reached 0.00017–0.00065 on the same starts. The grader measured that difference directly. The dark-frame experiment does not establish why the built-in routine stopped.

## A detection can disappear during filtering

The factory [failed to repair localization in six attempts](docs/per_task_development_logs.md). We developed the working locator separately. On a later thick-carbon field, 80 of 138 missed particles had a candidate near the correct position. The size filter rejected 36 and the shape filter rejected 40.

We refitted the outlines in the original image and looked for both ends of a rod where a carbon strand continued past it. The first revision improved the mixture results but [missed the required repeat on a control specimen](results/mixture_study/). We kept that failure in the record and tested a separate revision that also checked image registration.

On [two additional mixtures](results/mixture_study/alignment/), the final locator improved from 4 to 10 passes in 12 checks on 8 nm carbon. On 40 nm carbon both versions passed only 2 of 12. More work is needed to distinguish a faint particle boundary from the support. Those repeated checks cover two mixtures and cannot establish a general thickness limit.

## A changed simulator can change the experiment

The [December 17 grader](REWARD_CARD.md) makes stage moves exact for localization and counting. An older twin can ignore the switch. Use the matched versions in [setup](scripts/setup_env.sh) and check for a stage-calibration warning. Accurate motion does not remove the image offset when magnification changes. Both procedures still register camera images.

## A passing score can hide a forbidden call

The [static checker](autotem/compliance.py) inspects imports and attribute access before running a candidate. It rejects an earlier C2 repair that used a computed attribute name during restoration. The submitted procedure uses explicit attributes. During development we also found that a probe could reach simulator state inside an earlier test container. We tightened the checker, separated container contents and [audited the saved actions and submissions](docs/harbor_comparison.md#what-the-jobs-could-see). A pattern scan alone cannot prove isolation.
