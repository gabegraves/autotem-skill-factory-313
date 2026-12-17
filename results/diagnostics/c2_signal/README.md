# What does a small centroid displacement measure?

Chloe Isabella Tsang’s [December 15 sweep](../c2_observable_sweep_20261215T220434Z/raw_trials.json) recorded image statistics on an earlier simulator. On development start 1, shifting the beam by 20 µm reduced the distance between the centers of two images from 26.61 to 0.39 pixels. The aperture error stayed at 0.551. The two shifted images averaged only 3.188 and 3.185 counts per pixel.

The original record contains statistics for this pair. **The images below are from a December 17 replay.** We repeated the sweep on the same Python twin and added two controls. After restoring the initial aperture and zero beam shift, we deliberately blanked the beam and then turned it back on. The aperture error was 0.550507 in every condition.

![The same field at three beam shifts and with the beam deliberately blanked, at two intensity settings](replay.png)

**Figure 1.** Each image is a 512 × 512 pixel exposure lasting 0.04 s. All panels use the same square-root brightness scale from 0 to 2,450 counts. The values printed on the images are raw means in counts per pixel. The distance below each column is between the two intensity-weighted image centers. Turning the beam back on at zero shift restored the signal, as shown in the last row of the table.

| Replay condition | Mean at 0.35 | Mean at 0.85 | Center separation (px) | Spatial SD at 0.35 | Spatial SD at 0.85 |
|---|---:|---:|---:|---:|---:|
| No shift | 1536.087 | 166.617 | 26.594 | 471.023 | 1.046 |
| 10 µm shift | 3.169 | 76.044 | 136.046 | 0.150 | 78.893 |
| 20 µm shift | 3.183 | 3.188 | 0.412 | 0.148 | 0.143 |
| Beam blanked | 3.194 | 3.197 | 1.329 | 0.144 | 0.148 |
| Beam restored | 1548.716 | 168.387 | 26.645 | 474.707 | 0.995 |

For a reproducibility check we also ran the commands below using the client’s current beam blanker interface. The two calls map to the same handlers in this twin. The 48-frame run took 44.212 s. The shifted frames averaged 3.199 and 3.182 counts per pixel, against 3.195 and 3.196 for the dark control. The shifted centroid separation was 1.120 pixels. This variation is one reason to inspect the images alongside their center coordinates.

Spatial SD is the standard deviation of the mean signal in nonoverlapping 32 × 32 pixel blocks, in counts per pixel. For each centroid we subtract the image’s second percentile, clip negative weights to zero and compute the weighted mean pixel position. The distance is Euclidean. Even random background counts have a centroid near the image center.

Both shifted images at 20 µm matched the dark control in mean and spatial variation. The small reading therefore cannot establish that an illuminated spot was stationary. This test used one starting state on the earlier setup, with a deliberate beam shift. The [current challenge](https://github.com/christophys/MLM3_Challenges/tree/22869598d4662abd09d95ef509d1f6e68bbcf054/skill_factory) starts the beam on the lens axis. We tested the submitted aperture procedure in a [separate matched comparison](../../checked_2286959/).

## Reproduction

After [setup](../../../README.md#reproduce-the-results), run `.venv/bin/python scripts/check_c2_signal.py` to recompute the table from [ten saved frames](frames.npz). The [record](record.json) includes the source hashes, settings and simulator revisions. We acquired 44 frames to reproduce the sweep and four for the controls. The full run took 55.442 seconds. We retained the three shift pairs and the two controls.

The following optional commands extract the historical revisions into a temporary directory and leave the current installations intact. The [diagnostic](../../../scripts/check_c2_signal.py) reads aperture error for evaluation only. It runs outside the submitted procedures. Fresh camera noise changes the last digits and can move a centroid on a dark image by several pixels.

```bash
set -euo pipefail
h=$(mktemp -d)
echo "$h"
mkdir "$h/edmore" "$h/mlm"
git -C vendor/EDMORE archive 82263a15a1d7be477c970e7fa24680b154ec2aea vendor/emtwin vendor/talos-twin | tar -x -C "$h/edmore"
git -C vendor/MLM3_Challenges archive 7043f1dde98d5efa0c4d75bc4a541c51acc56750 mlm3 | tar -x -C "$h/mlm"
EDMORE="$h/edmore" MLM3_CHALLENGES="$h/mlm" .venv/bin/python scripts/check_c2_signal.py --record "$h/output"
```
