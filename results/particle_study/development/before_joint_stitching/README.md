# First powder comparison before the stitching correction

The [support study](support.json) used the preselected powder recipe. We measured the four combinations after selecting the code, without changing the skills in response. The random requests were identical. Both thicknesses had 233, 5 and 9 targets for localization and 34, 42 and 47 particles in the counting regions. One run per combination gives no estimate of the effect of camera noise. These are six repeated task and start combinations under two support conditions.

| Carbon | Procedure | F1 on seeds 51, 53, 54 | Localization passes | Counts on seeds 51, 53, 54 | Counting passes | Wall seconds |
|---|---|---|---:|---|---:|---:|
| 8 nm | Earlier | 0.254, 0.286, 0.533 | 0/3 | 145, 273, 216 | 0/3 | 55.4 |
| 8 nm | Revised | 0.822, 0.222, 0.429 | 1/3 | 24, 36, 29 | 1/3 | 65.1 |
| 40 nm | Earlier | 0.000, 0.000, 0.200 | 0/3 | 66, 169, 103 | 0/3 | 58.7 |
| 40 nm | Revised | 0.598, 0.000, 0.500 | 0/3 | 32, 38, 43 | 3/3 | 76.5 |

The revised counter passed four of six cases. Localization passed one. The round-particle query on thin carbon matched 166 of 233. On thick carbon it matched 101, yielding F1 of 0.5976, just below the cutoff. On the two rod queries the revised locator matched four of 14 targets on thin carbon and three of 14 on thick carbon. The strand correction deliberately accepts only compact shapes, so rod localization depends on the original segmentation. A future test could fit rods directly on the support network. These results offer little evidence of reliable localization on mixed specimens.

These [15 fields](count.json), [repeat](count_repeat.json), [three seeds](three.json) and [six seeds](six.json) used the previous counter in commit `536ba91`. We retained its two 9/15 transfer runs and the powder results for comparison. The [study](../../README.md) describes the corrected code.
