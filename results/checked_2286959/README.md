# How to check the measurements

This directory preserves the Chrome measurements before the [particle transfer study](../particle_study/). The baseline particle code is [archived here](../particle_study/baseline/skills/). The aperture control remains current. The organizer replay uses [MLM3_Challenges 2286959](https://github.com/christophys/MLM3_Challenges/tree/22869598d4662abd09d95ef509d1f6e68bbcf054) and [EDMORE aaf8d5f](https://github.com/ben-mengz/EDMORE/tree/aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae). The earlier twin ignored a request to clear the stage-calibration offset. The paired runs now agree on the number of reference particles at each shared validation seed.

| Record | Meaning |
|---|---|
| [Three seeds](upstream_val3.json) and [six seeds](upstream_val6.json) | The [replay script](../../scripts/replay_organizer.py) runs the original `mlm3.skills.evaluate` on the five files. Each replay uses one new Chrome twin. The organizer function loads the files itself, calls the skill, measures time to tenths of a second, and checks its return value. |
| [Development](isolated_dev_seeds.json) and [validation](isolated_val_seeds.json) | One fresh simulator per task and seed. Our proxy logs image calls and setting changes. Its instrumentation affects timing. The per-task scores use the organizer rounding convention. |
| [C2 control](vendor_c2.json) and [paired skill](matched_c2.json) | Two independent runs on the same six development seeds. All six initial aperture errors match. The skill table is extracted from the full earlier replay before the counter was changed. The aperture code is unchanged. |
| [Area estimator](area_baseline.py) and [original replay](area_baseline_val6.json) | Reproduction of the earlier estimator on the corrected simulator and grader. The other four skill hashes match the pre-transfer set. |
| [Stitching experiments](stitch_development.json) | Per-attempt outcomes including unsuccessful designs. Camera noise, concurrent work and the extra diagnostic fields affect repeat runs. |
| [Video and registration captures](capture/) | Each task runs on a new simulator, starting at development seed 1. Captures record a different repetition from the score tables. The raw counting images are in `raster_count/tiles.npz`. Frames in the video have display contrast adjustments and central crops. |
| [Specimen transfer](transfer/) | Three previously used validation seeds per specimen. The specimen changes, and the test uses the starting image's coordinate offset. The results do not enter the five-task score. |

The registered counter first passed all six development checks at `be28053`. After [the first replays](before_refinement.json), review prompted a synthetic test of wider particles. We refined the detector’s peak coordinates, bounded diagonal moves and estimated the background from the illuminated portion of the image. The updated skill ran from a fresh Git clone at `c1aca82`. Both the measurement harness and the unmodified upstream evaluator passed all 30 cases. The full suite of 66 selected tests also passed in the new clone. The sealed split test was excluded. A separate set of localization transfer runs used the same unchanged localization source in an earlier clean install from a source archive. Those runs inherited the parent checkout’s revision in their metadata. Use each trial’s `source_sha256_12` and the full `sha256` table in the organizer replay to check the executed files.

## Reproduce the controls

After [setup](../../README.md#reproduce-the-results), run these commands from the repository root. They create temporary results only.

```bash
.venv/bin/python -m autotem.parallel --engine chrome --workers 3 --split dev_seeds \
  --tasks center_c2_aperture --skills autotem/controls/control_vendor_c2.py \
  --out results/tmp/vendor.json
.venv/bin/python -m autotem.parallel --engine chrome --workers 3 --split dev_seeds \
  --tasks center_c2_aperture --skills skills/ --out results/tmp/paired_c2.json
for task in raster_count find_particles; do
  for sample in FeOx_core_shell MgO_cubes_on_lacey MgO_small_cubes needles_on_holey Ag_nanoprisms; do
    .venv/bin/python -m autotem.parallel --engine chrome --workers 3 --mode transfer \
      --tasks "$task" --seeds 51 53 54 --skills results/particle_study/baseline/skills/ --specimen "$sample" \
      --out "results/tmp/${task}_${sample}.json"
  done
done
```

To run the area estimator under the same upstream evaluator, first restore the [archived locator](../particle_study/baseline/skills/find_particles.py) in a separate copy of the repository. Copy [the old implementation](area_baseline.py) to `skills/raster_count.py` and run the six-seed command. Verify all five hashes against [its saved run](area_baseline_val6.json).
