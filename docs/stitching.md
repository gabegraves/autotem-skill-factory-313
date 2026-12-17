# Counting a region once

The [challenge](https://github.com/christophys/MLM3_Challenges/blob/22869598d4662abd09d95ef509d1f6e68bbcf054/skill_factory/README.md) asks for an image mosaic and a particle count in a 2 µm square. The reference frame is the microscope's starting view. The stage readout alone cannot locate the square accurately after a move.

![Two registered fields, their overlap, and a magnified view of the requested area](figures/registered_raster.png)

## What merging changed

**Measured on the Chrome twin, development seed 1.** We saved the [two raw detector arrays](../results/particle_study/current/capture/raster_count/tiles.npz) and the [acquisition record](../results/particle_study/current/capture/raster_count/record.json). Clipping the detections to the square in each field and adding the counts gave 410. Merging repeated detections first gave 225. The reference was 222.

The working list includes detections up to three pixels outside the boundary. This lets a pair straddle the edge. From 419 candidates, the skill merged 188 pairs and excluded six remaining centers outside the square. The 410 comparison clips before matching, so it has a different starting count.

After [installation](../README.md#reproduce-the-results), reproduce the count and the figure from the saved detector data without a model or running simulator.

```bash
.venv/bin/python scripts/plot_registration.py
```

The saved images demonstrate how overlap affects one count. To record new images and commands for all three examples, run `.venv/bin/python scripts/capture_demo.py`. It writes to `results/tmp/capture/`. Repeat captures have camera noise.

## How the skill works

1. **Stay at one magnification.** Hold the 20,000× starting magnification and camera readout constant. Use relative underfocus to give the particle rims contrast. The skill requests 1,024 × 1,024 frames and bins them to 512 × 512 in memory for registration.
2. **Measure the stage.** Move along X and Y separately. Estimate each image translation with a zero-padded Fourier correlation of bandpass-filtered frames. Refine the peak location using neighboring samples. The lengths of the measured displacements give the two stage gains. A singular value decomposition fits the closest orthogonal camera-to-stage map, allowing a reflection.
3. **Maintain overlap.** Take intermediate images when needed. Move toward the nearer side of the box first. Each new frame updates the position by its measured translation. A weak peak or inconsistent axes stops the procedure. A 51 × 51 grid estimates whether valid pixels cover the region. The returned reliability flag requires at least 98% coverage.
4. **Stitch coordinates on the standard gold specimen.** Detect particles at several scales in each final field. Fit the local peak between adjacent samples before returning to full-resolution coordinates. Transform their centers into the common frame, associate the nearest peaks across fields within three pixels and average each pair. Retain distinct peaks from the same field. Count merged centers inside the requested rectangle. The figure shows the corresponding pixel mosaic for inspection. The skill counts features, so blending display intensities cannot change its count.
5. **Restore settings.** Restore the commanded stage position, focus and intensity even if processing fails. Backlash limits the physical accuracy of a return move.

## When one object has many peaks

A round particle often produces one compact peak. A long needle can produce dozens. A bend in the support film can look like a particle. Counting every peak with the same detector can therefore overcount even if the fields line up.

The skill measures the direction and continuity of features in the camera image. A regularized inverse Laplacian highlights broad structure in a single underfocused image. We use its contrast to choose a detector. It is a heuristic and cannot measure physical phase or thickness from a single image.

- For a field of compact particles, retain the multiscale peak detector and three-pixel matching radius described above.
- For long straight features, trace each feature to its ends and join nearly collinear pieces in specimen coordinates. Count the midpoint of the combined length once.
- For a connected web, estimate the signal along curved paths in four directions. Keep localized excess contrast with gradients in two directions. Combine corners of the same large feature before matching across views.

No specimen name enters the decision. The two views can select different detectors. We merge line segments and compact peaks in the same coordinate system. A peak on the measured length of a rod, within its width and the registration tolerance, can mark its tip. We count that peak and the rod once. We retain peaks away from the rod.

In an earlier version, one rod in either view suppressed all compact peaks in both. A [regression test](../tests/test_particle_transfer_count.py) puts a rod outside the box in one field and two peaks inside it in the other. The earlier counter returned zero. The revised counter returns two. Moving the rod across one of those peaks still gives two, one rod and one distinct particle. The procedure can still miss a compact object next to a rod or join short gaps between nearly collinear rods. Each field independently chooses one detection method. See [the transfer measurements](../results/particle_study/).

## Development record

The [per-seed ledger](../results/checked_2286959/stitch_development.json) records all benchmarked revisions on development cases. Times below are measured simulator seconds per trial, including failed attempts. The separate development sessions used Gemini 4 Neon and GPT-6.3 Astra. Their model calls, tokens and exploratory probe time were unmetered. Each numbered design below came after the original factory run.

| Design | Passed | Mean seconds | What we learned |
|---|---:|---:|---|
| [Earlier area estimate](../results/checked_2286959/area_baseline.py) | 6/6 | 5.54 | Fast, but it assumed representative density and did not merge overlaps. |
| 1. Switch magnification | 2/6 | 13.33 | Adjacent tiles could align even when the mosaic was misplaced relative to the first view. |
| 2. Adjust stage movements | 2/6 | 14.42 | Coverage remained incomplete. One gap-filling move matched a false correlation peak. |
| 3. Hold magnification fixed | 6/6 | 16.33 | Passed both preliminary cases and then all six, with up to 2.70% error. |
| 4. Use lower-resolution positioning images | 3/6 | 7.45 | Three runs lost the correlation peak when changing readout. |
| 5. Hold both settings fixed | 6/6 | 12.55 | Two full-resolution counting fields. Worst error 1.77%. |
| First replay with diagnostics | 6/6 | 13.04 | All six covered every sampled grid point. Worst error 1.77%. |
| 6. Refine coarse peaks before matching | 6/6 | 13.41 | All sampled points covered. Worst error 2.25%. |

**Why subpixel refinement matters.** Large detections can come from coarse image grids. Quantization alone can separate two observations of the same particle by more than the three-pixel matching radius. In a [controlled test](../tests/test_raster_stitch.py) with 49 synthetic particles, the integer detector counted 49, 65, 68 and 67 as the blur scale increased. A local parabolic fit returned 49 in each case. The match radius did not change. In the earlier six-seed [organizer replay](../results/checked_2286959/upstream_val6.json), the largest count error was 0.93% against a 15% limit. This result applies to the controlled test. Transfer to irregular shapes remains difficult.

**Limits.** The earlier estimator already passed these six cases. We chose the slower procedure because it measures the requested region directly and exposes gaps and overlap. There is no evidence of a higher pass rate from these six cases. Sparse targets, particles closer than the matching radius, weak texture and large optical offsets can all cause errors. We assume a negligible translation from the initial focus step. The [separate specimen checks](../results/particle_study/) measure some of those limits.
