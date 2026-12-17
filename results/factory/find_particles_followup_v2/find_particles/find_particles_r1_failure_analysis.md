```json
{
  "root_cause": "The skill crashed with an uncaught non-_Incomplete exception about 0.2 s in, before any frame or optics write: the only 4 calls are the ExitStack restores (stage, magnification, intensity, defocus). The raise sits in unguarded API introspection before the first `mag.value` write, most likely `mag.available_values` in `pilot()` or the objective-aperture reads (`insertion_state`/`aperture`), so `run` returned nothing and found 0 of 209/437 particles.",
  "broken_assumption": "That optional instrument API beyond acquire/stage/`mag.value` is present and safe to probe, and that no detection may be reported until the whole pilot, two-axis calibration and closure chain succeeds; one failed attribute read therefore gives zero output.",
  "orthogonal_check": "Acquire a frame at the delivered state (20000x, existing intensity and defocus) first and confirm n_images >= 1 with a plausible particle count from pixel-size metadata. Then verify the stage-to-image mapping with one known stage move checked by image cross-correlation against the stage readout, and backtrack to readout-based coordinates if they disagree.",
  "repair_plan": [
    "1. Before any optics change or API probe, acquire one frame at the delivered magnification/intensity/defocus, run `_features`, and store provisional positions as stage readout plus pixel offset times metadata pixel size.",
    "2. Guard every optional probe (`mag.available_values`, aperture mechanisms, aperture trial) with try/except Exception, falling back to the current `mag.value` and no aperture; catch Exception (not only `_Incomplete`) around pilot/calibration/survey and record `repr(exc)` in diagnostics.",
    "3. Always return detections: if axis calibration or closure fails, merge the fields with axes from a single stage-move phase correlation (or identity with a sign test) instead of returning an empty list when `axes is None`.",
    "4. Delete the hard-coded Talos landmark `origin_gain` (818/1001, 2211/2608); anchor to the initial stage readout and use only gains measured in this session.",
    "5. Tile the 6 µm ROI by stage readout with 20-30% overlap and deduplicate in specimen coordinates; use feature registration to refine field centres, never to reject a field or gate output."
  ],
  "experience_note": "Image at the delivered optics before touching any optional API, and report detections from every usable frame; calibration refines coordinates but must never gate output."
}
```

Not checked: which attribute actually raised (no traceback in the telemetry and no file or shell access here), the twin's real API surface, and whether the intensity mapping `0.48 + spread` or the detection thresholds would fail once the crash is fixed.
