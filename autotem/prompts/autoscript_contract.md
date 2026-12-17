# Public AutoScript TEM Skill Contract (Challenge 3.13)

Write a single self-contained Python module defining:

```python
SKILL = {
    "name": "<task_name>",
    "task": "<task_name>",
    "instrument": "TEM",
    "description": "<concise physical summary>",
    "parameters": {},
}

def run(microscope, **params) -> dict:
    ...
```

## Hard Compliance Rules (Verified Automatically)
- Use ONLY `microscope` (a connected Thermo Fisher `TemMicroscopeClient`) plus standard library math/typing and `numpy`, `scipy`, `scikit-image` (`cv2` optional).
- **Forbidden:** any LLM calls, network imports/requests, filesystem/subprocess access, or simulator-only `twin.*` / `microscope.service` calls.

## Verified Public AutoScript API & Units
- **Camera acquisition:**
  ```python
  from autoscript_tem_microscope_client.enumerations import CameraType
  img = microscope.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure_s)
  arr = img.data.astype(np.float64)  # may be uint32; always cast before math
  px_nm = img.metadata.binary_result.pixel_size.x * 1e9  # pixel_size.x is metres/pixel
  ```
  Minimum effective frame size on BM-Ceta is `512` (`512x512`); exposure accepts `0.001..10.0` s.
- **Magnification:**
  ```python
  mags = list(microscope.optics.magnification.available_values)
  microscope.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / target_mag)))
  ```
- **Focus & Illumination:**
  - `microscope.optics.focusing.tem.defocus` (read/write, **metres**; e.g., `100e-9` = 100 nm)
  - `microscope.optics.intensity` (read/write, normalized C2 intensity in `[0.0, 1.0]`)
  - `microscope.optics.deflectors.beam_shift` (read/write, `Point(x_m, y_m)` in **metres**)
  - `microscope.optics.aperture_mechanisms.C2.position` (read/write, `Point(x_m, y_m)` in **metres**)
- **Stage (Single-Tilt Holder):**
  ```python
  from autoscript_tem_microscope_client.structures import StagePosition, Point
  p = microscope.specimen.stage.position  # p.x, p.y, p.z in metres; p.a in radians
  microscope.specimen.stage.absolute_move(StagePosition(x=..., y=..., z=..., a=...))
  microscope.specimen.stage.relative_move(StagePosition(z=dz_m))
  ```
  Unspecified axes remain unchanged. **Alpha (`a`) only** — beta (`b`) is unavailable on this single-tilt holder (`p.b` is `None`; setting `b` raises an error). Restore tilt to `a=0.0` when finished.

## Important Physical Realities to Measure Empirically
- Do **not** assume camera pixel axes align with stage X/Y axes (TEM image rotation varies with magnification); calibrate image-to-stage mapping empirically if needed.
- Expect specimen drift, lens/aperture hysteresis, stage backlash, and stage scale error.
- Leave the microscope in a clean imaging state (e.g., restored tilt and non-destructive illumination) and optimize total wall time (`score = success_rate / (1 + mean_seconds / 300)`).
- Return a JSON-serializable dict matching the task output schema, and include an optional `"reliable": bool` / `"diagnostics": dict` summary when uncertainty or ambiguity is detected.

## Task Specifications & Return Schemas
Note: For the three alignment tasks (`tem_autofocus`, `eucentric_height`, `center_c2_aperture`), the official upstream grader measures the **physical microscope state**; the return dicts below are our local reporting conventions. For `find_particles` and `raster_count`, the grader reads your return dict directly.
1. **`tem_autofocus`** (`params={}`): Bring the objective lens to focus (`|defocus| < 50 nm`). Return `{"defocus_m": float}`.
2. **`eucentric_height`** (`params={}`): Set stage Z to eucentric height (`|error| < 0.5 um`). Return `{"stage_z_m": float}`.
3. **`center_c2_aperture`** (`params={}`): Center the C2 condenser aperture (`misalignment < 0.01`). Return `{"c2_position_m": [float, float]}`.
4. **`find_particles`** (`params={"size_nm": [lo, hi], "aspect": [lo, hi]}`): Find all matching particles in the `6 x 6 um` (`±3 um`) region around the initial stage position. Return `{"positions_nm": [[x_nm, y_nm], ...]}` (a predicted center matches a true particle within `0.5 * equivalent_diameter_nm + 5 nm`; requires `F1 >= 0.6`).
5. **`raster_count`** (`params={"region_nm": [x0, y0, x1, y1]}`): Tile the `~2 x 2 um` region, stitch/deduplicate, and count particles. Return `{"count": int}` (`|count - true| / max(true, 1) <= 0.15`).
