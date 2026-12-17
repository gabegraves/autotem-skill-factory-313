# Challenge 3.13 Task: `raster_count`

Write a fast, reusable, **zero-LLM Python microscopy skill** for the TEM digital twin and save it to:

```text
/app/skills/raster_count.py
```

## Task Specification
- **Task name:** `raster_count`
- **Brief:** Task: raster_count. Given params region_nm=[x0, y0, x1, y1] (~2x2 um in stage nm), tile the region with overlapping images, suppress carbon-support edges, deduplicate particles across tile borders, and return {'count': int} within <=15% of the true count.
- **Score formula:** `success_rate / (1 + mean_seconds / 300.0)` over held-out unseen seeds.

## Required Module Structure
Your file `/app/skills/raster_count.py` MUST define:
```python
SKILL = {
    "name": "raster_count",
    "instrument": "TEM",
    "task": "raster_count",
    "description": "...",
    "parameters": {},
}

def run(microscope, **params) -> dict:
    ...
```

## Available Interactive Tools (Dev Seeds Only)
Read `/app/autoscript_contract.md` first for the exact AutoScript TEM API reference.

You have two local CLI tools connected to an isolated dev-twin sidecar (dev seeds `[1, 2, 4, 12, 20, 26]` only):

1. **Interactive microscope probe** — run exploratory Python scripts against a live dev-seed twin behind the safety proxy to measure focus curves, tilt image shifts, beam behavior, or save diagnostic PNGs to `/app/debug`:
   ```bash
   tem-dev-probe /app/probe.py --seed 1 --out-dir /app/debug
   ```
   Your probe script defines `def probe(microscope, out_dir, params=None): ...` (2-arg `probe(microscope, out_dir)` also works; `params` receives task parameters such as `size_nm`/`aspect` or `region_nm`) and prints/returns diagnostics. Save images using string paths such as `Image.fromarray(...).save(f"{out_dir}/fig.png")` or `plt.savefig(f"{out_dir}/fig.png")` (`os`, `pathlib`, and `open` are disallowed by compliance).

2. **Dev-seed skill evaluator** — test `/app/skills/raster_count.py` across dev seeds in parallel:
   ```bash
   tem-dev-eval /app/skills/raster_count.py --seeds 1 2 --workers 2
   tem-dev-eval /app/skills/raster_count.py --workers 3
   ```

## Strict Compliance Rules
- Pure Python + standard scientific libraries (`numpy`, `scipy`, `scikit-image`, `PIL`).
- **NO** LLM calls, **NO** network/HTTP libraries, **NO** `subprocess` / `eval` / `exec`.
- **NO** accessing `.service`, `twin.*`, or hidden simulator internals (blocked at AST check and runtime proxy).
- Your final skill at `/app/skills/raster_count.py` will be graded in a separate verifier container on **unseen held-out validation seeds** you cannot access during development. Aim for clean physics-based robustness and fast execution across all 6 dev seeds before finishing.
