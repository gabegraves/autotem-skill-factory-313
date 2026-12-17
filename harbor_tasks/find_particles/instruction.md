# Challenge 3.13 Task: `find_particles`

Write a fast, reusable, **zero-LLM Python microscopy skill** for the TEM digital twin and save it to:

```text
/app/skills/find_particles.py
```

## Task Specification
- **Task name:** `find_particles`
- **Brief:** Task: find_particles. Given params size_nm=[min, max] and aspect=[min, max], locate all matching particles inside the 6x6 um square (+/-3 um in stage X and Y) around the starting stage position. Account for camera-to-stage rotation and stage motion errors. Return {'positions_nm': [[x_nm, y_nm], ...]}.
- **Score formula:** `success_rate / (1 + mean_seconds / 300.0)` over held-out unseen seeds.

## Required Module Structure
Your file `/app/skills/find_particles.py` MUST define:
```python
SKILL = {
    "name": "find_particles",
    "instrument": "TEM",
    "task": "find_particles",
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

2. **Dev-seed skill evaluator** — test `/app/skills/find_particles.py` across dev seeds in parallel:
   ```bash
   tem-dev-eval /app/skills/find_particles.py --seeds 1 2 --workers 2
   tem-dev-eval /app/skills/find_particles.py --workers 3
   ```

## Strict Compliance Rules
- Pure Python + standard scientific libraries (`numpy`, `scipy`, `scikit-image`, `PIL`).
- **NO** LLM calls, **NO** network/HTTP libraries, **NO** `subprocess` / `eval` / `exec`.
- **NO** accessing `.service`, `twin.*`, or hidden simulator internals (blocked at AST check and runtime proxy).
- Your final skill at `/app/skills/find_particles.py` will be graded in a separate verifier container on **unseen held-out validation seeds** you cannot access during development. Aim for clean physics-based robustness and fast execution across all 6 dev seeds before finishing.
