"""Export canonical Harbor 0.28.0 (schema_version = 1.4) tasks for Challenge 3.13.

Each exported task under `harbor_tasks/<task>/` has:
  - task.toml                        (separate verifier container, non-root agent, /app/skills artifact)
  - instruction.md                   (clean problem spec + interactive dev-twin tools, zero secrets)
  - environment/docker-compose.yaml  (internal-only network between non-root `main` and private `twin`)
  - tests/docker-compose.yaml        (isolated `network_mode: none` verifier container)
  - tests/test.sh                    (runs autotem.harbor_grade on held-out val_seeds)
  - solution/solve.sh                (copies pre-existing baseline control only; zero competition code)
"""
from __future__ import annotations

import argparse
import shutil
import stat
from pathlib import Path

from .paths import REPO_ROOT, load_verified_splits
from .prompts.templates import TASK_BRIEFS

AGENT_IMAGE = "autotem-harbor-agent:latest"
TWIN_IMAGE = "autotem-harbor-twin:latest"
VERIFIER_IMAGE = "autotem-harbor-verifier:latest"

# Pre-existing upstream/vendor control baselines ONLY (zero competition code pre-launch).
PRELAUNCH_CONTROLS: dict[str, str] = {
    "tem_autofocus": "control_example_autofocus.py",
    "eucentric_height": "control_vendor_stage_z.py",
    "center_c2_aperture": "control_vendor_c2.py",
}


def _render_instruction(task: str, dev_seeds: list[int]) -> str:
    brief = TASK_BRIEFS[task]
    return f"""# Challenge 3.13 Task: `{task}`

Write a fast, reusable, **zero-LLM Python microscopy skill** for the TEM digital twin and save it to:

```text
/app/skills/{task}.py
```

## Task Specification
- **Task name:** `{task}`
- **Brief:** {brief}
- **Score formula:** `success_rate / (1 + mean_seconds / 300.0)` over held-out unseen seeds.

## Required Module Structure
Your file `/app/skills/{task}.py` MUST define:
```python
SKILL = {{
    "name": "{task}",
    "instrument": "TEM",
    "task": "{task}",
    "description": "...",
    "parameters": {{}},
}}

def run(microscope, **params) -> dict:
    ...
```

## Available Interactive Tools (Dev Seeds Only)
Read `/app/autoscript_contract.md` first for the exact AutoScript TEM API reference.

You have two local CLI tools connected to an isolated dev-twin sidecar (dev seeds `{dev_seeds}` only):

1. **Interactive microscope probe** — run exploratory Python scripts against a live dev-seed twin behind the safety proxy to measure focus curves, tilt image shifts, beam behavior, or save diagnostic PNGs to `/app/debug`:
   ```bash
   tem-dev-probe /app/probe.py --seed 1 --out-dir /app/debug
   ```
   Your probe script defines `def probe(microscope, out_dir, params=None): ...` (2-arg `probe(microscope, out_dir)` also works; `params` receives task parameters such as `size_nm`/`aspect` or `region_nm`) and prints/returns diagnostics. Save images using string paths such as `Image.fromarray(...).save(f"{{out_dir}}/fig.png")` or `plt.savefig(f"{{out_dir}}/fig.png")` (`os`, `pathlib`, and `open` are disallowed by compliance).

2. **Dev-seed skill evaluator** — test `/app/skills/{task}.py` across dev seeds in parallel:
   ```bash
   tem-dev-eval /app/skills/{task}.py --seeds 1 2 --workers 2
   tem-dev-eval /app/skills/{task}.py --workers 3
   ```

## Strict Compliance Rules
- Pure Python + standard scientific libraries (`numpy`, `scipy`, `scikit-image`, `PIL`).
- **NO** LLM calls, **NO** network/HTTP libraries, **NO** `subprocess` / `eval` / `exec`.
- **NO** accessing `.service`, `twin.*`, or hidden simulator internals (blocked at AST check and runtime proxy).
- Your final skill at `/app/skills/{task}.py` will be graded in a separate verifier container on **unseen held-out validation seeds** you cannot access during development. Aim for clean physics-based robustness and fast execution across all 6 dev seeds before finishing.
"""


def _render_task_toml(task: str, *, agent_timeout_sec: float = 900.0, verifier_timeout_sec: float = 600.0) -> str:
    brief = TASK_BRIEFS[task].replace('"', "'")
    return f'''schema_version = "1.4"
artifacts = ["/app/skills"]

[task]
name = "autotem/{task.replace("_", "-")}"
version = "0.1.0"
description = "MLM3 Challenge 3.13 autonomous TEM skill synthesis: {brief}"
keywords = ["microscopy", "tem", "edmore", "skill-factory", "{task}"]

[[task.authors]]
name = "AutoTEM Team"
email = "gabegraves@users.noreply.github.com"

[metadata]
challenge = "MLM3-3.13"
official_task = "{task}"
dev_split = "dev_seeds"
verifier_split = "val_seeds"

[agent]
timeout_sec = {agent_timeout_sec:.1f}
user = "agent"

[environment]
docker_image = "{AGENT_IMAGE}"
build_timeout_sec = 600.0
cpus = 4
memory_mb = 4096
os = "linux"
workdir = "/app"
mcp_servers = []

[environment.env]
AUTOTEM_TASK = "{task}"

[verifier]
timeout_sec = {verifier_timeout_sec:.1f}
environment_mode = "separate"
network_mode = "no-network"
collect = []

[verifier.env]
AUTOTEM_VERIFIER_SPLIT = "val_seeds"
AUTOTEM_VERIFIER_ENGINE = "python"
AUTOTEM_VERIFIER_WORKERS = "3"

[verifier.environment]
network_mode = "no-network"
build_timeout_sec = 600.0
cpus = 4
memory_mb = 24576
os = "linux"
workdir = "/app"
mcp_servers = []

[solution.env]
'''


def _render_agent_compose(task: str, dev_seeds: list[int]) -> str:
    seed_lines = "\n".join(f'      - "{s}"' for s in dev_seeds)
    return f'''services:
  twin:
    image: {TWIN_IMAGE}
    user: "1001:1001"
    command:
      - /opt/autotem/.venv/bin/python
      - -m
      - autotem.harbor_dev_server
      - --host
      - 0.0.0.0
      - --port
      - "8090"
      - --task
      - {task}
      - --engine
      - python
      - --max-workers
      - "3"
      - --dev-seeds
{seed_lines}
    networks:
      - tem_internal
    healthcheck:
      test: ["CMD", "/opt/autotem/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health')"]
      interval: 2s
      timeout: 3s
      retries: 20
      start_period: 2s
    cap_drop:
      - ALL
    security_opt:
      - "no-new-privileges:true"
    pids_limit: 512
    ipc: private

  main:
    image: {AGENT_IMAGE}
    command: ["sleep", "infinity"]
    depends_on:
      twin:
        condition: service_healthy
    networks:
      - tem_internal
    environment:
      - AUTOTEM_DEV_SERVER=http://twin:8090
      - AUTOTEM_TASK={task}
    cap_drop:
      - ALL
    security_opt:
      - "no-new-privileges:true"
    pids_limit: 256
    ipc: private

networks:
  tem_internal:
    internal: true
'''


def _render_verifier_compose() -> str:
    return '''services:
  main:
    network_mode: none
    security_opt:
      - "no-new-privileges:true"
    pids_limit: 512
    ipc: private
'''


def _render_verifier_dockerfile() -> str:
    return f'''FROM {VERIFIER_IMAGE}

COPY test.sh /tests/test.sh
RUN chmod +x /tests/test.sh
'''


def _render_test_sh(task: str) -> str:
    return f'''#!/usr/bin/env bash
set -euo pipefail

/opt/autotem/.venv/bin/python -m autotem.harbor_grade \\
  --task "{task}" \\
  --skill-path "/app/skills/{task}.py" \\
  --split "${{AUTOTEM_VERIFIER_SPLIT:-val_seeds}}" \\
  --engine "${{AUTOTEM_VERIFIER_ENGINE:-python}}" \\
  --workers "${{AUTOTEM_VERIFIER_WORKERS:-3}}" \\
  --out-dir "/logs/verifier"
'''


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def export_harbor_tasks(out_dir: Path) -> list[Path]:
    splits = load_verified_splits()
    dev_seeds = [int(s) for s in splits["splits"]["dev_seeds"]]
    tasks: list[str] = list(splits["official_tasks"])
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []

    for task in tasks:
        tdir = out_dir / task
        if tdir.exists():
            shutil.rmtree(tdir)
        (tdir / "environment").mkdir(parents=True, exist_ok=True)
        (tdir / "tests").mkdir(parents=True, exist_ok=True)
        (tdir / "solution").mkdir(parents=True, exist_ok=True)

        (tdir / "task.toml").write_text(_render_task_toml(task), encoding="utf-8")
        (tdir / "instruction.md").write_text(_render_instruction(task, dev_seeds), encoding="utf-8")
        (tdir / "environment" / "docker-compose.yaml").write_text(
            _render_agent_compose(task, dev_seeds), encoding="utf-8"
        )
        (tdir / "tests" / "docker-compose.yaml").write_text(
            _render_verifier_compose(), encoding="utf-8"
        )
        (tdir / "tests" / "Dockerfile").write_text(
            _render_verifier_dockerfile(), encoding="utf-8"
        )
        _write_executable(tdir / "tests" / "test.sh", _render_test_sh(task))

        ctrl_name = PRELAUNCH_CONTROLS.get(task)
        if ctrl_name:
            ctrl_src = REPO_ROOT / "autotem" / "controls" / ctrl_name
            shutil.copy2(ctrl_src, tdir / "solution" / f"{task}.py")
            solve_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "mkdir -p /app/skills\n"
                f"cp /solution/{task}.py /app/skills/{task}.py\n"
            )
        else:
            # Pre-launch placeholder only; zero competition skill code before launch.
            solve_sh = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "mkdir -p /app/skills\n"
                f"echo 'No pre-launch baseline skill exists for {task} (competition skills start at launch).'\n"
            )
        _write_executable(tdir / "solution" / "solve.sh", solve_sh)
        exported.append(tdir)

    # Write dataset.toml referencing all 5 tasks cleanly
    ds_lines = [
        'schema_version = "1.0"',
        "",
        "[dataset]",
        'name = "autotem-mlm3-challenge-313"',
        'version = "0.1.0"',
        'description = "MLM3 Challenge 3.13 — AI Skill Factory for Autonomous Microscopy (EDMORE TEM Twin)"',
        "",
    ]
    for task in tasks:
        ds_lines.extend([
            "[[tasks]]",
            f'path = "{task}"',
            "",
        ])
    (out_dir / "dataset.toml").write_text("\n".join(ds_lines), encoding="utf-8")
    return exported


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export all 5 Challenge 3.13 Harbor tasks.")
    ap.add_argument("--out", default=str(REPO_ROOT / "harbor_tasks"))
    args = ap.parse_args(argv)
    paths = export_harbor_tasks(Path(args.out))
    print(f"Exported {len(paths)} Harbor tasks to {args.out}:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
