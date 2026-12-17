"""Run fixed Chrome transfer panels separately from the official challenge."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from autotem.evaluator import TRANSFER_QUERIES
from autotem.parallel import evaluate_parallel
from autotem.paths import EDMORE_DIR, MLM3_DIR, get_git_sha
from autotem.transfer_study import PANELS


def run_panel(panel: str, folder: Path, out: Path, workers: int) -> None:
    task, mode, seeds = PANELS[panel]
    path = folder / f"{task}.py"
    started = datetime.now(UTC).isoformat()
    revision = get_git_sha()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    elapsed = 0.0
    for specimen in TRANSFER_QUERIES:
        result = evaluate_parallel(
            path,
            seeds,
            [task],
            engine="chrome",
            mode=mode,
            specimen=specimen,
            workers=workers,
            split_name="val_seeds_subset",
        )
        elapsed += result["total_wall_seconds"]
        runs = result["tasks"][task]["runs"]
        if [r["seed"] for r in runs] != seeds:
            raise ValueError(f"Incomplete panel for {specimen}")
        for run in runs:
            if (
                run["source_sha256_12"] != digest[:12]
                or run["error"]
                or run["check_error"]
            ):
                raise ValueError(
                    f"Check source or trial error on {specimen}, seed {run['seed']}"
                )
            row = {
                k: run[k]
                for k in (
                    "seed",
                    "specimen",
                    "params",
                    "ok",
                    "seconds",
                    "check_details",
                )
            }
            row["frames"] = run["trace_summary"]["n_images"]
            if task == "raster_count":
                row["diagnostics"] = run["returned"].get("diagnostics", {})
            rows.append(row)
    record = {
        "panel": panel,
        "runner": revision,
        "started_at": started,
        "mode": mode,
        "engine": "chrome",
        "task": task,
        "grader": get_git_sha(MLM3_DIR),
        "twin": get_git_sha(EDMORE_DIR),
        "sha256": digest,
        "workers": workers,
        "total_wall_seconds": round(elapsed, 3),
        "runs": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{panel}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills", type=Path, default=Path("skills"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    for name in args.panels:
        run_panel(name, args.skills, args.out, args.workers)
