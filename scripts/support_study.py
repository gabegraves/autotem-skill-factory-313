"""Change carbon thickness while keeping a synthetic powder recipe fixed."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from autotem.parallel import evaluate_parallel
from autotem.paths import EDMORE_DIR, MLM3_DIR, REPO_ROOT, get_git_sha

STUDY = REPO_ROOT / "results/particle_study"
TASKS = ["find_particles", "raster_count"]
SEEDS = [51, 53, 54]


def run(out: Path, workers: int, current_skills: Path = REPO_ROOT / "skills"):
    recipe = json.loads((STUDY / "powder.json").read_text())
    data = {
        "started_at": datetime.now(UTC).isoformat(),
        "runner": get_git_sha(),
        "grader": get_git_sha(MLM3_DIR),
        "twin": get_git_sha(EDMORE_DIR),
        "recipe": recipe,
        "engine": "chrome",
        "batches": [],
    }
    for thickness in (8, 40):
        support = dict(recipe["support"], thickness_nm=thickness)
        specimen = json.dumps(dict(recipe, support=support), separators=(",", ":"))
        for version, directory in [
            ("baseline", STUDY / "baseline/skills"),
            ("current", current_skills),
        ]:
            report = evaluate_parallel(
                directory,
                SEEDS,
                TASKS,
                engine="chrome",
                mode="transfer",
                specimen=specimen,
                workers=workers,
                split_name="val_seeds_subset",
            )
            batch = {
                "version": version,
                "thickness_nm": thickness,
                "wall_seconds": report["total_wall_seconds"],
                "runs": [],
            }
            for task in TASKS:
                digest = hashlib.sha256(
                    (directory / f"{task}.py").read_bytes()
                ).hexdigest()
                for r in report["tasks"][task]["runs"]:
                    if (
                        r["source_sha256_12"] != digest[:12]
                        or r["error"]
                        or r["check_error"]
                    ):
                        raise ValueError(f"Invalid run on {task}, {r['seed']}")
                    metrics = dict(r["check_details"])
                    metrics.pop("specimen")
                    row = {k: r[k] for k in ("seed", "params", "ok", "seconds")}
                    batch["runs"].append(
                        dict(row, task=task, sha256=digest, check_details=metrics)
                    )
            data["batches"].append(batch)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--current-skills", type=Path, default=REPO_ROOT / "skills")
    args = parser.parse_args()
    run(args.out, args.workers, args.current_skills)
