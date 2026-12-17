"""Run either prespecified mixed-powder comparison on the Chrome twin."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from autotem.parallel import evaluate_parallel
from autotem.paths import EDMORE_DIR, MLM3_DIR, REPO_ROOT, get_git_sha
from autotem.transfer_study import PANELS, check_measurement

STUDY = REPO_ROOT / "results/mixture_study"
TASK, MODE, STARTS = PANELS["random"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(recipe, out, workers, locators, recipes):
    """Alternate run order in the second repeat. Start a new twin for each reading."""
    result = {
        "started_at": datetime.now(UTC).isoformat(),
        "runner": get_git_sha(),
        "grader": get_git_sha(MLM3_DIR),
        "twin": get_git_sha(EDMORE_DIR),
        "engine": "chrome",
        "recipe": recipe,
        "recipes_sha256": digest(recipes),
        "sources": {v: digest(p) for v, p in locators.items()},
        "runs": [],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep prior comparisons (including partial runs) intact.
    with out.open("x") as fp:
        json.dump(result, fp, indent=2)
    for repeat in (1, 2):
        order = list(locators) if repeat == 1 else list(reversed(locators))
        for thickness in (8, 40):
            support = dict(recipe["support"], thickness_nm=thickness)
            specimen = json.dumps(dict(recipe, support=support), separators=(",", ":"))
            for version in order:
                path = locators[version]
                report = evaluate_parallel(
                    path, STARTS, [TASK], mode=MODE, specimen=specimen,
                    workers=workers, engine="chrome", fresh_twin_per_trial=True,
                    load_splits_metadata=False, split_name="val_seeds_subset",
                )
                rows = report["tasks"][TASK]["runs"]
                for row in rows:
                    details = dict(row["check_details"])
                    details.pop("specimen", None)
                    result["runs"].append({
                        "version": version,
                        "repeat": repeat,
                        "thickness_nm": thickness,
                        "seed": row["seed"],
                        "params": row["params"],
                        "ok": row["ok"],
                        "seconds": row["seconds"],
                        "frames": row["trace_summary"]["n_images"],
                        "source_sha256_12": row["source_sha256_12"],
                        "check_details": details,
                        "error": row["error"] or row["check_error"],
                    })
                out.write_text(json.dumps(result, indent=2) + "\n")
                if [r["seed"] for r in rows] != STARTS:
                    raise ValueError(f"Missing field in {out}")
                for row in rows:
                    if (row["source_sha256_12"] != result["sources"][version][:12]
                            or row["error"] or row["check_error"]):
                        raise ValueError(f"Inspect {out}, {version} seed {row['seed']}")
                    check_measurement(TASK, row, "powder")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--study", choices=("outlines", "alignment"), default="outlines")
    parser.add_argument("--layout", type=int, help="Run one layout from the selected study")
    args = parser.parse_args()
    aligned = args.study == "alignment"
    recipes = (STUDY / "alignment" if aligned else STUDY) / "recipes.json"
    layouts = json.loads(recipes.read_text())
    locators = {
        "previous": STUDY / "previous/find_particles.py",
        "revised": (REPO_ROOT / "skills" if aligned else STUDY / "revised") / "find_particles.py",
    }
    if args.layout is not None and args.layout not in {r["seed"] for r in layouts}:
        parser.error("Layout is outside the selected experiment.")
    for layout in layouts:
        if args.layout is None or layout["seed"] == args.layout:
            run(layout, args.out / f"layout_{layout['seed']}.json", args.workers, locators, recipes)
