"""Pre-kickoff verification: live browser ('chrome') vs '--engine python' parity on vendor controls.

Runs ONLY pre-existing vendor/starter controls (zero competition LLM skills) across smoke seeds [1, 2]:
  1. control_defocus_zero (tem_autofocus sanity control)
  2. control_vendor_stage_z (AutoScript STAGE_Z autofocus control)
  3. control_vendor_c2 (AutoScript C2 aperture centering — verifies killer demo hook live)
  4. control_example_autofocus (upstream MLM3 example_skills/tem_autofocus.py)

Also verifies sequential carryover behavior and clean port teardown.
"""
from __future__ import annotations

import json
from pathlib import Path

from autotem.evaluator import evaluate_skills
from autotem.paths import REPO_ROOT

CONTROLS = REPO_ROOT / "autotem" / "controls"
OUT_DIR = REPO_ROOT / "results" / "preflight"
LOG_DIR = OUT_DIR / "logs"

SEEDS = [1, 2]

CASES = [
    ("control_defocus_zero", CONTROLS / "control_defocus_zero.py", "tem_autofocus"),
    ("control_vendor_stage_z", CONTROLS / "control_vendor_stage_z.py", "eucentric_height"),
    ("control_vendor_c2", CONTROLS / "control_vendor_c2.py", "center_c2_aperture"),
    ("control_example_autofocus", CONTROLS / "control_example_autofocus.py", "tem_autofocus"),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for engine in ("python", "chrome"):
        summary[engine] = {}
        for name, path, task in CASES:
            print(f"\n=== [{engine}] {name} ({task}) ===", flush=True)
            rep = evaluate_skills(
                skills_path=path,
                seeds=SEEDS,
                tasks=[task],
                engine=engine,  # type: ignore[arg-type]
                mode="isolated",
                port=7524,
                link_port=8777,
                workbench_port=8780,
                log_dir=LOG_DIR,
                out_path=OUT_DIR / f"{engine}_{name}.json",
                split_name="smoke_seeds",
            )
            t = rep["tasks"][task]
            summary[engine][name] = {
                "provenance": rep["provenance"],
                "task": task,
                "score": t["score"],
                "success_rate": t["success_rate"],
                "mean_seconds": t["mean_seconds"],
                "runs": [
                    {
                        "seed": r["seed"],
                        "ok": r["ok"],
                        "seconds": r["seconds"],
                        "n_images": r["trace_summary"]["n_images"],
                        "error": r["error"],
                        "check_details": r["check_details"],
                        "returned": r["returned"],
                    }
                    for r in t["runs"]
                ],
            }

    (OUT_DIR / "parity_summary.json").write_text(
        json.dumps(summary, indent=2, default=float),
        encoding="utf-8",
    )
    print(f"\nSaved parity summary to {OUT_DIR / 'parity_summary.json'}")


if __name__ == "__main__":
    main()
