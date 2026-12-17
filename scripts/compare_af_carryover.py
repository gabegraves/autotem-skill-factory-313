"""Compare tem_autofocus candidates under matched dirty-Z sequential carryover.

Runs vendor Stage-Z then each autofocus candidate on one shared twin (official-sequential),
so both baseline and optimized skills see equivalent dirty-Z conditions.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from autotem.evaluator import evaluate_skills
from autotem.paths import REPO_ROOT

CONTROLS = REPO_ROOT / "autotem" / "controls"


def _run_pair(engine: str, af_skill: Path, seeds: list[int], out_path: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="autotem_af_carry_") as td:
        d = Path(td)
        shutil.copy2(CONTROLS / "control_vendor_stage_z.py", d / "eucentric_height.py")
        shutil.copy2(af_skill, d / "tem_autofocus.py")
        rep = evaluate_skills(
            skills_path=d,
            seeds=seeds,
            tasks=["eucentric_height", "tem_autofocus"],
            engine=engine,  # type: ignore[arg-type]
            mode="official-sequential",
            port=7534,
            link_port=8787,
            workbench_port=8790,
            out_path=out_path,
            split_name="af_carryover_compare",
        )
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-skill", type=Path, required=True)
    ap.add_argument("--candidate-skill", type=Path, required=True)
    ap.add_argument("--engine", choices=["python", "chrome"], default="chrome")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_rep = _run_pair(
        args.engine,
        args.baseline_skill,
        args.seeds,
        args.out_dir / "carryover_baseline.json",
    )
    cand_rep = _run_pair(
        args.engine,
        args.candidate_skill,
        args.seeds,
        args.out_dir / "carryover_candidate.json",
    )

    def _summarize(rep: dict, label: str) -> dict:
        af = rep["tasks"]["tem_autofocus"]
        z = rep["tasks"]["eucentric_height"]
        return {
            "label": label,
            "eucentric_ok": [r.get("ok") for r in z["runs"]],
            "autofocus_ok": [r.get("ok") for r in af["runs"]],
            "autofocus_pass_all": af.get("pass_all_seeds"),
            "autofocus_mean_seconds": af.get("mean_seconds"),
            "autofocus_score": af.get("score"),
            "runs": [
                {
                    "seed": r.get("seed"),
                    "ok": r.get("ok"),
                    "seconds": r.get("seconds"),
                    "check_details": r.get("check_details"),
                    "metrics_before": r.get("metrics_before"),
                    "metrics_after": r.get("metrics_after"),
                    "n_images": (r.get("trace_summary") or {}).get("n_images"),
                }
                for r in af["runs"]
            ],
        }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": args.engine,
        "seeds": args.seeds,
        "mode": "official-sequential",
        "baseline": _summarize(base_rep, "baseline"),
        "candidate": _summarize(cand_rep, "candidate"),
    }
    (args.out_dir / "carryover_comparison.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
