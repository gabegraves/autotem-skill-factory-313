"""Verify sequential state-carryover behavior on one shared TEM twin.

Runs eucentric_height (vendor control) followed by tem_autofocus (control_defocus_zero)
on a single shared browser-backed twin to prove why official sequential evaluation catches
Z/focus/C2 carryover failures missed by isolated per-task runs.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from autotem.evaluator import evaluate_skills
from autotem.paths import REPO_ROOT

CONTROLS = REPO_ROOT / "autotem" / "controls"
OUT_DIR = REPO_ROOT / "results" / "preflight"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="autotem_carryover_") as td:
        d = Path(td)
        shutil.copy2(CONTROLS / "control_vendor_stage_z.py", d / "eucentric_height.py")
        shutil.copy2(CONTROLS / "control_defocus_zero.py", d / "tem_autofocus.py")
        shutil.copy2(CONTROLS / "control_vendor_c2.py", d / "center_c2_aperture.py")

        rep = evaluate_skills(
            skills_path=d,
            seeds=[1],
            tasks=["eucentric_height", "tem_autofocus", "center_c2_aperture"],
            engine="python",
            mode="official-sequential",
            port=7534,
            link_port=8787,
            workbench_port=8790,
            out_path=OUT_DIR / "python_sequential_carryover.json",
            split_name="carryover_probe",
        )
        print(json.dumps({
            t: {
                "ok": rep["tasks"][t]["runs"][0]["ok"],
                "check_details": rep["tasks"][t]["runs"][0]["check_details"],
                "metrics_before": rep["tasks"][t]["runs"][0]["metrics_before"],
                "metrics_after": rep["tasks"][t]["runs"][0]["metrics_after"],
            }
            for t in ("eucentric_height", "tem_autofocus", "center_c2_aperture")
        }, indent=2, default=float))


if __name__ == "__main__":
    main()
