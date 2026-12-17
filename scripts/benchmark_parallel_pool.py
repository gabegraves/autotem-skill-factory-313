"""Live multi-port parallel benchmark & 6-seed official C2 silent-failure proof (pre-kickoff)."""
from __future__ import annotations

import json
from pathlib import Path

from autotem.parallel import evaluate_parallel
from autotem.paths import REPO_ROOT, load_verified_splits
from autotem.reporting import render_c2_silent_failure_chart

CONTROLS = REPO_ROOT / "autotem" / "controls"
OUT_DIR = REPO_ROOT / "results" / "preflight"


def main() -> None:
    splits = load_verified_splits()["splits"]
    dev6 = list(splits["dev_seeds"])

    print(f"=== 1. Parallel --engine python (6 workers, 6 dev seeds = 162 frames): control_example_autofocus ===", flush=True)
    rep_py = evaluate_parallel(
        skills_path=CONTROLS / "control_example_autofocus.py",
        seeds=dev6,
        tasks=["tem_autofocus"],
        engine="python",
        mode="isolated",
        workers=6,
        out_path=OUT_DIR / "python_dev6_example_autofocus.json",
        split_name="dev_seeds",
    )
    print(
        f"PYTHON 6W RESULT: pass_rate={rep_py['tasks']['tem_autofocus']['success_rate']:.3f} "
        f"sum_trial={rep_py['sum_trial_seconds']:.1f}s wall={rep_py['total_wall_seconds']:.1f}s "
        f"speedup={rep_py['effective_parallel_speedup']:.2f}x",
        flush=True,
    )

    print(f"\n=== 2. Parallel OFFICIAL --engine chrome (6 workers, 6 dev seeds): control_vendor_c2 ===", flush=True)
    c2_json = OUT_DIR / "chrome_dev6_vendor_c2.json"
    rep_c2 = evaluate_parallel(
        skills_path=CONTROLS / "control_vendor_c2.py",
        seeds=dev6,
        tasks=["center_c2_aperture"],
        engine="chrome",
        mode="isolated",
        workers=6,
        out_path=c2_json,
        split_name="dev_seeds",
    )
    print(
        f"CHROME 6W C2 RESULT: pass_rate={rep_c2['tasks']['center_c2_aperture']['success_rate']:.3f} "
        f"sum_trial={rep_c2['sum_trial_seconds']:.1f}s wall={rep_c2['total_wall_seconds']:.1f}s "
        f"speedup={rep_c2['effective_parallel_speedup']:.2f}x",
        flush=True,
    )

    png_path = render_c2_silent_failure_chart(c2_json, OUT_DIR / "c2_silent_failure_dev6.png")
    print(f"Rendered chart -> {png_path}", flush=True)

    summary = {
        "python_dev6_example_autofocus": {
            "workers": rep_py["workers"],
            "success_rate": rep_py["tasks"]["tem_autofocus"]["success_rate"],
            "score": rep_py["tasks"]["tem_autofocus"]["score"],
            "sum_trial_seconds": rep_py["sum_trial_seconds"],
            "total_wall_seconds": rep_py["total_wall_seconds"],
            "effective_parallel_speedup": rep_py["effective_parallel_speedup"],
        },
        "chrome_dev6_vendor_c2": {
            "workers": rep_c2["workers"],
            "success_rate": rep_c2["tasks"]["center_c2_aperture"]["success_rate"],
            "sum_trial_seconds": rep_c2["sum_trial_seconds"],
            "total_wall_seconds": rep_c2["total_wall_seconds"],
            "effective_parallel_speedup": rep_c2["effective_parallel_speedup"],
            "chart_png": str(png_path),
        },
    }
    (OUT_DIR / "parallel_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
