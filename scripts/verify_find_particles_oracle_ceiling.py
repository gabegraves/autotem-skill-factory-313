"""Reproducible proof of the find_particles coordinate-frame mismatch in MLM3 Challenge 3.13.

Measures, right after mlm3.skills.prepare(m, "find_particles", seed) and before any skill
code runs, the exact offset between:
  - stage.position (what mlm3.skills.prepare records as truth["centre_nm"] and what a skill
    can legally read via AutoScript), and
  - view_origin_nm (the actual specimen coordinate at the center of the BM-Ceta frame, which
    includes hidden calStage from calibration.stage.move and lens hysteresis HY.mag).

Then evaluates an omniscient oracle that knows 100% of true particles, exact sizes/aspects,
exact rotation, and 0 nm stitching error—lacking only the unobservable initial offset
(view_origin_nm - stage.position).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from autotem.paths import ensure_vendor_paths, load_verified_splits
from autotem.twin_manager import TwinServer


def run_probe(engine: str, seeds: list[int], calibration_off: bool) -> dict:
    ensure_vendor_paths()
    import mlm3.skills as sk
    from autoscript_tem_microscope_client.enumerations import CameraType

    prev_env = os.environ.get("TEM_TWIN_CALIBRATION")
    if calibration_off:
        os.environ["TEM_TWIN_CALIBRATION"] = "off"
    else:
        os.environ.pop("TEM_TWIN_CALIBRATION", None)

    rows = []
    try:
        with TwinServer(engine=engine, port=7534, link_port=8787) as srv:
            m = sk.connect(srv.port)
            cfg = m.service.autoscript.server.configuration
            for seed in seeds:
                params, truth = sk.prepare(m, "find_particles", seed)
                cx, cy = truth["centre_nm"]
                _ = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.05)
                ms = json.loads(cfg.get_value("twin.msample"))
                vx, vy = ms["last"]["centre_nm"]
                dx, dy = float(vx - cx), float(vy - cy)
                ps = [
                    p
                    for p in sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
                    if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
                    and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]
                ]
                oracle_no_hidden = {"positions_nm": [[p["x_nm"] - dx, p["y_nm"] - dy] for p in ps]}
                oracle_with_hidden = {"positions_nm": [[p["x_nm"], p["y_nm"]] for p in ps]}
                ok_no, det_no = sk.check(m, "find_particles", params, truth, oracle_no_hidden)
                ok_yes, det_yes = sk.check(m, "find_particles", params, truth, oracle_with_hidden)
                rows.append(
                    {
                        "seed": seed,
                        "params": params,
                        "stage_nm": [round(cx, 2), round(cy, 2)],
                        "view_origin_nm": [round(vx, 2), round(vy, 2)],
                        "hidden_offset_nm": [round(dx, 2), round(dy, 2)],
                        "hidden_offset_dist_nm": round(math.hypot(dx, dy), 2),
                        "oracle_without_hidden_offset": {"ok": bool(ok_no), **det_no},
                        "oracle_with_hidden_offset": {"ok": bool(ok_yes), **det_yes},
                    }
                )
    finally:
        if prev_env is None:
            os.environ.pop("TEM_TWIN_CALIBRATION", None)
        else:
            os.environ["TEM_TWIN_CALIBRATION"] = prev_env

    n_pass = sum(1 for r in rows if r["oracle_without_hidden_offset"]["ok"])
    mean_f1 = sum(r["oracle_without_hidden_offset"]["f1"] for r in rows) / max(len(rows), 1)
    return {
        "engine": engine,
        "calibration_off": calibration_off,
        "seeds": seeds,
        "oracle_pass_rate": round(n_pass / max(len(rows), 1), 5),
        "oracle_passed": n_pass,
        "oracle_total": len(rows),
        "oracle_mean_f1": round(mean_f1, 5),
        "runs": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["python", "chrome"], default="chrome")
    ap.add_argument("--out", default="results/diagnostics/find_particles_oracle_ceiling.json")
    args = ap.parse_args()

    splits = load_verified_splits()
    seeds = list(splits["splits"]["dev_seeds"])
    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": "MEASURED",
        "split": "dev_seeds",
        "default_calibration_on": run_probe(args.engine, seeds, calibration_off=False),
        "calibration_off": run_probe(args.engine, seeds, calibration_off=True),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for label in ("default_calibration_on", "calibration_off"):
        sec = report[label]
        print(f"=== {label} ({sec['engine']}) pass={sec['oracle_passed']}/{sec['oracle_total']} mean_f1={sec['oracle_mean_f1']:.4f} ===")
        for r in sec["runs"]:
            o = r["oracle_without_hidden_offset"]
            print(
                f"  seed={r['seed']:2d} diff={r['hidden_offset_nm']} ({r['hidden_offset_dist_nm']:5.1f}nm) "
                f"-> ok={o['ok']} f1={o['f1']:.4f} ({o['matched']}/{o['true']})"
            )


if __name__ == "__main__":
    main()
