"""Evaluate a find_particles skill under BOTH official mlm3.skills.check() and observable-frame F1.

Observable-frame F1 shifts ground-truth positions by the exact unobservable t=0 offset
(view_origin_nm - stage.position) measured right after mlm3.skills.prepare() and before
run() executes—matching the upstream bug fix reported to Challenge 3.13 organizers.

Never touches holdout seeds unless explicitly passed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np

from autotem.compliance import check_skill_file
from autotem.paths import ensure_vendor_paths, load_verified_splits
from autotem.twin_manager import TwinServer


def _score_f1(ps: list[dict], found: list[tuple[float, float]], shift_xy: tuple[float, float]) -> dict:
    dx, dy = shift_xy
    used: set[int] = set()
    tp = 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot((p["x_nm"] - dx) - x, (p["y_nm"] - dy) - y) <= 0.5 * p["equivalent_diameter_nm"] + 5.0:
                used.add(i)
                tp += 1
                break
    prec = tp / len(found) if found else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "ok": bool(f1 >= 0.6),
        "true": len(ps),
        "found": len(found),
        "matched": tp,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", required=True)
    ap.add_argument("--split", choices=["smoke_seeds", "dev_seeds", "val_seeds"], default="dev_seeds")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--engine", choices=["python", "chrome"], default="python")
    ap.add_argument("--port", type=int, default=17924)
    ap.add_argument("--link-port", type=int, default=18977)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    skill_path = Path(args.skill).resolve()
    rep = check_skill_file(skill_path)
    if not rep.ok:
        raise SystemExit(f"Stage-0 compliance FAILED on {skill_path}: {rep.errors}")

    spec = importlib.util.spec_from_file_location("fp_candidate", str(skill_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    splits = load_verified_splits()
    seeds = args.seeds if args.seeds else list(splits["splits"][args.split])
    if any(s >= 100 for s in seeds):
        raise SystemExit("Refusing to evaluate holdout seeds (>=100) in development evaluator.")

    ensure_vendor_paths()
    import mlm3.skills as sk
    from autoscript_tem_microscope_client.enumerations import CameraType

    runs = []
    with TwinServer(engine=args.engine, port=args.port, link_port=args.link_port) as srv:
        m = sk.connect(srv.port)
        cfg = m.service.autoscript.server.configuration
        for seed in seeds:
            params, truth = sk.prepare(m, "find_particles", seed)
            cx, cy = truth["centre_nm"]
            # Measure exact t=0 view_origin_nm without mutating optics/stage
            _ = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.01)
            ms = json.loads(cfg.get_value("twin.msample"))
            vx, vy = ms["last"]["centre_nm"]
            dx, dy = float(vx - cx), float(vy - cy)

            t0 = time.monotonic()
            try:
                out = mod.run(m, **params)
                err = None
            except Exception as ex:
                out, err = {}, repr(ex)
            dt = time.monotonic() - t0

            ok_off, det_off = sk.check(m, "find_particles", params, truth, out)
            ps_obs = [
                p
                for p in sk._particles("MgO_Au_ZnO_powder", vx - 3000, vy - 3000, vx + 3000, vy + 3000)
                if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
                and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]
            ]
            found = [tuple(v) for v in (out or {}).get("positions_nm", [])]
            det_obs = _score_f1(ps_obs, found, (dx, dy))
            runs.append(
                {
                    "seed": seed,
                    "params": params,
                    "seconds": round(dt, 2),
                    "error": err,
                    "hidden_t0_offset_nm": [round(dx, 2), round(dy, 2)],
                    "official": {"ok": bool(ok_off), **det_off},
                    "observable_frame": det_obs,
                }
            )
            print(
                f"seed={seed:2d} {dt:5.1f}s params={params} | "
                f"official ok={ok_off} f1={det_off['f1']:.3f} | "
                f"obs_frame ok={det_obs['ok']} f1={det_obs['f1']:.3f} "
                f"P={det_obs['precision']:.2f} R={det_obs['recall']:.2f} ({det_obs['matched']}/{det_obs['true']}, found={det_obs['found']})"
                + (f" ERR={err}" if err else ""),
                flush=True,
            )

    off_rate = float(np.mean([r["official"]["ok"] for r in runs]))
    obs_rate = float(np.mean([r["observable_frame"]["ok"] for r in runs]))
    mean_t = float(np.mean([r["seconds"] for r in runs]))
    obs_score = round(obs_rate / (1.0 + mean_t / 300.0), 5)
    off_score = round(off_rate / (1.0 + mean_t / 300.0), 5)
    summary = {
        "provenance": "MEASURED",
        "skill": str(skill_path),
        "engine": args.engine,
        "seeds": seeds,
        "mean_seconds": round(mean_t, 2),
        "official_pass_rate": round(off_rate, 5),
        "official_score": off_score,
        "observable_frame_pass_rate": round(obs_rate, 5),
        "observable_frame_score": obs_score,
        "observable_frame_mean_f1": round(float(np.mean([r["observable_frame"]["f1"] for r in runs])), 4),
        "runs": runs,
    }
    print(
        f"\nSUMMARY [{args.engine}] official={off_score:.4f} ({off_rate*100:.0f}%) | "
        f"observable_frame={obs_score:.4f} ({obs_rate*100:.0f}%, mean_F1={summary['observable_frame_mean_f1']:.3f}, mean_t={mean_t:.1f}s)"
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
