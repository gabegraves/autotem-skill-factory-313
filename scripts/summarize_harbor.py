"""Publish attempt-level measurements without copying model text, environment paths or credentials."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

from autotem.harbor_audit import audit_jobs
from autotem.paths import REPO_ROOT, load_verified_splits
from scripts.regrade_harbor import read, reconcile


def elapsed(timing):
    delta = datetime.fromisoformat(timing["finished_at"]) - datetime.fromisoformat(timing["started_at"])
    return round(delta.total_seconds(), 3)


def describe(job, model, task, seeds, audit):
    row = reconcile(job, task, seeds, launch=None)
    trial = job / audit["trial"]
    trajectory = read(trial / "agent/trajectory.json")
    agent = trajectory["agent"]
    if agent["model_name"] != model.split("/")[-1] or agent["extra"]["transport"] != "subscription":
        raise ValueError(f"Unexpected model or transport for {job.name}")
    steps = [s for s in trajectory["steps"] if s.get("metrics")]
    metrics = [s["metrics"] for s in steps]

    def spent(k):
        return round(sum(m["extra"].get(k, 0) for m in metrics), 3)

    timing = read(trial / "result.json")
    row.update(
        model=agent["model_name"],
        repeat=int(job.name.rsplit("_r", 1)[1]),
        turns=len(steps),
        prompt_tokens=sum(m["prompt_tokens"] for m in metrics),
        output_tokens=sum(m["completion_tokens"] for m in metrics),
        images=agent["extra"]["images_viewed"],
        transport_retries=spent("transport_retries"),
        model_seconds=spent("latency_s"),
        action_seconds=spent("exec_total_s"),
        trial_seconds=elapsed(timing),
        grader_seconds=elapsed(timing["verifier"]) if timing.get("verifier") else None,
        original_issues=audit["issues"],
        hits=audit["hits"],
    )
    final = trajectory.get("final_metrics", {}).get("extra", {})
    if "budget_exhausted" in final:
        row["explicit_finish"] = any(m["extra"].get("explicit_finish") for m in metrics)
        row["unfinished_replies"] = sum(m["extra"].get("explicit_finish") is False for m in metrics)
        row["budget_exhausted"] = final["budget_exhausted"]
    if row["status"] == "missing_skill":
        last = steps[-1].get("message") or "" if steps else ""
        row["unpaired_action_tag"] = any(
            last.count(f"<{tag}>") != last.count(f"</{tag}>") for tag in ("run_bash", "view_image")
        )
    if row.get("regrade") and row["status"] in {"regraded", "rejected"}:
        row["regrade_seconds"] = elapsed(
            read(next(job.with_name(row["regrade"]).glob("*__*/result.json")))
        )
    if row["seeds"]:
        folder = job.with_name(row.get("regrade", job.name))
        details = read(next(folder.glob("*__*/verifier/details.json")))
        runs = details["result"]["runs"]
        row["outcomes"] = [{k: r[k] for k in ("seed", "ok", "seconds", "check_details")} for r in runs]
        score = mean(int(r["ok"]) for r in runs) / (1 + mean(round(r["seconds"], 1) for r in runs) / 300)
        if abs(score - row["score"]) > 1e-5:
            raise ValueError(f"Score mismatch for {job.name}")
    return row


def collect(batch: Path) -> dict:
    plan = read(batch / "plan.json")
    report = read(batch / "reconciled.json")
    jobs = REPO_ROOT / "results/harbor_jobs"
    done = {t["job"]: t for t in report["trials"]}
    planned = [(name, m, t) for name, m, t in plan["jobs"] if name in done]
    audit = audit_jobs([jobs / name for name, _, _ in planned])
    indexed = {t["job"]: t for t in audit["trials"]}
    if (
        len(indexed) != len(planned)
        or len(planned) != len(done)
        or len(planned) != audit["totals"]["transcripts"]
    ):
        raise ValueError("Missing or duplicate transcript")
    seeds = load_verified_splits()["splits"]["val_seeds"]
    rows = []
    for name, model, task in planned:
        row = describe(jobs / name, model, task, seeds, indexed[name])
        if any(
            row.get(k) != done[name].get(k)
            for k in ("score", "status", "seeds", "passes", "sha256", "regrade")
        ):
            raise ValueError(f"Recovery mismatch for {name}")
        rows.append(row)
    design = {(m.split("/")[-1], t, int(n.rsplit("_r", 1)[1])) for n, m, t in plan["jobs"]}
    observed = {(r["model"], r["task"], r["repeat"]) for r in rows}
    return {
        "runner": plan["commit"],
        "turn_limit": plan["turns"],
        "agent_seconds": plan["budget_seconds"],
        "expected": len(design),
        "covered": len(observed) == len(rows) and observed == design,
        "outcomes": Counter(r["status"] for r in rows),
        "original_audit": audit["totals"],
        "scored_seeds": sum(r["seeds"] for r in rows),
        "passed_seeds": sum(r["passes"] for r in rows),
        "all_seed_passes": sum(r["passes"] == len(seeds) for r in rows),
        "attempts": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = collect(args.batch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "attempts"}, indent=2))
