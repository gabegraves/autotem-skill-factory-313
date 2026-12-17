"""Definitions and independent receipt checks for the two particle skills."""

from __future__ import annotations

import math
from statistics import mean

from .evaluator import TRANSFER_QUERIES

PANELS = {
    "targeted": ("find_particles", "targeted-transfer", [55, 57, 68]),
    "random": ("find_particles", "transfer", [51, 53, 54]),
    "count": ("raster_count", "transfer", [51, 53, 54]),
}


def localization_f1(d):
    """Match the organizer's arithmetic order, including a zero on empty targets."""
    precision = d["matched"] / d["found"] if d["found"] else 0.0
    recall = d["matched"] / d["true"] if d["true"] else 1.0
    total = precision + recall
    return 2 * precision * recall / total if total else 0.0


def index_mixture(record):
    """Check the two repeats and keep each query in its original film and layout."""
    versions = ("previous", "revised")
    expected = {
        (v, rep, film, seed)
        for v in versions
        for rep in (1, 2)
        for film in (8, 40)
        for seed in PANELS["random"][2]
    }
    rows = record["runs"]
    observed = {(r["version"], r["repeat"], r["thickness_nm"], r["seed"]) for r in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate powder fields")
    targets = {}
    for row in rows:
        seed = row["seed"]
        if row["error"] or row["source_sha256_12"] != record["sources"][row["version"]][:12]:
            raise ValueError(f"Failed or changed procedure on {seed}")
        lo = 40 if seed == 53 else 20
        query = {"size_nm": [lo, 3 * lo], "aspect": [1, 1.6] if seed == 51 else [3, 50]}
        if row["params"] != query:
            raise ValueError(f"Unexpected powder query on {seed}")
        n = row["check_details"]["true"]
        if targets.setdefault(seed, n) != n:
            raise ValueError(f"Different target counts on {seed}")
        check_measurement("find_particles", row, "powder")
    return {v: [row for row in rows if row["version"] == v] for v in versions}


def check_measurement(task, row, name):
    d = row["check_details"]
    seed = row["seed"]
    if task == "find_particles":
        if not 0 <= d["matched"] <= min(d["true"], d["found"]):
            raise ValueError(f"Impossible match count on {name} seed {seed}")
        value = localization_f1(d)
        ok, recorded = value >= 0.6, d["f1"]
    else:
        value = abs(d["true"] - d["count"]) / max(d["true"], 1)
        ok, recorded = value <= 0.15, d["relative_error"]
    if ok != row["ok"] or not math.isclose(value, recorded, abs_tol=0.000051):
        raise ValueError(f"Wrong metric for {name} on seed {seed}")


def index_panel(data, panel, digest):
    task, mode, seeds = PANELS[panel]
    if (data["panel"], data["task"], data["mode"], data["engine"], data["sha256"]) != (
        panel,
        task,
        mode,
        "chrome",
        digest,
    ):
        raise ValueError(f"Wrong protocol or source for {panel}")
    runs = data["runs"]
    rows = {(r["specimen"], r["seed"]): r for r in runs}
    expected = {(name, seed) for name in TRANSFER_QUERIES for seed in seeds}
    if len(rows) != len(runs) or set(rows) != expected:
        raise ValueError(f"Missing or duplicate {panel} cases")
    for (name, seed), row in rows.items():
        if panel == "targeted":
            size, aspect = TRANSFER_QUERIES[name]
            if row["params"] != {"size_nm": list(size), "aspect": list(aspect)}:
                raise ValueError(f"Wrong query for {name} on seed {seed}")
        check_measurement(task, row, name)
    return rows


def summarize_panel(rows):
    details = [r["check_details"] for r in rows.values()]
    stats = {
        "cases": len(rows),
        "passes": sum(r["ok"] for r in rows.values()),
        "mean_seconds": round(mean(r["seconds"] for r in rows.values()), 3),
    }
    if "matched" in details[0]:
        stats.update(
            {k: sum(r[k] for r in details) for k in ("true", "matched", "found")}
        )
        stats["empty"] = sum(r["true"] == 0 for r in details)
        stats["correct_empty"] = sum(r["true"] == r["found"] == 0 for r in details)
    else:
        stats["absolute_error_sum"] = sum(abs(r["count"] - r["true"]) for r in details)
        stats["overcounts"] = sum(r["count"] > r["true"] for r in details)
    return stats


def compare_panels(original, candidate):
    """Compare on identical requests only. Never drop unmatched or failed cases."""
    if original.keys() != candidate.keys():
        raise ValueError("Panel case mismatch")
    for key, a in original.items():
        b = candidate[key]
        if (
            a["params"] != b["params"]
            or a["check_details"]["true"] != b["check_details"]["true"]
        ):
            raise ValueError(f"Different query or targets for {key}")
    return summarize_panel(original), summarize_panel(candidate)
