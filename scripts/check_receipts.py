"""Recompute published scores and match executed sources without starting a model or a twin."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from statistics import mean

from autotem.paths import REPO_ROOT
from autotem.transfer_study import (
    PANELS,
    check_measurement,
    compare_panels,
    index_mixture,
    index_panel,
    localization_f1,
)

DATA = REPO_ROOT / "results/checked_2286959"
STUDY = REPO_ROOT / "results/particle_study"
MIXTURE = REPO_ROOT / "results/mixture_study"
TASKS = ("tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count")


def read(path):
    return json.loads(path.read_text())


def check(ok, label):
    if not ok:
        raise ValueError(label)


def check_skill_runs(name, records, seeds, hashes):
    values = []
    for task, table in records.items():
        runs = table["runs"]
        check([r["seed"] for r in runs] == seeds, f"Wrong seeds {name} {task}")
        for r in runs:
            check(not r.get("error") and not r.get("check_error"), f"Trial exception in {name}")
            if "source_sha256_12" in r:
                check(r["source_sha256_12"] == hashes[task][:12], f"Wrong skill {name} {task}")
        rate = mean(int(r["ok"]) for r in runs)
        value = rate / (1 + mean(round(r["seconds"], 1) for r in runs) / 300)
        check(math.isclose(value, table["score"], abs_tol=1e-5), f"Wrong score {name} {task}")
        values.append(value)
    return mean(values)


def skill_hashes(version):
    paths = {t: REPO_ROOT / f"skills/{t}.py" for t in TASKS}
    if version in {"previous", "revised"}:
        paths["find_particles"] = MIXTURE / version / "find_particles.py"
    if version == "baseline":
        for t in ("raster_count", "find_particles"):
            paths[t] = STUDY / f"baseline/skills/{t}.py"
    return {t: hashlib.sha256(path.read_bytes()).hexdigest() for t, path in paths.items()}


def verify_local(folder, version, *, timed_only=False, exact_stage=False):
    hashes = skill_hashes(version)
    bench = read(DATA / "upstream_val6.json")
    versions = (
        {"grader": "e87da644bd550933a3cc0ddb9ec11f6263c3587f",
         "twin": "4d8f5d606af7915a44ecdff2b3c5c902c5bc9d9b"}
        if exact_stage else bench
    )
    names = ["upstream_val3", "upstream_val6"]
    if not timed_only:
        names.extend(["isolated_dev_seeds", "isolated_val_seeds"])
    for name in names:
        report = read(folder / f"{name}.json")
        check(report["engine"] == "chrome" and tuple(report["tasks"]) == TASKS, f"Task set {name}")
        if name.startswith("upstream"):
            check(report["sha256"] == hashes, f"Changed source in {name}")
            check(all(report[k] == versions[k] for k in ("twin", "grader")), "Upstream version")
        else:
            check(
                all("source_sha256_12" in r for a in report["tasks"].values() for r in a["runs"]),
                "Missing source",
            )
        seeds = report["seeds"]
        check(len(set(seeds)) == (3 if name == "upstream_val3" else 6), f"Distinct seeds {name}")
        if name != "isolated_dev_seeds":
            check(seeds == bench["seeds"][: len(seeds)], f"Validation seeds {name}")
        else:
            check(seeds == [1, 2, 4, 12, 20, 26], "Unexpected development seeds")
        score = check_skill_runs(name, report["tasks"], seeds, hashes)
        check(
            math.isclose(score, report.get("score", report.get("official_5task_score")), abs_tol=1e-5),
            name,
        )
        runs = [r for t in report["tasks"].values() for r in t["runs"]]
        print(version, versions["grader"][:7], folder.name, name, f"{sum(r['ok'] for r in runs)}/{len(runs)}", f"{score:.5f}")
    for record in (folder / "capture").glob("*/record.json"):
        d = read(record)
        check(d["source_sha256"] == hashes[d["task"]] and d["passed"], f"Capture {record.parent.name}")
    if version != "baseline":
        return
    control = read(DATA / "vendor_c2.json")["tasks"]["center_c2_aperture"]["runs"]
    ours = read(DATA / "matched_c2.json")["runs"]
    check(len(control) == len(ours) == 6, "Missing aperture cases")
    for a, b in zip(control, ours, strict=True):
        check(
            a["seed"] == b["seed"] and a["check_details"]["start"] == b["check_details"]["start"],
            "Different starting states",
        )
        check(
            "quality=Good" in a["returned"]["vendor_result"] and not a["ok"] and b["ok"],
            "Aperture result",
        )
        check(b["source_sha256_12"] == hashes["center_c2_aperture"][:12], "Aperture code")
    print("Aperture control and skill matched on 6 starts")
    for task in ("find_particles", "raster_count"):
        checks = []
        for p in sorted((DATA / "transfer").glob(f"{task}_*.json")):
            r = read(p)
            check_skill_runs(p.name, r["tasks"], bench["seeds"][:3], hashes)
            checks.extend(r["tasks"][task]["runs"])
        check(len(checks) == 15, f"Transfer {task}")
        print(task, "transfer", sum(r["ok"] for r in checks), "/", len(checks))


def verify_transfer():
    reference = read(DATA / "upstream_val6.json")
    for panel, (task, _, _) in PANELS.items():
        first = None
        for run in ("", "repeat"):
            pairs = []
            for version in ("baseline", "current"):
                data = read(STUDY / version / run / f"{panel}.json")
                for key in ("grader", "twin"):
                    check(data[key] == reference[key][:7], f"Wrong {key} for {panel}")
                pairs.append(index_panel(data, panel, skill_hashes("previous" if version == "current" else version)[task]))
            before, after = compare_panels(*pairs)
            if first is None:
                first = pairs[0]
            else:
                compare_panels(first, pairs[0])
            print(panel, run or "first", "baseline", before, "current", after)


def verify_support():
    data = read(STUDY / "support.json")
    check(data["recipe"] == read(STUDY / "powder.json"), "Wrong powder")
    reference = read(DATA / "upstream_val6.json")
    check(data["engine"] == "chrome", "Wrong support engine")
    for key in ("grader", "twin"):
        check(data[key] == reference[key][:7], "Support version")
    batches = data["batches"]
    check(
        [(b["thickness_nm"], b["version"]) for b in batches]
        == [(n, version) for n in (8, 40) for version in ("baseline", "current")],
        "Incomplete support study",
    )
    original = {}
    for batch in batches:
        version = batch["version"]
        hashes = skill_hashes("previous" if version == "current" else version)
        expected = {(t, seed) for t in TASKS[-2:] for seed in reference["seeds"][:3]}
        observed = {(r["task"], r["seed"]) for r in batch["runs"]}
        check(observed == expected and len(batch["runs"]) == len(expected), "Support cases")
        for task in TASKS[-2:]:
            rows = [r for r in batch["runs"] if r["task"] == task]
            for r in rows:
                check_measurement(task, r, "powder")
                check(r["sha256"] == hashes[task], "Wrong support source")
                key = (task, r["seed"])
                pair = (r["params"], r["check_details"]["true"])
                check(original.setdefault(key, pair) == pair, "Support targets changed")
            print(batch["thickness_nm"], "nm", version, task, sum(r["ok"] for r in rows), "/ 3")


def localization_limits(rows):
    """Count failures that better coordinates alone cannot fix."""
    reasons = Counter()
    for row in rows:
        if row["task"] != "find_particles":
            continue
        for outcome in row.get("outcomes", []):
            d = outcome["check_details"]
            predicted, reference = d["found"], d["true"]
            if not predicted:
                reasons["empty_prediction"] += 1
            elif 10 * min(predicted, reference) < 3 * (predicted + reference):
                reasons["too_few" if predicted < reference else "too_many"] += 1
            else:
                reasons["passed" if outcome["ok"] else "insufficient_matches"] += 1
    return dict(reasons)


def verify_harbor(data, tasks=TASKS):
    rows = data["attempts"]
    group = Counter((r["model"], r["task"]) for r in rows)
    models = ("gpt-6.3-astra", "gpt-6.2-sol", "claude-fable-5-2", "claude-opus-5-5")
    expected = {(m, t): 3 for m in models for t in tasks}
    check(group == expected and data["covered"] and data["expected"] == len(rows), "Incomplete comparison")
    for model, task in group:
        attempts = [r for r in rows if (r["model"], r["task"]) == (model, task)]
        check({r["repeat"] for r in attempts} == {1, 2, 3}, "Duplicate attempt")
    a = data["original_audit"]
    check(len({r["job"] for r in rows}) == a["transcripts"] == len(rows), "Transcript coverage")
    seeds = read(DATA / "upstream_val6.json")["seeds"]
    for row in rows:
        if row["status"] in ("missing_skill", "rejected"):
            check(row["score"] == row["seeds"] == row["passes"] == 0, row["job"])
        else:
            check(row["status"] in ("graded", "regraded"), f"Unresolved {row['job']}")
            outcomes = row["outcomes"]
            check([r["seed"] for r in outcomes] == seeds and row["seeds"] == len(seeds), row["job"])
            wins = sum(int(r["ok"]) for r in outcomes)
            score = wins / len(outcomes) / (1 + mean(round(r["seconds"], 1) for r in outcomes) / 300)
            check(row["passes"] == wins and abs(score - row["score"]) < 1e-5, row["job"])
    for channel in ("agent", "skill", "observation", "prompt"):
        n = sum(h["count"] for r in rows for h in r["hits"] if h["channel"] == channel)
        check(n == a[channel + "_hits"], f"Audit hits {channel}")
    check(data["outcomes"] == Counter(r["status"] for r in rows), "Harbor outcomes")
    check(data["all_seed_passes"] == sum(r["passes"] == len(seeds) for r in rows), "Full passes")
    check(data["scored_seeds"] == sum(r["seeds"] for r in rows), "Graded seeds")
    check(data["passed_seeds"] == sum(r["passes"] for r in rows), "Passed seeds")
    print("Harbor", len(rows), "attempts", dict(Counter(r["status"] for r in rows)))
    print("Localization", localization_limits(rows))
    print("Patterns in agent actions / skills", a["agent_hits"], a["skill_hits"])


def verify_model_table(original, follow_up):
    """Compare the human-readable attempt ledger against the per-seed Harbor results."""
    expected = {}
    for label, data in (("original", original), ("localization follow-up", follow_up)):
        for attempt in data["attempts"]:
            expected[attempt["job"]] = (label, attempt)
    with (REPO_ROOT / "docs/model_attempts.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == len(expected) == len({r["job"] for r in rows}), "Duplicate or missing Harbor rows")
    seeds = read(DATA / "upstream_val6.json")["seeds"]
    for row in rows:
        name = row["job"]
        label, attempt = expected[name]
        check(row.pop("experiment") == label, f"Wrong experiment for {name}")
        outcomes = {o["seed"]: ("pass" if o["ok"] else "fail") for o in attempt.get("outcomes", [])}
        for seed in seeds:
            check(row.pop(f"start_{seed}") == outcomes.get(seed, ""), f"Wrong outcome for {name}/{seed}")
        for key, value in row.items():
            check(str(attempt.get(key, "")) == value, f"{key} differs for {name}")
    print("Model comparison:", len(rows), "attempts matched to Harbor")


def verify_powder(folder, version, layout_ids):
    reference = read(DATA / "upstream_val6.json")
    src = {"previous": skill_hashes("previous")["find_particles"],
           "revised": skill_hashes(version)["find_particles"]}
    recipes = folder / "recipes.json"
    recipes_hash = hashlib.sha256(recipes.read_bytes()).hexdigest()
    layouts = read(recipes)
    freeze = read(folder / "freeze.json")
    frozen = freeze["sha256"]
    check(frozen["skills/find_particles.py"] == src["revised"], "Detector differs from freeze")
    check(frozen["results/mixture_study/previous/find_particles.py"] == src["previous"], "Control differs from freeze")
    for path in (recipes, folder / "plan.md"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        check(frozen[str(path.relative_to(REPO_ROOT))] == digest, f"Frozen protocol changed in {folder.name}")
    check([m["seed"] for m in layouts] == layout_ids, "Expected three powder layouts")
    check(layouts[0] == read(STUDY / "powder.json"), "Original powder changed")
    mixtures = {}
    for layout in layouts:
        name = layout["seed"]
        record = read(folder / f"layout_{name}.json")
        if name != 7:
            check(record["started_at"] > freeze["time_utc"], f"Unfrozen comparison on layout {name}")
        check(record["recipe"] == layout and record["recipes_sha256"] == recipes_hash, "Recipe mismatch")
        check(record["engine"] == "chrome" and record["sources"] == src, "Wrong powder run")
        for key in ("twin", "grader"):
            check(record[key] == reference[key][:7], f"Wrong {key} for mixture {name}")
        stats = index_mixture(record)
        mixtures[name] = stats
        for label, readings in stats.items():
            values = [localization_f1(row["check_details"]) for row in readings]
            print(f"Layout {name}, {label}: {sum(r['ok'] for r in readings)}/12, mean F1 {mean(values):.5f}")
    return mixtures


def verify_revised_panels(folder, version):
    panels = {}
    reference = read(DATA / "upstream_val6.json")
    for panel in ("targeted", "random"):
        for rep in ("", "repeat"):
            earlier = read(STUDY / "current" / rep / f"{panel}.json")
            latest = read(folder / "revised" / rep / f"{panel}.json")
            for key in ("twin", "grader"):
                check(latest[key] == reference[key][:7], f"Wrong {key} for revised {panel}")
            a = index_panel(earlier, panel, skill_hashes("previous")["find_particles"])
            b = index_panel(latest, panel, skill_hashes(version)["find_particles"])
            _, stats = compare_panels(a, b)
            value = mean(localization_f1(r["check_details"]) for r in b.values())
            print("Revised", panel, rep or "first", stats, f"mean F1 {value:.5f}")
            panels[panel, rep or "first"] = (a, b, stats, value)
    return panels


def selection_failures(folder, mixtures, panels):
    """Apply the two published plans without treating a failed trial as missing data."""
    failed = []
    def require(ok, reason):
        if not ok:
            failed.append(reason)

    def score(rows, film=None):
        return mean(
            localization_f1(r["check_details"]) for r in rows
            if film is None or r["thickness_nm"] == film
        )

    def gain(pair, film=None):
        return score(pair["revised"], film) - score(pair["previous"], film)

    original = mixtures[7]
    require(gain(original) >= 0.10 and score(original["revised"]) >= 0.58, "original mixture")
    for film in (8, 40):
        require(gain(original, film) >= -0.03, f"{film} nm film")
    changes = [gain(pair) for layout, pair in mixtures.items() if layout != 7]
    print("Mean F1 gains on additional powders", [round(d, 5) for d in changes])
    if folder.name == "alignment":
        require(min(changes) >= -0.03 and mean(changes) >= 0.05, "additional powders")
    else:
        require(min(changes) > -0.10 and mean(changes) > -0.05, "additional powders")

    losses = Counter()
    for (panel, rep), (a, b, stats, value) in panels.items():
        if panel == "targeted":
            require(stats["passes"] >= 12 and value >= 0.72, f"targeted {rep}")
            for specimen in {k[0] for k in a}:
                difference = sum(b[k]["ok"] - a[k]["ok"] for k in a if k[0] == specimen)
                losses[specimen] += int(difference < 0)
        else:
            require(stats["empty"] == 9 and stats["passes"] >= 2 and stats["correct_empty"] >= 5,
                    f"random {rep}")
    require(all(n < 2 for n in losses.values()), "persistent specimen loss")
    for n in (3, 6):
        report = read(folder / "revised" / f"upstream_val{n}.json")
        require(all(r["ok"] for t in report["tasks"].values() for r in t["runs"]), f"pass count {n}")
        require(report["score"] >= 0.970, f"score {n}")
    timing = mean(r["seconds"] for r in report["tasks"]["find_particles"]["runs"])
    limit = read(STUDY / "current/upstream_val6.json")["tasks"]["find_particles"]["mean_seconds"] + 5
    require(timing <= limit, "locator time")
    dev = read(folder / "revised/isolated_dev_seeds.json")["tasks"]["find_particles"]["runs"]
    require(all(r["ok"] for r in dev), "development localization")
    return failed


if __name__ == "__main__":
    verify_local(
        REPO_ROOT / "results/checked_e87da64", "aligned", timed_only=True, exact_stage=True
    )
    verify_local(
        REPO_ROOT / "results/checked_e87da64/clean", "aligned", timed_only=True, exact_stage=True
    )
    verify_local(DATA, "baseline")
    verify_local(STUDY / "current", "previous")
    verify_local(MIXTURE / "revised", "revised")
    verify_transfer()
    verify_support()
    verify_local(MIXTURE / "revised/concurrent", "revised", timed_only=True)
    verify_local(MIXTURE / "timing_control", "previous", timed_only=True)
    panels = verify_revised_panels(MIXTURE, "revised")
    mixtures = verify_powder(MIXTURE, "revised", [7, 37, 81])
    failed = selection_failures(MIXTURE, mixtures, panels)
    print("First revision failed", failed)
    check(failed == ["targeted repeat"], "First revision did not reproduce the reported decision")
    aligned = MIXTURE / "alignment"
    verify_local(aligned / "revised", "aligned")
    print("Independent clean installation, identical skills, separate timings")
    verify_local(aligned / "clean", "aligned", timed_only=True)
    panels = verify_revised_panels(aligned, "aligned")
    mixtures = verify_powder(aligned, "aligned", [7, 11, 64])
    failed = selection_failures(aligned, mixtures, panels)
    check(not failed, f"Alignment revision failed controls: {failed}")
    print("Alignment revision passed all controls")
    original = read(REPO_ROOT / "results/harbor_tem313b.json")
    follow_up = read(REPO_ROOT / "results/harbor_tem313loc.json")
    verify_harbor(original)
    verify_harbor(follow_up, ("find_particles",))
    verify_model_table(original, follow_up)
    control = read(STUDY / "harbor_controls.json")
    check(control["control_sha256"] == skill_hashes("baseline")["find_particles"], "Harbor control source")
    check(
        [r["seed"] for r in control["runs"]] == read(DATA / "upstream_val6.json")["seeds"], "Control seeds"
    )
    check(all(r["ok"] for r in control["runs"]), "Harbor control failed")
