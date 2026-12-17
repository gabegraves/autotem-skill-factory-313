"""Published transfer comparisons must use the same cases and the organizer's decision rule."""

import pytest

from autotem.evaluator import TRANSFER_QUERIES
from autotem.transfer_study import PANELS, compare_panels, index_panel, summarize_panel


def make_panel(panel):
    task, mode, seeds = PANELS[panel]
    rows = []
    for name, (size, aspect) in TRANSFER_QUERIES.items():
        for i, seed in enumerate(seeds):
            if task == "find_particles":
                params = {"size_nm": list(size), "aspect": list(aspect)}
                details = {
                    "true": i * 5,
                    "found": i * 5,
                    "matched": i * 3,
                    "f1": 0.6 if i else 0.0,
                }
            else:
                params = {"region_nm": [0, 0, 2000, 2000]}
                details = {
                    "true": 20,
                    "count": 23 if i else 24,
                    "relative_error": 0.15 if i else 0.2,
                }
            rows.append(
                {
                    "specimen": name,
                    "seed": seed,
                    "ok": bool(i),
                    "params": params,
                    "seconds": 2,
                    "check_details": details,
                }
            )
    return {
        "task": task,
        "mode": mode,
        "panel": panel,
        "engine": "chrome",
        "sha256": "hash",
        "runs": rows,
    }


def test_empty_queries_are_retained_and_use_originating_metric():
    rows = index_panel(make_panel("targeted"), "targeted", "hash")
    stats = summarize_panel(rows)
    assert stats["cases"] == 15 and stats["passes"] == 10
    assert stats["empty"] == stats["correct_empty"] == 5
    assert stats["matched"] == 45 and stats["true"] == 75
    assert (
        summarize_panel(index_panel(make_panel("count"), "count", "hash"))["passes"]
        == 10
    )


@pytest.mark.parametrize(
    "mutation", ["duplicate", "changed_query", "bad_score", "changed_file"]
)
def test_bad_records_are_rejected(mutation):
    panel = make_panel("targeted")
    row = panel["runs"][0]
    if mutation == "duplicate":
        panel["runs"][-1] = row
    elif mutation == "changed_query":
        row["params"]["size_nm"] = [999, 1000]
    elif mutation == "bad_score":
        row["ok"] = True
    else:
        panel["sha256"] = "altered"
    with pytest.raises(ValueError):
        index_panel(panel, "targeted", "hash")


def test_compare_requires_matching_references_and_parameters():
    a = index_panel(make_panel("count"), "count", "hash")
    b = index_panel(make_panel("count"), "count", "hash")
    assert compare_panels(a, b)[0] == compare_panels(a, b)[1]
    next(iter(b.values()))["check_details"]["true"] = 33
    with pytest.raises(ValueError, match="targets"):
        compare_panels(a, b)


def test_harbor_f1_bounds_do_not_count_position_errors_as_impossible():
    from scripts.check_receipts import localization_limits

    outcomes = [
        {"check_details": {"true": 7, "found": n}, "ok": n == 7}
        for n in [0, 2, 3, 7, 17]
    ]
    assert localization_limits([{"task": "find_particles", "outcomes": outcomes}]) == {
        "empty_prediction": 1,
        "too_few": 1,
        "insufficient_matches": 1,
        "passed": 1,
        "too_many": 1,
    }


def test_match_organizer_at_rounded_f1_threshold():
    from autotem.transfer_study import check_measurement

    # The upstream operation order gives 0.5999999999999999 even though
    # simplifying to 2 * matched / (found + true) would give exactly 0.6.
    row = {
        "seed": 51,
        "ok": False,
        "check_details": {"true": 51, "found": 39, "matched": 27, "f1": 0.6000},
    }
    check_measurement("find_particles", row, "small cubes")
    with pytest.raises(ValueError, match="Wrong metric"):
        check_measurement("find_particles", dict(row, ok=True), "small cubes")


def test_powder_matching_requires_both_versions_twice_on_the_same_fields():
    from autotem.transfer_study import index_mixture

    rows = [
        {"version": version, "repeat": repeat, "thickness_nm": film, "seed": seed,
             "params": {"size_nm": [lo, lo * 3], "aspect": [1, 1.6] if seed == 51 else [3, 50]},
             "check_details": {"true": 5, "matched": 4, "found": 5, "f1": 0.8},
             "ok": True, "error": None, "source_sha256_12": version}
        for version in ("previous", "revised")
        for repeat in (1, 2) for film in (8, 40)
        for seed, lo in ((51, 20), (53, 40), (54, 20))
    ]
    record = {"runs": rows, "sources": {v: v for v in ("previous", "revised")}}
    assert len(index_mixture(record)["previous"]) == 12
    with pytest.raises(ValueError, match="fields"):
        index_mixture(dict(record, runs=rows[1:] + [rows[-1]]))
    rows[-1]["check_details"] = {"true": 8, "matched": 4, "found": 5, "f1": 0.6154}
    with pytest.raises(ValueError, match="target"):
        index_mixture(record)
