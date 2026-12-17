"""Diagnostics on alternate specimens must use the same observable frame as the bench."""

from types import SimpleNamespace

from autotem.evaluator import _check_transfer


def test_translated_counting_box():
    boxes = []

    def particles(sample, *bounds):
        boxes.append((sample, *bounds))
        return [object()]

    result, _ = _check_transfer(
        SimpleNamespace(_particles=particles),
        "raster_count",
        {"region_nm": [-900, 100, 1100, 2100]},
        {"specimen": "alternate", "offset_nm": (370, -90)},
        {"count": 1},
    )
    assert result
    assert boxes == [("alternate", -530, 10, 1470, 2010)]


def test_shift_search_window_and_detections_together():
    boxes = []

    def particles(sample, *bounds):
        boxes.append((sample, *bounds))
        return [{"equivalent_diameter_nm": 25, "x_nm": -95, "y_nm": 650}]

    result, details = _check_transfer(
        SimpleNamespace(_particles=particles, _aspect=lambda _: 1),
        "find_particles",
        {"size_nm": (20, 60), "aspect": (1, 1.6)},
        {"specimen": "alternate", "centre_nm": (30, 100), "offset_nm": (-100, 500)},
        {"positions_nm": [[5, 150]]},
    )
    assert result and details["matched"] == 1
    assert boxes == [("alternate", -3070, -2400, 2930, 3600)]


def test_empty_transfer_queries_keep_official_score_and_report_false_alarms():
    for positions in ([], [[10, 20]]):
        ok, d = _check_transfer(
            SimpleNamespace(_particles=lambda *args: []),
            "find_particles",
            {"size_nm": (10, 30), "aspect": (1, 1.6)},
            {"specimen": "alternate", "centre_nm": (0, 0), "offset_nm": (0, 0)},
            {"positions_nm": positions},
        )
        assert (
            not ok
            and d["f1"] == 0.0
            and d["true"] == 0
            and d["found"] == len(positions)
        )


def test_targeted_transfer_only_changes_requested_population():
    import numpy as np

    from autotem.evaluator import TRANSFER_QUERIES, _prepare_transfer

    pos = SimpleNamespace(x=2e-6, y=1e-6)
    m = SimpleNamespace(specimen=SimpleNamespace(stage=SimpleNamespace(position=pos)))
    grader = SimpleNamespace(
        _base=lambda *args: np.random.default_rng(5), _frame_offset=lambda m: (37, 4)
    )
    assert len(TRANSFER_QUERIES) == 5
    for specimen in TRANSFER_QUERIES:
        args = (grader, m, "find_particles", 55, specimen)
        original, truth = _prepare_transfer(*args)
        query, targeted_truth = _prepare_transfer(*args, targeted=True)
        assert truth == targeted_truth
        assert set(query) == set(original) == {"size_nm", "aspect"}
        assert query["aspect"] == (
            [3, 50] if specimen == "needles_on_holey" else [1, 1.6]
        )
        assert query["size_nm"] in ([10, 30], [20, 60], [40, 120])
