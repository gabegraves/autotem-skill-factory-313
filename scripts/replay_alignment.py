"""Hold the needle detections fixed and change only their registration to the starting view."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree

from autotem.evaluator import _check_transfer, _load_skill_module
from autotem.paths import REPO_ROOT, ensure_vendor_paths

STUDY = REPO_ROOT / "results/mixture_study"
IMAGES = STUDY / "alignment"


def contrasts(survey, record, number, method):
    image = survey[f"anchor{number}"].astype(np.int32) + record["anchor_offset"]
    sums = survey[f"sums{number}"].astype(np.int32) + record["sums_offset"]
    pitch = 2 * record["pitch_nm"]
    anchor = method._resample_anchor(image.astype(np.float32), record["anchor_pitch_nm"], pitch)
    tiles = [1 - s / np.median(s[::4, ::4]) for s in sums.astype(np.float32)]
    return anchor, tiles, pitch


def replay(survey, record, number, grader, previous, method):
    anchor, tiles, pitch = contrasts(survey, record, number, method)
    _, old = previous._anchor_translation(
        previous._pad_spectrum(anchor), [previous._pad_spectrum(t) for t in tiles], pitch
    )
    np.testing.assert_allclose(old[0], record["first_center_nm"], atol=0.001, rtol=0)
    _, new, _ = method._anchor_translation(anchor, tiles, pitch)
    delta = (new[0] - old[0]) @ np.array(record["rotation"]).T
    # The following reference information is used for scoring only.
    reference = {
        "centre_nm": record["start_nm"], "offset_nm": record["frame_offset_nm"],
        "specimen": "needles_on_holey",
    }
    cx, cy = np.add(reference["centre_nm"], reference["offset_nm"])
    particles = grader._particles("needles_on_holey", cx-3000, cy-3000, cx+3000, cy+3000)
    query = record["params"]
    lo, hi = query["size_nm"]
    a, b = query["aspect"]
    targets = [
        [p["x_nm"], p["y_nm"]] for p in particles
        if lo <= p["equivalent_diameter_nm"] <= hi and a <= grader._aspect(p) <= b
    ]
    assert len(targets) == record["recorded"]["true"]
    positions = np.asarray(record["positions_nm"])
    _, ids = cKDTree(targets).query(positions + reference["offset_nm"])
    # A common displacement is estimated robustly from the same associations.
    residual = np.median(positions + reference["offset_nm"] - np.asarray(targets)[ids], axis=0)
    results = []
    for move in (np.zeros(2), delta):
        outcome = {"positions_nm": (positions + move).tolist()}
        ok, metrics = _check_transfer(grader, "find_particles", query, reference, outcome)
        results.append({
            "median_vector_nm": (residual + move).tolist(),
            "offset_nm": float(np.linalg.norm(residual + move)),
            "matched": metrics["matched"], "ok": ok, "f1": metrics["f1"],
        })
    assert results[0]["matched"] == record["recorded"]["matched"]
    return {"start": record["start"], "previous": results[0], "revised": results[1]}


def main():
    ensure_vendor_paths()
    from mlm3 import skills

    previous_path = STUDY / "revised/find_particles.py"
    path = IMAGES / "survey_pairs.npz"
    data = json.loads((IMAGES / "survey_pairs.json").read_text())
    assert hashlib.sha256(previous_path.read_bytes()).hexdigest() == data["source_sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == data["archive_sha256"]
    previous, _ = _load_skill_module(previous_path)
    current, _ = _load_skill_module(REPO_ROOT / "skills/find_particles.py")
    with np.load(path, allow_pickle=False) as survey:
        rows = [replay(survey, rec, i, skills, previous, current) for i, rec in enumerate(data["surveys"])]
    assert [r["start"] for r in rows] == [1, 2, 4, 12, 20, 26, 57, 57, 57, 57]
    assert all(r["revised"]["offset_nm"] < 5 for r in rows if r["start"] == 57)
    assert all(not r["previous"]["ok"] or r["revised"]["ok"] for r in rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
