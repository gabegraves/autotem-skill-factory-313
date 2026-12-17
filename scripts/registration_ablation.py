"""Vary registration and segmentation separately on saved camera data."""

from __future__ import annotations

import json

import numpy as np

from autotem.evaluator import _check_transfer, _load_skill_module
from autotem.paths import REPO_ROOT, ensure_vendor_paths

STUDY = REPO_ROOT / "results/particle_study"


def compare(skill, grader, record, *, detector=None):
    info = json.loads(record.read_text())
    with np.load(record.with_suffix(".npz"), allow_pickle=False) as d:
        anchor = (d["anchor"].astype(np.int32) + d["anchor_origin"]).astype(np.float32)
        tile = (d["tile_sum"].astype(np.int32) + d["tile_sum_origin"]).astype(
            np.float32
        ) / 4
        pitch = float(d["pixel"])
        reference = skill._resample_anchor(anchor, float(d["anchor_pitch"]), 2 * pitch)
        a = skill._pad_spectrum(reference)
        b = skill._pad_spectrum(1 - tile / np.median(tile[::4, ::4]))
        detections = np.split(d["detections"], np.cumsum(d["lengths"])[:-1])
        if detector is not None:
            with np.load(record.with_name("small_cube_images.npz"), allow_pickle=False) as frames:
                images = frames["images"].astype(np.float32)
            if len(images) != len(detections) or not np.array_equal(
                images[0].reshape(512, 2, 512, 2).mean((1, 3)), tile
            ):
                raise ValueError("Unmatched camera images")
            detections = [detector._particles(image, pitch) for image in images]
        frame = info["reference_frame"]
        results = {}
        for label, sign in (("base", 1), ("inverted", -1)):
            offset, quality = skill._linear_shift(sign * a, b)
            change = offset * (2 * pitch) - d["centers"][0]
            positions = skill._select(
                detections,
                d["centers"] + change,
                d["rotation"],
                np.array(frame["centre_nm"]),
                pitch,
                **info["parameters"],
            )
            _, metrics = _check_transfer(
                grader,
                "find_particles",
                info["parameters"],
                frame,
                {"positions_nm": positions},
            )
            results[label] = {
                "quality": round(quality, 3),
                "shift_nm": round(float(np.linalg.norm(change)), 2),
                "metrics": metrics,
            }
    return results


def main():
    ensure_vendor_paths()
    from mlm3 import skills

    skill, _ = _load_skill_module(STUDY / "baseline/skills/find_particles.py")
    records = sorted((STUDY / "registration").glob("*.json"))
    if len(records) != 3:
        raise ValueError("Expected three paired field captures")
    for record in records:
        results = compare(skill, skills, record)
        info = json.loads(record.read_text())
        if any(info[k] != results[k]["metrics"] for k in results):
            raise ValueError(f"Changed matches in {record.name}")
        best = max(results, key=lambda k: results[k]["quality"])
        print(record.stem, "selected", best, json.dumps(results))
        if record.stem == "MgO_small_cubes57":
            detector, _ = _load_skill_module(REPO_ROOT / "results/mixture_study/previous/find_particles.py")
            experiment = compare(skill, skills, record, detector=detector)
            if any(info["revised_segmentation"][k] != experiment[k]["metrics"] for k in experiment):
                raise ValueError("Changed detection in the small-cube replay")
            print(record.stem, "revised segmentation", json.dumps(experiment))


if __name__ == "__main__":
    main()
