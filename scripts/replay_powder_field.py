"""Run the recorded and submitted detectors on identical recorded pixels with the registration fixed."""

import hashlib
import json
from pathlib import Path

import numpy as np

from autotem.evaluator import _check_transfer, _load_skill_module
from autotem.paths import REPO_ROOT, ensure_vendor_paths

STUDY = REPO_ROOT / "results/mixture_study"
EXAMPLE = STUDY / "example"


def locate(path: Path, record, survey, *, revised: bool):
    procedure, _ = _load_skill_module(path)
    px = record["pitch_nm"]
    params = record["params"]
    options = {"rod_query": params["aspect"][0] >= 2} if revised else {}
    tiles = [procedure._particles(raw.astype(np.float32), px, **options) for raw in survey["frames"]]
    return procedure._select(
        tiles, survey["centers_nm"], survey["rotation"], survey["stage_start_nm"], px, **params
    )


def main():
    ensure_vendor_paths()
    from mlm3 import skills

    record = json.loads((EXAMPLE / "field.json").read_text())
    layout = json.loads((STUDY / "recipes.json").read_text())[0]
    layout["support"]["thickness_nm"] = record["thickness_nm"]
    archive = EXAMPLE / "survey.npz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != record["survey_sha256"]:
        raise ValueError("Camera recording changed")
    with np.load(archive, allow_pickle=False) as survey:
        # Only the scoring code uses the layout, reference offset and truth.
        truth = {
            "centre_nm": survey["stage_start_nm"],
            "offset_nm": record["frame_offset_nm"],
            "specimen": json.dumps(layout, separators=(",", ":")),
        }
        # The last revision changed the alignment step. Holding geometry fixed
        # should give the same rod detections with either fitted detector.
        frozen = json.loads((STUDY / "alignment/freeze.json").read_text())
        for version, path, digest in (
            ("previous", STUDY / "previous/find_particles.py", record["previous"]["sha256"]),
            ("revised", STUDY / "revised/find_particles.py", record["revised"]["sha256"]),
            ("submitted", REPO_ROOT / "skills/find_particles.py", frozen["sha256"]["skills/find_particles.py"]),
        ):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{version} procedure changed")
            fitted = version != "previous"
            positions = locate(path, record, survey, revised=fitted)
            expected = record["revised" if fitted else "previous"]["predictions_nm"]
            np.testing.assert_allclose(positions, expected, atol=1e-3, rtol=0)
            ok, details = _check_transfer(
                skills, "find_particles", record["params"], truth, {"positions_nm": positions}
            )
            if (details["true"], details["matched"], ok) != (5, 3 if fitted else 0, fitted):
                raise ValueError("The measured result changed")
            print(f"{version}: {details['matched']}/{details['true']} rods matched, "
                  f"{details['found']} returned, F1 {details['f1']:.2f}")


if __name__ == "__main__":
    main()
