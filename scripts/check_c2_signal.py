"""Recompute the intensity-pair diagnostic on archived pixels, or record a fresh old-twin control."""

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import diagnose_c2_observables as sweep
import numpy as np

from autotem.paths import EDMORE_DIR, MLM3_DIR, REPO_ROOT, ensure_vendor_paths
from autotem.twin_manager import TwinServer

HISTORY = REPO_ROOT / "results/diagnostics"
ORIGINAL = HISTORY / "c2_observable_sweep_20261215T220434Z/raw_trials.json"
TWIN = "82263a15a1d7be477c970e7fa24680b154ec2aea"
GRADER = "7043f1dde98d5efa0c4d75bc4a541c51acc56750"
PAIRS = ("no_shift", "shift_10", "shift_20", "blanked", "restored")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(folder, port):
    """Reproduce the first sweep and add explicit beam-off and beam-on controls."""
    ensure_vendor_paths()
    from mlm3 import skills

    # The original sweep preceded the organizers' alignment reset.
    if (
        digest(MLM3_DIR / "mlm3/skills.py")
        != "44677f100547781a3fa1389852346eee29dd25f69764e5321afc879d8b17ce8a"
        or digest(EDMORE_DIR / "vendor/talos-twin/tem_twin3/camera.py")
        != "a17d4fa8a02238f9206f56ed819122f7e0ea66cc3b609e2d05ec81a1816d222e"
    ):
        raise ValueError(
            "Use the historical simulator and grader described in results/diagnostics/c2_signal/"
        )
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    info = {
        "twin": TWIN,
        "grader": GRADER,
        "development_start": 1,
        "engine": "python",
        "utc": datetime.now(UTC).isoformat(),
        "exposure_s": sweep.EXPOSURE_S,
        "intensities": list(sweep.INTENSITIES),
        "source_sha256": digest(ORIGINAL),
    }
    frames = []
    acquire = sweep._acquire

    def record(m):
        a = acquire(m)
        frames.append(a.astype(np.int32))
        return a

    with TwinServer(engine="python", port=port, link_port=port + 1) as twin:
        m = skills.connect(twin.port)
        with patch.object(sweep, "_acquire", record):
            run = sweep.run_seed(m, skills, 1, started + 600)
        if len(run["trials"]) != 22 or len(frames) != 44:
            raise RuntimeError("Incomplete acquisition")
        data = np.stack(frames).reshape(22, 2, 512, 512)
        saved = [
            data[i]
            for i, trial in enumerate(run["trials"])
            if trial["kind"] == "beam_shift_confounder"
        ]
        info["shift_m"] = [r["beam_shift_x_m"] for r in run["confounder"]]
        errors = [r["measurement"]["c2Aperture"] for r in run["confounder"]]
        p0 = sweep._read_c2_xy(m)
        # run_seed restored the zero beam shift and the original aperture.
        for blank in (True, False):
            if blank:
                m.optics.blanker.blank()
            else:
                m.optics.blanker.unblank()
            if m.optics.blanker.is_beam_blanked != blank:
                raise RuntimeError("Beam state did not match the requested control")
            pair = []
            for v in sweep.INTENSITIES:
                m.optics.intensity = v
                pair.append(acquire(m).astype(np.int32))
            np.testing.assert_allclose(sweep._read_c2_xy(m), p0, rtol=0, atol=1e-12)
            errors.append(float(skills.metrics(m)["c2Aperture"]))
            saved.append(np.stack(pair))
        info["aperture_error"] = dict(zip(PAIRS, errors, strict=True))
    info.update(
        seconds=round(time.monotonic() - started, 3), acquisitions=len(frames) + 4
    )
    np.savez_compressed(folder / "frames.npz", **dict(zip(PAIRS, saved, strict=True)))
    info["frames_sha256"] = digest(folder / "frames.npz")
    (folder / "record.json").write_text(json.dumps(info, indent=2) + "\n")


def inspect_pair(pair):
    features = [sweep._image_features(a) for a in pair]
    metric = sweep._pair_features(*features)
    means = tuple(f["mean"] for f in features)
    blocks = pair.reshape(2, 16, 32, 16, 32).mean(axis=(2, 4))
    return means, metric["wobble_px"], blocks.std(axis=(1, 2))


def check(folder):
    info = json.loads((folder / "record.json").read_text())
    assert (info["twin"], info["grader"], info["engine"]) == (TWIN, GRADER, "python")
    assert info["intensities"] == list(sweep.INTENSITIES) and info["exposure_s"] == sweep.EXPOSURE_S
    assert info["acquisitions"] == 48 and set(info["aperture_error"]) == set(PAIRS)
    assert info["source_sha256"] == digest(ORIGINAL)
    assert info["frames_sha256"] == digest(folder / "frames.npz")
    assert info["shift_m"] == [0, 1e-5, 2e-5] and info["development_start"] == 1
    original = json.loads(ORIGINAL.read_text())[0]["confounder"]
    assert info["shift_m"] == [r["beam_shift_x_m"] for r in original]
    np.testing.assert_allclose(
        list(info["aperture_error"].values()),
        original[0]["measurement"]["c2Aperture"],
        atol=1e-9,
        rtol=0,
    )
    print(
        "Condition          Mean counts/pixel     Centroid distance     SD of 32-pixel block means"
    )
    with np.load(folder / "frames.npz", allow_pickle=False) as data:
        results = {k: inspect_pair(data[k]) for k in PAIRS}
    for k, (means, distance, std) in results.items():
        print(
            f"{k:15}  {means[0]:8.3f} {means[1]:8.3f}       {distance:7.3f} px        {std[0]:8.3f} {std[1]:8.3f}"
        )
    # Relative to intentionally blanked images, check both signal and spatial variation.
    dark = results["blanked"]
    np.testing.assert_allclose(results["shift_20"][0], dark[0], atol=0.1, rtol=0)
    np.testing.assert_allclose(results["shift_20"][2], dark[2], atol=0.1, rtol=0)
    for key in ("no_shift", "restored"):
        assert min(results[key][0]) > 10 * max(dark[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", type=Path, help="New directory for a separate historical twin run"
    )
    parser.add_argument("--port", default=29740, type=int)
    args = parser.parse_args()
    if args.record:
        capture(args.record, args.port)
    check(args.record or HISTORY / "c2_signal")
