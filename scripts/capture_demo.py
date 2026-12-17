"""Record live Chrome twin camera thumbnails and commands for the narrated demo."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from autotem.compliance import MicroscopeProxy, get_captured_frames, get_proxy_trace
from autotem.evaluator import _load_skill_module, discover_skills
from autotem.paths import ensure_vendor_paths
from autotem.twin_manager import TwinServer


def record(task: str, out: Path, port: int) -> None:
    from mlm3 import skills

    path, compliance = discover_skills(Path("skills"))[task]
    if not compliance["ok"]:
        raise ValueError(compliance)
    skill, _ = _load_skill_module(path)
    with TwinServer(engine="chrome", port=port, link_port=port + 1, workbench_port=port + 2):
        m = skills.connect(port)
        try:
            params, truth = skills.prepare(m, task, 1)
            camera = MicroscopeProxy(
                m, capture_frames=True, max_captured_frames=32, full_resolution=task == "raster_count"
            )
            result = skill.run(camera, **params)
            passed, check = skills.check(m, task, params, truth, result)
            trace = get_proxy_trace(camera)
            frames = get_captured_frames(camera)
        finally:
            m.disconnect()
    out.mkdir(exist_ok=True, parents=True)
    if task == "raster_count":
        # Reconstruct the count offline from the two raw counting fields.
        np.savez_compressed(out / "tiles.npz", tiles=np.stack([f["array"] for f in frames[-2:]]))
    for frame in frames:
        arr = frame.pop("array")
        if task == "raster_count":
            arr = arr.reshape(256, 4, 256, 4).mean(axis=(1, 3))
        low, high = np.percentile(arr, [0.2, 99.98])
        display = np.clip((arr - low) * (255 / max(1, high - low)), 0, 255).astype(np.uint8)
        filename = f"camera-{frame['frame_idx'] + 1}.png"
        Image.fromarray(display).save(out / filename)
        frame.update(file=filename, display_range=[float(low), float(high)])
    evidence = {
        "task": task,
        "engine": "chrome",
        "development_seed": 1,
        "parameters": params,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "returned": result,
        "passed": bool(passed),
        "check": check,
        "frames": frames,
        "trace": trace,
    }
    (out / "record.json").write_text(json.dumps(evidence, indent=2, default=float) + "\n")
    print(task, len(frames), "frames", passed, check)


if __name__ == "__main__":
    ensure_vendor_paths()
    for i, name in enumerate(("center_c2_aperture", "find_particles", "raster_count")):
        record(name, Path("results/tmp/capture") / name, 29661 + 3 * i)
