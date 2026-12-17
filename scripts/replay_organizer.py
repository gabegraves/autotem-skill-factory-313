"""Run the unmodified upstream bench on the local development or validation split."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from autotem.compliance import check_skill_file
from autotem.paths import (
    EDMORE_DIR,
    MLM3_DIR,
    REPO_ROOT,
    ensure_vendor_paths,
    load_verified_splits,
)
from autotem.twin_manager import TwinServer


def revision(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills", type=Path, default=REPO_ROOT / "skills")
    parser.add_argument("--split", choices=("dev_seeds", "val_seeds"), default="val_seeds")
    parser.add_argument(
        "--first-three", action="store_true", help="Use just the first three local seeds"
    )
    parser.add_argument("--port", type=int, default=29620, help="First of three consecutive ports")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ensure_vendor_paths()
    from mlm3 import skills

    seeds = load_verified_splits()["splits"][args.split]
    if args.first_three:
        seeds = seeds[:3]
    directory = args.skills.resolve()
    sources = {}
    for task in skills.TASKS:
        source = directory / f"{task}.py"
        compliance = check_skill_file(source, expected_task=task)
        if not compliance.ok:
            raise ValueError(f"{task} failed compliance: {compliance.violations}")
        sources[task] = hashlib.sha256(source.read_bytes()).hexdigest()
    info = {
        "grader": revision(MLM3_DIR),
        "twin": revision(EDMORE_DIR),
        "sha256": sources,
        "engine": "chrome",
        "split": args.split,
        "seeds": seeds,
    }
    with TwinServer(
        engine="chrome", port=args.port, link_port=args.port + 1, workbench_port=args.port + 2
    ):
        result = skills.evaluate(str(directory), seeds=seeds, port=args.port)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**info, **result}, indent=2, default=float) + "\n")
    print(f"Local score {result['score']:.5f}")


if __name__ == "__main__":
    main()
