"""Canonical repo and pinned vendor path resolution."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = REPO_ROOT / "vendor"
EDMORE_DIR = Path(os.environ.get("EDMORE", str(VENDOR_DIR / "EDMORE"))).resolve()
MLM3_DIR = Path(os.environ.get("MLM3_CHALLENGES", str(VENDOR_DIR / "MLM3_Challenges"))).resolve()
TALOS_TWIN_DIR = EDMORE_DIR / "vendor" / "talos-twin"
SPLITS_PATH = REPO_ROOT / "protocol" / "replay.json"
SPLITS_SHA_PATH = REPO_ROOT / "protocol" / "replay.sha256"


def get_git_sha(repo_dir: Path | None = None) -> str:
    """Return short HEAD git SHA (or 'unknown' outside a git checkout)."""
    target = repo_dir or REPO_ROOT
    try:
        out = subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def ensure_vendor_paths() -> None:
    """Ensure EDMORE and MLM3_Challenges are importable without mutating upstream files."""
    if not EDMORE_DIR.exists():
        raise FileNotFoundError(
            f"EDMORE directory missing at {EDMORE_DIR}. Run scripts/setup_env.sh first."
        )
    if not MLM3_DIR.exists():
        raise FileNotFoundError(
            f"MLM3_Challenges directory missing at {MLM3_DIR}. Run scripts/setup_env.sh first."
        )
    os.environ["EDMORE"] = str(EDMORE_DIR)
    for p in (str(MLM3_DIR), str(TALOS_TWIN_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_verified_splits(*, require_lock: bool = True) -> dict:
    """Load protocol/replay.json and verify its sha256 lockfile matches."""
    raw = SPLITS_PATH.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    lock_verified = False
    if SPLITS_SHA_PATH.exists():
        expected_sha = SPLITS_SHA_PATH.read_text().strip().split()[0]
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Split integrity failure: protocol/replay.json sha256={actual_sha} "
                f"does not match lockfile {expected_sha}."
            )
        lock_verified = True
    elif require_lock:
        raise FileNotFoundError(
            f"Split lockfile missing at {SPLITS_SHA_PATH}. "
            "Pass require_lock=False only for unlocked diagnostics."
        )
    data = json.loads(raw.decode("utf-8"))
    data["_verified_sha256"] = actual_sha if lock_verified else None
    data["_actual_sha256"] = actual_sha
    data["_lock_verified"] = lock_verified
    return data
