"""Lightweight client CLI installed inside the Harbor agent container.

Talks ONLY to the private `twin` sidecar over the internal-only Docker network:
  - `tem-dev-eval /app/skills/<task>.py [--seeds 1 2] [--workers 3]`
  - `tem-dev-probe /app/probe.py [--seed 1] [--out-dir /app/debug]`

Contains zero EDMORE simulator code and zero hidden validation/holdout seeds.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def _post_json(url: str, payload: dict, timeout_s: int = 300) -> tuple[int, dict]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(body)
        except Exception:
            data = {"error": body}
        return exc.code, data


def main_eval(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate a skill on dev_seeds via the isolated TEM twin sidecar.")
    ap.add_argument("skill_path", help="Path to skill Python file, e.g. /app/skills/tem_autofocus.py")
    ap.add_argument("--task", default=os.environ.get("AUTOTEM_TASK", ""))
    ap.add_argument("--seeds", type=int, nargs="+", help="Subset of dev_seeds (default: all 6 dev_seeds)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--server", default=os.environ.get("AUTOTEM_DEV_SERVER", "http://twin:8090"))
    args = ap.parse_args(argv)

    p = Path(args.skill_path)
    if not p.is_file():
        print(json.dumps({"ok": False, "error": f"File not found: {p}"}))
        sys.exit(2)

    task = args.task.strip() or p.stem
    payload: dict = {
        "task": task,
        "code": p.read_text(encoding="utf-8"),
        "workers": args.workers,
    }
    if args.seeds:
        payload["seeds"] = args.seeds

    status, data = _post_json(f"{args.server.rstrip('/')}/eval", payload)
    print(json.dumps(data, indent=2))
    if status != 200 or not data.get("compliance_ok", False):
        sys.exit(1)


def main_probe(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run an exploratory probe(microscope, out_dir) on 1 dev_seed.")
    ap.add_argument("probe_path", help="Path to Python script defining probe(microscope, out_dir)")
    ap.add_argument("--task", default=os.environ.get("AUTOTEM_TASK", ""))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="/app/debug")
    ap.add_argument("--server", default=os.environ.get("AUTOTEM_DEV_SERVER", "http://twin:8090"))
    args = ap.parse_args(argv)

    p = Path(args.probe_path)
    if not p.is_file():
        print(json.dumps({"ok": False, "error": f"File not found: {p}"}))
        sys.exit(2)

    payload = {
        "task": args.task.strip(),
        "seed": args.seed,
        "code": p.read_text(encoding="utf-8"),
    }
    status, data = _post_json(f"{args.server.rstrip('/')}/probe", payload)
    files_b64 = data.pop("files_b64", {}) or {}
    saved: list[str] = []
    if files_b64:
        out_root = Path(args.out_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        for rel, b64 in files_b64.items():
            target = (out_root / rel).resolve()
            if not target.is_relative_to(out_root):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(b64))
            saved.append(str(target))
    data["saved_files"] = saved
    print(json.dumps(data, indent=2))
    if status != 200 or not data.get("ok", False):
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        main_probe(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "eval":
        main_eval(sys.argv[2:])
    else:
        main_eval(sys.argv[1:])
