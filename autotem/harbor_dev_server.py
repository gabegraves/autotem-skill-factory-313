"""Isolated dev-twin HTTP sidecar server for Harbor agent containers.

Runs inside the private `twin` Docker service (with EDMORE & MLM3_Challenges installed).
Exposes ONLY two strict dev-only endpoints to the untrusted `agent` container over an
internal-only Docker network:

  GET  /health  -> {"ok": true, "task": ..., "allowed_dev_seeds": [...]}
  POST /eval    -> Stage-0 compliance + MicroscopeProxy evaluation on `dev_seeds` ONLY
  POST /probe   -> Compliance-checked exploratory probe on one development seed

Probe code runs in the twin process. The static checks do not guarantee isolation.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .compliance import MicroscopeProxy, check_skill_source, get_proxy_trace
from .parallel import allocate_port_slots, evaluate_parallel
from .paths import ensure_vendor_paths
from .twin_manager import TwinServer

MAX_BODY_BYTES = 512_000
MAX_RETURNED_FILES = 8
MAX_FILE_BYTES = 2_000_000
PROBE_TIMEOUT_S = 180


def _validate_probe_source(source: str) -> list[str]:
    """Reuse Stage-0 AST anti-cheat rules for exploratory probe scripts (without requiring SKILL/run)."""
    wrapped = (
        "SKILL = {'name': 'probe', 'task': 'probe', 'instrument': 'TEM', "
        "'description': 'probe', 'parameters': {}}\n"
        "def run(microscope):\n"
        "    return {}\n\n"
        + source
    )
    return check_skill_source(wrapped).violations


def _call_probe_fn(probe_fn: Any, proxy: Any, out_dir: str, params: dict[str, Any]) -> Any:
    """Invoke probe(microscope, out_dir) or probe(microscope, out_dir, params) cleanly."""
    try:
        sig = inspect.signature(probe_fn)
        pos_params = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_varargs or len(pos_params) >= 3:
            return probe_fn(proxy, out_dir, dict(params))
        if "params" in sig.parameters or has_varkw:
            return probe_fn(proxy, out_dir, params=dict(params))
    except Exception:
        pass
    return probe_fn(proxy, out_dir)


def _exec_probe_inprocess(
    *,
    task: str,
    seed: int,
    code: str,
    engine: str = "python",
) -> dict[str, Any]:
    """Run one probe inside a dedicated worker subprocess (never races on global sys.stdout)."""
    t0 = time.perf_counter()
    stdout_buf = io.StringIO()
    with tempfile.TemporaryDirectory(prefix="autotem_probe_") as td:
        out_dir = Path(td) / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        ns: dict[str, Any] = {"__name__": "autotem_probe"}
        try:
            exec(compile(code, "<probe>", "exec"), ns)
        except Exception:
            return {
                "ok": False,
                "compliance_ok": True,
                "error": traceback.format_exc()[-3000:],
                "seconds": round(time.perf_counter() - t0, 3),
            }
        probe_fn = ns.get("probe")
        if not callable(probe_fn):
            return {
                "ok": False,
                "compliance_ok": True,
                "error": "Probe script must define `def probe(microscope, out_dir): ...`.",
                "seconds": round(time.perf_counter() - t0, 3),
            }

        ensure_vendor_paths()
        from mlm3 import skills as skills_mod

        slot = allocate_port_slots(1, need_workbench=False)[0]
        with TwinServer(
            engine=engine,
            port=slot.port,
            link_port=slot.link_port,
            workbench_port=slot.workbench_port or 8780,
        ) as sess:
            raw_m = skills_mod.connect(sess.port)
            try:
                params, _truth = skills_mod.prepare(raw_m, task, seed)
                proxy = MicroscopeProxy(raw_m)
                returned: Any = None
                err_tb: str | None = None
                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stdout_buf):
                    try:
                        returned = _call_probe_fn(probe_fn, proxy, str(out_dir), params)
                    except Exception:
                        err_tb = traceback.format_exc()[-3000:]
                trace = get_proxy_trace(proxy)
            finally:
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        raw_m.disconnect()
                    except Exception:
                        pass

        files_b64: dict[str, str] = {}
        for p in sorted(out_dir.rglob("*")):
            if not p.is_file():
                continue
            if len(files_b64) >= MAX_RETURNED_FILES:
                break
            data = p.read_bytes()
            if len(data) <= MAX_FILE_BYTES:
                rel = str(p.relative_to(out_dir))
                files_b64[rel] = base64.b64encode(data).decode("ascii")

        return {
            "ok": err_tb is None,
            "compliance_ok": True,
            "task": task,
            "seed": seed,
            "params": params,
            "stdout": stdout_buf.getvalue()[-8000:],
            "returned": returned,
            "error": err_tb,
            "call_count": int(trace.get("n_calls", 0)),
            "images_acquired": int(trace.get("n_images", 0)),
            "files_b64": files_b64,
            "seconds": round(time.perf_counter() - t0, 3),
        }


def _run_dev_probe(
    *,
    task: str,
    seed: int,
    code: str,
    engine: str = "python",
) -> dict[str, Any]:
    """Validate and execute a dev probe in an isolated worker subprocess."""
    violations = _validate_probe_source(code)
    if violations:
        return {"ok": False, "compliance_ok": False, "violations": violations}

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="autotem_probe_ipc_") as td:
        req_path = Path(td) / "req.json"
        res_path = Path(td) / "res.json"
        req_path.write_text(
            json.dumps({"task": task, "seed": seed, "code": code, "engine": engine}),
            encoding="utf-8",
        )
        try:
            proc_env = dict(os.environ)
            proc_env.setdefault("OPENBLAS_NUM_THREADS", "1")
            proc_env.setdefault("OMP_NUM_THREADS", "1")
            proc_env.setdefault("MKL_NUM_THREADS", "1")
            proc_env.setdefault("NUMEXPR_NUM_THREADS", "1")
            proc_env.setdefault("NUMBA_NUM_THREADS", "1")
            proc_env.setdefault("OPENCV_FOR_THREADS_NUM", "1")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "autotem.harbor_dev_server",
                    "--exec-probe-req",
                    str(req_path),
                    "--exec-probe-res",
                    str(res_path),
                ],
                env=proc_env,
                capture_output=True,
                text=True,
                timeout=PROBE_TIMEOUT_S,
                start_new_session=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "compliance_ok": True,
                "error": f"Probe timed out after {PROBE_TIMEOUT_S}s.",
                "seconds": round(time.perf_counter() - t0, 3),
            }
        if res_path.is_file():
            return json.loads(res_path.read_text(encoding="utf-8"))
        return {
            "ok": False,
            "compliance_ok": True,
            "error": f"Probe worker exited rc={proc.returncode}: {(proc.stderr or proc.stdout)[-1500:]}",
            "seconds": round(time.perf_counter() - t0, 3),
        }


def make_handler(allowed_task: str | None, allowed_dev_seeds: list[int], default_engine: str, max_workers: int):
    allowed_set = set(allowed_dev_seeds)

    class DevServerHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "task": allowed_task,
                    "allowed_dev_seeds": allowed_dev_seeds,
                    "engine": default_engine,
                })
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": f"Invalid body size: {length}"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            task = str(body.get("task") or allowed_task or "").strip()
            if allowed_task and task != allowed_task:
                self._send_json(403, {"error": f"Task '{task}' forbidden; server locked to '{allowed_task}'."})
                return

            if self.path == "/eval":
                code = str(body.get("code") or "")
                req_seeds = body.get("seeds") or allowed_dev_seeds
                try:
                    seeds = [int(s) for s in req_seeds]
                except Exception:
                    self._send_json(400, {"error": "seeds must be integers"})
                    return
                disallowed = [s for s in seeds if s not in allowed_set]
                if disallowed:
                    self._send_json(
                        403,
                        {
                            "error": f"Seeds {disallowed} are not in allowed dev_seeds {allowed_dev_seeds}.",
                            "allowed_dev_seeds": allowed_dev_seeds,
                        },
                    )
                    return

                comp = check_skill_source(code, expected_task=task)
                if not comp.ok:
                    self._send_json(200, {
                        "ok": False,
                        "compliance_ok": False,
                        "violations": comp.violations,
                    })
                    return

                with tempfile.TemporaryDirectory(prefix="autotem_eval_") as td:
                    skill_dir = Path(td)
                    (skill_dir / f"{task}.py").write_text(code, encoding="utf-8")
                    workers = max(1, min(int(body.get("workers") or max_workers), len(seeds), max_workers))
                    try:
                        res = evaluate_parallel(
                            skill_dir,
                            tasks=[task],
                            seeds=seeds,
                            engine=default_engine,
                            workers=workers,
                            fresh_twin_per_trial=True,
                            enforce_compliance=True,
                            load_splits_metadata=False,
                        )
                    except Exception as exc:
                        self._send_json(200, {
                            "ok": False,
                            "compliance_ok": True,
                            "task": task,
                            "seeds": seeds,
                            "error": f"Evaluation failed: {exc!r}",
                        })
                        return
                task_res = res["tasks"][task]
                self._send_json(200, {
                    "ok": True,
                    "compliance_ok": True,
                    "task": task,
                    "seeds": seeds,
                    "engine": default_engine,
                    "score": task_res["score"],
                    "success_rate": task_res["success_rate"],
                    "pass_all_seeds": task_res["pass_all_seeds"],
                    "mean_seconds": task_res["mean_seconds"],
                    "total_wall_seconds": res["total_wall_seconds"],
                    "runs": task_res["runs"],
                })
                return

            if self.path == "/probe":
                code = str(body.get("code") or "")
                try:
                    seed = int(body.get("seed", allowed_dev_seeds[0]))
                except Exception:
                    self._send_json(400, {"error": "seed must be an integer"})
                    return
                if seed not in allowed_set:
                    self._send_json(
                        403,
                        {
                            "error": f"Seed {seed} is not in allowed dev_seeds {allowed_dev_seeds}.",
                            "allowed_dev_seeds": allowed_dev_seeds,
                        },
                    )
                    return
                res = _run_dev_probe(task=task, seed=seed, code=code, engine=default_engine)
                self._send_json(200, res)
                return

            self._send_json(404, {"error": "not found"})

    return DevServerHandler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run isolated dev-twin HTTP sidecar for Harbor.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--task", default=os.environ.get("AUTOTEM_HARBOR_DEV_TASK") or None)
    ap.add_argument("--engine", choices=["python", "chrome"], default="python")
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument(
        "--dev-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit dev seed list (avoids needing read access to protocol/replay.json inside dev sidecar).",
    )
    ap.add_argument("--exec-probe-req", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--exec-probe-res", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.exec_probe_req and args.exec_probe_res:
        req = json.loads(Path(args.exec_probe_req).read_text(encoding="utf-8"))
        out = _exec_probe_inprocess(
            task=str(req["task"]),
            seed=int(req["seed"]),
            code=str(req["code"]),
            engine=str(req.get("engine", "python")),
        )
        Path(args.exec_probe_res).write_text(json.dumps(out, default=str), encoding="utf-8")
        return

    if not args.dev_seeds or not args.task:
        ap.error("the development server requires --task and --dev-seeds")
    dev_seeds = args.dev_seeds
    handler = make_handler(args.task, dev_seeds, args.engine, args.max_workers)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"[harbor_dev_server] listening on {args.host}:{args.port} "
        f"task={args.task or '*'} dev_seeds={dev_seeds} engine={args.engine}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
