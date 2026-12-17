"""Stage 0 compliance gate (AST static audit) and runtime MicroscopeProxy."""
from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_SKILL_KEYS = ("name", "task", "instrument", "description", "parameters")

BANNED_IMPORT_ROOTS = frozenset({
    # LLM / AI SDKs
    "anthropic",
    "openai",
    "google",
    "genai",
    "litellm",
    "langchain",
    "llama_index",
    "transformers",
    "vllm",
    "torch",
    "mlx",
    # Network / remote calls
    "requests",
    "urllib",
    "http",
    "httpx",
    "aiohttp",
    "socket",
    "websockets",
    "websocket",
    "ftplib",
    "smtplib",
    "ssl",
    "grpc",
    # Escape / system / simulator internals
    "builtins",
    "gc",
    "subprocess",
    "os",
    "sys",
    "pathlib",
    "shutil",
    "inspect",
    "ctypes",
    "importlib",
    "pickle",
    "shelve",
    "pty",
    "multiprocessing",
    "tem_twin3",
    "mlm3",
    "autotem",
})

BANNED_CALL_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "open",
})

BANNED_STRING_FRAGMENTS = (
    "twin.",
    "twin_metrics",
    "twin_mtruth",
    "twin_randomize",
    "autoscript.server",
    "http://",
    "https://",
    "ws://",
    "wss://",
)

BANNED_ATTR_NAMES = frozenset({
    "service",
    "__dict__",
    "__globals__",
    "__builtins__",
    "__getattribute__",
    "_raw_microscope",
    "__subclasses__",
    "_raw",
    "_client",
})


@dataclass
class ComplianceReport:
    ok: bool
    path: str
    skill_meta: dict[str, Any] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "path": self.path,
            "skill_meta": self.skill_meta,
            "violations": list(self.violations),
        }


def check_skill_source(
    source: str,
    path: str = "<memory>",
    *,
    expected_task: str | None = None,
) -> ComplianceReport:
    """Flag known forbidden operations before execution. This is not a Python sandbox."""
    violations: list[str] = []
    skill_meta: dict[str, Any] = {}

    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return ComplianceReport(
            ok=False,
            path=path,
            violations=[f"SyntaxError line {exc.lineno}: {exc.msg}"],
        )

    has_run_fn = False
    found_skill_assign = False

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            has_run_fn = True
            if len(node.args.args) < 1 and node.args.vararg is None:
                violations.append("run() must accept at least one positional argument (microscope).")
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "SKILL":
                    found_skill_assign = True
                    try:
                        val = ast.literal_eval(node.value)
                        if isinstance(val, dict):
                            skill_meta = val
                        else:
                            violations.append("SKILL must be a dict literal.")
                    except Exception as exc:
                        violations.append(f"SKILL must be a static dict literal ({exc}).")

    if not found_skill_assign:
        violations.append("Missing top-level SKILL dict.")
    else:
        for key in REQUIRED_SKILL_KEYS:
            if key not in skill_meta:
                violations.append(f"SKILL missing required key '{key}'.")
        if expected_task is not None and skill_meta.get("task") != expected_task:
            violations.append(
                f"SKILL['task']={skill_meta.get('task')!r} does not match expected task {expected_task!r}."
            )

    if not has_run_fn:
        violations.append("Missing top-level def run(microscope, **params) function.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    violations.append(f"Line {node.lineno}: banned import '{alias.name}'.")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    violations.append(f"Line {node.lineno}: banned import from '{node.module}'.")
        elif isinstance(node, ast.Name) and node.id == "__builtins__":
            violations.append(f"Line {node.lineno}: banned name '__builtins__'.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALL_NAMES:
                violations.append(f"Line {node.lineno}: banned call '{node.func.id}()'.")
            if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr", "delattr"):
                attr = node.args[1] if len(node.args) >= 2 else None
                if not isinstance(attr, ast.Constant) or not isinstance(attr.value, str):
                    violations.append(f"Line {node.lineno}: dynamic attribute name must be a string literal.")
                elif attr.value in BANNED_ATTR_NAMES or attr.value.startswith("_"):
                    violations.append(f"Line {node.lineno}: banned dynamic attribute '{attr.value}'.")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTR_NAMES:
                violations.append(f"Line {node.lineno}: banned attribute access '.{node.attr}'.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for frag in BANNED_STRING_FRAGMENTS:
                if frag in low:
                    violations.append(
                        f"Line {node.lineno}: forbidden string fragment '{frag}' in literal."
                    )

    return ComplianceReport(
        ok=len(violations) == 0,
        path=path,
        skill_meta=skill_meta,
        violations=violations,
    )


def check_skill_file(
    path: str | Path,
    *,
    expected_task: str | None = None,
) -> ComplianceReport:
    p = Path(path)
    return check_skill_source(p.read_text(encoding="utf-8"), path=str(p), expected_task=expected_task)


def _summarize_image(img_obj: Any, size: Any, exposure: Any, elapsed_s: float) -> dict[str, Any]:
    """Extract compact physical & intensity statistics from a BM-Ceta / camera AdornedImage."""
    data = np.asarray(img_obj.data, dtype=np.float64)
    px_nm = None
    try:
        px_nm = float(img_obj.metadata.binary_result.pixel_size.x) * 1e9
    except Exception:
        pass
    dmin = float(data.min()) if data.size else 0.0
    dmax = float(data.max()) if data.size else 0.0
    dmean = float(data.mean()) if data.size else 0.0
    dstd = float(data.std()) if data.size else 0.0
    # BM-Ceta saturates around 240k+ counts (full well 8000 e- * 30 counts/e-); also flag flat max
    p99 = float(np.percentile(data, 99)) if data.size else 0.0
    sat_frac = float(np.mean(data >= 239000.0)) if data.size else 0.0
    return {
        "shape": list(data.shape),
        "dtype": str(np.asarray(img_obj.data).dtype),
        "requested_size": int(size) if isinstance(size, (int, np.integer)) else str(size),
        "exposure_s": float(exposure) if isinstance(exposure, (int, float, np.floating)) else str(exposure),
        "pixel_size_nm": round(px_nm, 4) if px_nm is not None else None,
        "min": round(dmin, 2),
        "mean": round(dmean, 2),
        "std": round(dstd, 2),
        "p99": round(p99, 2),
        "max": round(dmax, 2),
        "contrast": round(dstd / max(dmean, 1e-9), 5),
        "saturated_frac": round(sat_frac, 5),
        "elapsed_s": round(elapsed_s, 3),
    }


def _short_repr(val: Any, limit: int = 120) -> str:
    s = repr(val)
    return s if len(s) <= limit else s[: limit - 3] + "..."


class _SubProxy:
    """Recursive AutoScript proxy that logs mutating calls and image acquisitions."""

    __slots__ = ("_target", "_prefix", "_trace")

    def __init__(self, target: Any, prefix: str, trace: dict[str, Any]) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_prefix", prefix)
        object.__setattr__(self, "_trace", trace)

    def __getattr__(self, name: str) -> Any:
        if name in BANNED_ATTR_NAMES or name.startswith("_"):
            raise PermissionError(f"Blocked attribute access '{self._prefix}.{name}' inside skill.")
        target = object.__getattribute__(self, "_target")
        prefix = object.__getattribute__(self, "_prefix")
        trace = object.__getattribute__(self, "_trace")
        val = getattr(target, name)
        full = f"{prefix}.{name}"

        if callable(val):
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                t0 = time.perf_counter()
                out = val(*args, **kwargs)
                dt = time.perf_counter() - t0
                entry: dict[str, Any] = {
                    "t_s": round(time.perf_counter() - trace["t0"], 3),
                    "op": "call",
                    "path": full,
                    "args": [_short_repr(a) for a in args],
                    "kwargs": {k: _short_repr(v) for k, v in kwargs.items()},
                    "elapsed_s": round(dt, 3),
                }
                if name in {"acquire_camera_image", "acquire_camera_image_advanced"}:
                    if name == "acquire_camera_image_advanced":
                        settings = args[0] if args else kwargs["settings"]
                        size, exp = settings.size, settings.exposure_time
                    else:
                        size = args[1] if len(args) > 1 else kwargs.get("size")
                        exp = args[2] if len(args) > 2 else kwargs.get("exposure_time")
                    img_stat = _summarize_image(out, size, exp, dt)
                    trace["images"].append(img_stat)
                    entry["image"] = img_stat
                    if trace.get("capture_frames"):
                        frames = trace["captured_frames"]
                        max_f = int(trace.get("max_captured_frames", 8))
                        raw_arr = np.asarray(out.data, dtype=np.float32)
                        step = 1
                        if raw_arr.ndim == 2 and not trace["full_resolution"]:
                            step = max(1, min(raw_arr.shape) // 256)
                        thumb = raw_arr[::step, ::step].copy() if raw_arr.ndim == 2 else raw_arr.copy()
                        frame_rec = {
                            "frame_idx": len(trace["images"]) - 1,
                            "t_s": entry["t_s"],
                            "stats": img_stat,
                            "array": thumb,
                        }
                        if len(frames) < max_f:
                            frames.append(frame_rec)
                        else:
                            # Always retain first frames and latest frame for before/after failure inspection.
                            frames[-1] = frame_rec
                trace["calls"].append(entry)
                return out
            return _wrapped

        # Primitive / numpy / AutoScript value structs pass straight through; sub-interfaces stay wrapped.
        if isinstance(val, (int, float, str, bool, bytes, list, tuple, dict, np.ndarray)) or val is None:
            return val
        cls_mod = type(val).__module__ or ""
        if "structures" in cls_mod or "enumerations" in cls_mod:
            return val
        return _SubProxy(val, full, trace)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in BANNED_ATTR_NAMES or name.startswith("_"):
            raise PermissionError(f"Blocked attribute write '{self._prefix}.{name}' inside skill.")
        target = object.__getattribute__(self, "_target")
        prefix = object.__getattribute__(self, "_prefix")
        trace = object.__getattribute__(self, "_trace")
        t0 = time.perf_counter()
        setattr(target, name, value)
        dt = time.perf_counter() - t0
        trace["calls"].append({
            "t_s": round(time.perf_counter() - trace["t0"], 3),
            "op": "set",
            "path": f"{prefix}.{name}",
            "value": _short_repr(value),
            "elapsed_s": round(dt, 3),
        })

    def __iter__(self):
        return iter(object.__getattribute__(self, "_target"))

    def __len__(self) -> int:
        return len(object.__getattribute__(self, "_target"))

    def __getitem__(self, key: Any) -> Any:
        return object.__getattribute__(self, "_target")[key]


class MicroscopeProxy:
    """Runtime sandbox proxy around TemMicroscopeClient: blocks .service / twin.* and records traces."""

    __slots__ = ("_raw_microscope", "_trace")

    def __init__(
        self,
        microscope: Any,
        *,
        capture_frames: bool = False,
        max_captured_frames: int = 8,
        full_resolution: bool = False,
    ) -> None:
        object.__setattr__(self, "_raw_microscope", microscope)
        object.__setattr__(
            self,
            "_trace",
            {
                "t0": time.perf_counter(),
                "calls": [],
                "images": [],
                "capture_frames": bool(capture_frames),
                "max_captured_frames": int(max_captured_frames),
                "full_resolution": full_resolution,
                "captured_frames": [],
            },
        )

    def __getattr__(self, name: str) -> Any:
        if name in BANNED_ATTR_NAMES or name.startswith("_"):
            raise PermissionError(
                f"Delivered skill blocked from accessing microscope.{name} (twin.* / service forbidden)."
            )
        raw = object.__getattribute__(self, "_raw_microscope")
        trace = object.__getattribute__(self, "_trace")
        val = getattr(raw, name)
        return _SubProxy(val, f"m.{name}", trace)

    def __setattr__(self, name: str, value: Any) -> None:
        raise PermissionError(f"Delivered skill cannot mutate microscope.{name} directly.")


def get_proxy_trace(proxy: MicroscopeProxy) -> dict[str, Any]:
    """Read recorded call/image trace from the evaluator side (outside the skill)."""
    trace = object.__getattribute__(proxy, "_trace")
    return {
        "n_calls": len(trace["calls"]),
        "n_images": len(trace["images"]),
        "images": list(trace["images"]),
        "calls": list(trace["calls"]),
    }


def get_captured_frames(proxy: MicroscopeProxy) -> list[dict[str, Any]]:
    """Return recorded BM-Ceta frames captured during a trial (in-memory, outside the skill)."""
    trace = object.__getattribute__(proxy, "_trace")
    return list(trace.get("captured_frames") or [])
