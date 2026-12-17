"""Clean multi-port EDMORE TEM twin server manager (Python and browser-backed engines)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .paths import EDMORE_DIR, TALOS_TWIN_DIR, ensure_vendor_paths

EngineMode = Literal["python", "chrome"]


def is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def wait_tcp_open(port: int, timeout_s: float = 20.0, host: str = "127.0.0.1") -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.1)
    return False


@dataclass
class TwinStartupInfo:
    engine: EngineMode
    port: int
    link_port: int
    workbench_port: int | None
    boot_seconds: float
    instrument_name: str
    log_path: str | None


class TwinServer:
    """Context manager launching an isolated EDMORE TEM twin with guaranteed teardown."""

    def __init__(
        self,
        engine: EngineMode = "python",
        port: int = 7524,
        link_port: int = 8777,
        workbench_port: int = 8780,
        lean: bool = True,
        wave_cache: bool = True,
        log_dir: Path | str | None = None,
        startup_timeout_s: float = 45.0,
    ) -> None:
        if engine not in ("python", "chrome"):
            raise ValueError(f"Unsupported engine '{engine}'; expected 'python' or 'chrome'.")
        self.engine: EngineMode = engine
        self.port = port
        self.link_port = link_port
        self.workbench_port = workbench_port if engine == "chrome" else None
        self.lean = lean
        self.wave_cache = wave_cache
        self.log_dir = Path(log_dir) if log_dir else None
        self.startup_timeout_s = startup_timeout_s

        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fp: io.BufferedWriter | None = None
        self._log_path: Path | None = None
        self._pw = None
        self._browser = None
        self._page = None
        self.startup_info: TwinStartupInfo | None = None

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["EDMORE"] = str(EDMORE_DIR)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["TEM_TWIN_LINK"] = str(self.link_port)
        env["TEM_TWIN_PORT"] = str(self.port)
        if self.lean:
            env["TEM_TWIN_LEAN"] = "1"
        if self.wave_cache:
            env["TEM_TWIN_WAVE_CACHE"] = "1"
        # Ensure we never silently inherit TEM_TWIN_FAST for benchmarks
        env.pop("TEM_TWIN_FAST", None)
        return env

    def start(self) -> TwinStartupInfo:
        ensure_vendor_paths()
        ports_to_check = [self.port, self.link_port]
        if self.workbench_port is not None:
            ports_to_check.append(self.workbench_port)
        busy = [p for p in ports_to_check if not is_port_free(p)]
        if busy:
            raise RuntimeError(f"Cannot start TEM twin: ports already in use: {busy}")

        t0 = time.perf_counter()
        cmd = [
            sys.executable,
            "-m",
            "tem_twin3",
            "--port",
            str(self.port),
            "--link-port",
            str(self.link_port),
            "--no-browser",
        ]
        if self.engine == "python":
            cmd.extend(["--engine", "python", "--no-workbench"])
        else:
            cmd.extend(["--engine", "page", "--workbench-port", str(self.workbench_port)])

        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = self.log_dir / f"tem_twin_{self.engine}_{self.port}.log"
            self._log_fp = open(self._log_path, "wb")
            stdout_target = self._log_fp
        else:
            stdout_target = subprocess.DEVNULL

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(TALOS_TWIN_DIR),
            env=self._build_env(),
            stdout=stdout_target,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        try:
            if not wait_tcp_open(self.port, timeout_s=self.startup_timeout_s):
                raise TimeoutError(f"TEM twin AutoScript port {self.port} did not open.")

            if self.engine == "chrome":
                assert self.workbench_port is not None
                if not wait_tcp_open(self.workbench_port, timeout_s=self.startup_timeout_s):
                    raise TimeoutError(
                        f"TEM twin workbench port {self.workbench_port} did not open."
                    )
                from playwright.sync_api import sync_playwright

                self._pw = sync_playwright().start()
                mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
                if Path("/usr/bin/google-chrome").exists() or mac_chrome.exists():
                    self._browser = self._pw.chromium.launch(channel="chrome", headless=True)
                else:
                    self._browser = self._pw.chromium.launch(headless=True)
                self._page = self._browser.new_page()
                twin_url = f"http://127.0.0.1:{self.workbench_port}/twin?link={self.link_port}"
                self._page.goto(
                    twin_url,
                    wait_until="domcontentloaded",
                    timeout=30_000,
                )

            instrument_name = self._wait_autoscript_ready()
            dt = time.perf_counter() - t0
            self.startup_info = TwinStartupInfo(
                engine=self.engine,
                port=self.port,
                link_port=self.link_port,
                workbench_port=self.workbench_port,
                boot_seconds=round(dt, 3),
                instrument_name=instrument_name,
                log_path=str(self._log_path) if self._log_path else None,
            )
            return self.startup_info
        except Exception:
            self.stop()
            raise

    def _wait_autoscript_ready(self) -> str:
        from autoscript_tem_microscope_client import TemMicroscopeClient

        deadline = time.perf_counter() + self.startup_timeout_s
        last_err: Exception | None = None
        while time.perf_counter() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError(f"tem_twin3 exited early with code {self._proc.returncode}")
            m = TemMicroscopeClient()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    m.connect("127.0.0.1", self.port)
                cfg = m.service.autoscript.server.configuration
                metrics_raw = cfg.get_value("twin.metrics")
                json.loads(metrics_raw)
                inst_raw = cfg.get_value("twin.instrument")
                inst_name = json.loads(inst_raw).get("name", "unknown")
                with contextlib.redirect_stdout(io.StringIO()):
                    m.disconnect()
                return str(inst_name)
            except Exception as exc:
                last_err = exc
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        m.disconnect()
                except Exception:
                    pass
                time.sleep(0.25)
        raise TimeoutError(
            f"TEM twin on port {self.port} never became ready (last error: {last_err})"
        )

    def stop(self) -> None:
        if self._page is not None:
            try:
                self._page.close()
            except Exception:
                pass
            self._page = None
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:
                pass
            self._pw = None
        if self._proc is not None:
            try:
                pgid = os.getpgid(self._proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                self._proc.wait(timeout=4.0)
            except Exception:
                try:
                    pgid = os.getpgid(self._proc.pid)
                    os.killpg(pgid, signal.SIGKILL)
                    self._proc.wait(timeout=2.0)
                except Exception:
                    pass
            self._proc = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None

    def __enter__(self) -> TwinServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
