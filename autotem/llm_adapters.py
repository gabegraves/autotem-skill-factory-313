"""Pluggable LLM adapters for AutoTEM Skill Factory ($0 subscription CLIs + hackathon credits + mock).

Supported providers:
  - codex:      `codex exec` ($0 Codex CLI / ChatGPT OAuth; uses CLI default model unless `--model` or `AUTOTEM_CODEX_MODEL` is set)
  - claude-cli: `claude -p` ($0 Claude Code CLI, tool-free; uses CLI default model unless `--model` or `AUTOTEM_CLAUDE_CLI_MODEL` is set)
  - credits:    Explicit hackathon-grant key via HACKATHON_CLAUDE_CREDITS_KEY (plain stdlib HTTP; override via `--model` or `AUTOTEM_CLAUDE_CREDITS_MODEL`)
  - mock:       Deterministic offline adapter for unit testing
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .factory import LLMCallable, LLMReply


def _parse_codex_jsonl_usage(stdout: str) -> tuple[int, int]:
    inp, out = 0, 0
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        usage = ev.get("usage")
        if isinstance(usage, dict):
            inp += int(usage.get("input_tokens", 0) or 0)
            out += int(usage.get("output_tokens", 0) or 0)
    return inp, out


class CodexCLIAdapter:
    """$0 Codex CLI adapter running isolated & ephemeral in an empty temp directory."""

    def __init__(
        self,
        model: str | None = None,
        reasoning_effort: str | None = "high",
        timeout_s: int = 900,
    ) -> None:
        resolved = (model or os.environ.get("AUTOTEM_CODEX_MODEL") or "").strip()
        self.model: str | None = resolved or None
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s

    def _build_cmd(
        self,
        codex_bin: str,
        workdir: str,
        out_file: Path,
        images: list[Path] | None = None,
    ) -> list[str]:
        cmd = [codex_bin, "exec"]
        if self.model:
            cmd.extend(["-m", self.model])
        if self.reasoning_effort:
            cmd.extend(["-c", f"model_reasoning_effort={self.reasoning_effort}"])
        cmd.extend([
            "-s",
            "read-only",
            "--skip-git-repo-check",
            "--ephemeral",
            "-C",
            workdir,
            "-o",
            str(out_file),
            "--json",
        ])
        for img in images or []:
            cmd.extend(["-i", str(img)])
        cmd.append("-")
        return cmd

    def __call__(self, prompt: str, images: list[Path] | None = None) -> LLMReply:
        codex_bin = shutil.which("codex")
        if not codex_bin:
            raise FileNotFoundError("`codex` CLI not found in PATH.")
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="autotem_codex_") as td:
            out_file = Path(td) / "last_msg.txt"
            cmd = self._build_cmd(codex_bin, td, out_file, images=images)
            proc = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=self.timeout_s,
                check=False,
            )
            dt = time.perf_counter() - t0
            text = out_file.read_text(encoding="utf-8") if out_file.exists() else ""
            if proc.returncode != 0 or not text.strip():
                err_tail = (proc.stderr or proc.stdout or "")[-600:]
                raise RuntimeError(
                    f"codex exec failed (rc={proc.returncode}, empty_output={not bool(text.strip())}): {err_tail}"
                )
            in_tok, out_tok = _parse_codex_jsonl_usage(proc.stdout)
            model_tag = self.model or "cli-default"
            effort_tag = self.reasoning_effort or "default"
            return LLMReply(
                text=text,
                model=f"codex:{model_tag}:{effort_tag}",
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_s=round(dt, 3),
            )


class ClaudeCLIAdapter:
    """$0 Claude Code subscription CLI adapter (`claude -p --tools ""`)."""

    def __init__(
        self,
        model: str | None = None,
        effort: str | None = "high",
        timeout_s: int = 900,
    ) -> None:
        resolved = (model or os.environ.get("AUTOTEM_CLAUDE_CLI_MODEL") or "").strip()
        self.model: str | None = resolved or None
        self.effort = effort
        self.timeout_s = timeout_s

    def _build_cmd(self, cli: str) -> list[str]:
        cmd = [cli, "-p"]
        if self.model:
            cmd.extend(["--model", self.model])
        if self.effort:
            cmd.extend(["--effort", self.effort])
        cmd.extend([
            "--tools",
            "",
            "--no-session-persistence",
            "--output-format",
            "json",
        ])
        return cmd

    def __call__(self, prompt: str) -> LLMReply:
        cli = shutil.which("claude")
        if not cli:
            raise FileNotFoundError("`claude` CLI not found in PATH.")
        t0 = time.perf_counter()
        env = dict(os.environ)
        # Never accidentally pass an API key into subscription CLI
        env.pop("ANTHROPIC_API_KEY", None)
        with tempfile.TemporaryDirectory(prefix="autotem_claude_") as td:
            cmd = self._build_cmd(cli)
            proc = subprocess.run(
                cmd,
                input=prompt,
                cwd=td,
                env=env,
                text=True,
                capture_output=True,
                timeout=self.timeout_s,
                check=False,
            )
            dt = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    f"claude CLI failed (rc={proc.returncode}): {proc.stderr[-600:]}"
                )
            raw = proc.stdout.strip()
            text = raw
            in_tok, out_tok = 0, 0
            try:
                payload = json.loads(raw)
                text = str(payload.get("result", raw))
                usage = payload.get("usage") or {}
                in_tok = int(usage.get("input_tokens", 0) or 0) + int(
                    usage.get("cache_read_input_tokens", 0) or 0
                )
                out_tok = int(usage.get("output_tokens", 0) or 0)
            except Exception:
                pass
            model_tag = self.model or "cli-default"
            effort_tag = self.effort or "default"
            return LLMReply(
                text=text,
                model=f"claude-cli:{model_tag}:{effort_tag}",
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_s=round(dt, 3),
            )


class HackathonCreditsHTTPAdapter:
    """Plain stdlib HTTP adapter strictly for explicit hackathon-grant credits key."""

    def __init__(
        self,
        model: str | None = None,
        api_key_env: str = "HACKATHON_CLAUDE_CREDITS_KEY",
        max_tokens: int = 8192,
        timeout_s: int = 240,
    ) -> None:
        self.model = (
            model
            or os.environ.get("AUTOTEM_CLAUDE_CREDITS_MODEL")
            or "claude-sonnet-4-5-20250929"
        ).strip()
        self.api_key_env = api_key_env
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s

    def __call__(self, prompt: str) -> LLMReply:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(
                f"Set {self.api_key_env} to your hackathon-grant credits key before using --provider credits."
            )
        t0 = time.perf_counter()
        body = json.dumps({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=body,
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        blocks = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        usage = data.get("usage") or {}
        return LLMReply(
            text="\n".join(blocks),
            model=f"credits:{self.model}",
            input_tokens=int(usage.get("input_tokens", 0) or 0),
            output_tokens=int(usage.get("output_tokens", 0) or 0),
            latency_s=round(dt, 3),
        )


class MockLLMAdapter:
    """Deterministic offline mock adapter for pre-kickoff unit & pipeline tests."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def __call__(self, prompt: str) -> LLMReply:
        if not self._responses:
            raise RuntimeError("MockLLMAdapter has no configured responses.")
        txt = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return LLMReply(
            text=txt,
            model="mock:deterministic",
            input_tokens=len(prompt) // 4,
            output_tokens=len(txt) // 4,
            latency_s=0.001,
        )


class AntigravityVisionAdapter:
    """Multimodal image analyst adapter for Gemini 4 Neon with clean CLI fallbacks.

    Resolution order (unless pinned via `mode`):
      1. `t3-neon`: T3 Code's sanctioned `T3_ACP_MCP_NODE` bridge -> `antigravity` / `gemini-4-neon`
      2. `agy`: standalone `agy` CLI (when OAuth-authenticated)
      3. `codex-vision`: `codex exec -i <png>` fallback (for laptops / non-T3 shells)
    """

    def __init__(
        self,
        model: str = "gemini-4-neon",
        effort: str = "high",
        fallback_codex_model: str | None = None,
        fallback_effort: str = "medium",
        timeout_s: int = 180,
        mode: str = "auto",
    ) -> None:
        self.model = model
        self.effort = effort
        self.fallback_codex_model = fallback_codex_model
        self.fallback_effort = fallback_effort
        self.timeout_s = timeout_s
        self.mode = mode

    def _run_t3_acp_neon(self, prompt: str, images: list[Path]) -> LLMReply:
        node_bin = os.environ.get("T3_ACP_MCP_NODE", "").strip()
        if not node_bin:
            raise RuntimeError("T3_ACP_MCP_NODE is not set in environment.")
        entrypoint = os.environ.get("T3_ACP_MCP_ENTRYPOINT", "").strip()
        base_cmd = [node_bin] + ([entrypoint] if entrypoint else []) + ["acp-mcp-call"]
        env = dict(os.environ)
        env["ELECTRON_RUN_AS_NODE"] = "1"

        img_lines = "\n".join(f"- {p.resolve()}" for p in images)
        full_task = (
            f"Read these rendered TEM micrograph panel(s) with read_file first:\n{img_lines}\n\n"
            f"{prompt}\n\n"
            "Do not edit any files or run commands. Reply ONLY with the concise visual report."
        )
        req_id = f"autotem-neon-vision-{uuid.uuid4().hex[:10]}"
        payload = {
            "task": full_task,
            "target": {
                "providerInstanceId": "antigravity",
                "model": self.model,
                "options": {"thought_level": self.effort},
            },
            "mode": "wait",
            "timeoutMs": 45000,
            "role": "research",
            "title": f"AutoTEM vision ({images[0].name if images else 'panel'})",
            "clientRequestId": req_id,
        }
        t0 = time.perf_counter()
        proc = subprocess.run(
            base_cmd + ["delegate_task", json.dumps(payload)],
            env=env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=90,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"T3 acp-mcp-call delegate_task failed (rc={proc.returncode}): {proc.stderr[-400:]}")
        data = json.loads(proc.stdout)
        if data.get("isError"):
            raise RuntimeError(f"T3 delegate_task error: {data}")
        sc = data.get("structuredContent") or {}
        task_id = sc.get("taskId")
        deadline = t0 + self.timeout_s
        while sc.get("status") not in ("completed", "failed", "cancelled") and task_id and time.perf_counter() < deadline:
            time.sleep(3.0)
            st_proc = subprocess.run(
                base_cmd + ["task_status", json.dumps({"taskId": task_id})],
                env=env,
                stdin=subprocess.DEVNULL,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )
            if st_proc.returncode == 0 and st_proc.stdout.strip().startswith("{"):
                sc = (json.loads(st_proc.stdout).get("structuredContent") or sc)
        dt = time.perf_counter() - t0
        if sc.get("status") != "completed":
            raise RuntimeError(f"T3 Neon vision task did not complete (status={sc.get('status')!r}): {sc}")
        text = str(sc.get("summary") or "").strip()
        if not text:
            raise RuntimeError("T3 Neon vision task returned empty summary.")
        exec_model = str(sc.get("executedModel") or f"{self.model}-{self.effort}")
        return LLMReply(
            text=text,
            model=f"t3-antigravity:{exec_model}",
            input_tokens=0,
            output_tokens=0,
            latency_s=round(dt, 3),
        )

    def _run_agy(self, prompt: str, images: list[Path]) -> LLMReply:
        agy_bin = shutil.which("agy")
        if not agy_bin:
            raise FileNotFoundError("`agy` CLI not found in PATH.")
        img_dirs = sorted({str(p.resolve().parent) for p in images})
        img_lines = "\n".join(f"- {p.resolve()}" for p in images)
        full_prompt = f"Read these rendered TEM micrograph panel(s) first:\n{img_lines}\n\n{prompt}"
        cmd = [
            agy_bin,
            "--model",
            self.model,
            "--effort",
            self.effort,
            "--mode",
            "plan",
            "--output-format",
            "json",
        ]
        for d in img_dirs:
            cmd.extend(["--add-dir", d])
        cmd.extend(["-p", full_prompt])
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=min(self.timeout_s, 120),
            check=False,
        )
        dt = time.perf_counter() - t0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "Authentication required" in combined or "authentication failed" in combined.lower():
            raise RuntimeError("agy CLI is not authenticated in bare shell.")
        if proc.returncode != 0:
            raise RuntimeError(f"agy failed (rc={proc.returncode}): {combined[-400:]}")
        text = proc.stdout.strip()
        in_tok, out_tok = 0, 0
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    data = json.loads(line)
                    if data.get("status") == "ERROR":
                        raise RuntimeError(str(data.get("error") or "agy JSON ERROR"))
                    text = str(data.get("response") or text)
                    usage = data.get("usage") or {}
                    in_tok = int(usage.get("input_tokens", 0) or 0)
                    out_tok = int(usage.get("output_tokens", 0) or 0)
                    break
                except json.JSONDecodeError:
                    continue
        if not text.strip():
            raise RuntimeError("agy CLI returned empty response.")
        return LLMReply(
            text=text,
            model=f"agy:{self.model}:{self.effort}",
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_s=round(dt, 3),
        )

    def __call__(self, prompt: str, images: list[Path] | None = None) -> LLMReply:
        imgs = [Path(p) for p in (images or []) if Path(p).exists()]
        if self.mode == "t3-neon":
            return self._run_t3_acp_neon(prompt, imgs)
        if self.mode == "agy":
            return self._run_agy(prompt, imgs)
        if self.mode == "auto":
            if os.environ.get("T3_ACP_MCP_NODE"):
                try:
                    return self._run_t3_acp_neon(prompt, imgs)
                except Exception:
                    pass
            if shutil.which("agy"):
                try:
                    return self._run_agy(prompt, imgs)
                except Exception:
                    pass
        codex = CodexCLIAdapter(
            model=self.fallback_codex_model,
            reasoning_effort=self.fallback_effort,
            timeout_s=self.timeout_s,
        )
        return codex(prompt, images=imgs)


def build_llm_adapter(
    provider: str,
    model: str | None = None,
    effort: str = "high",
    timeout_s: int | None = None,
) -> LLMCallable:
    if provider == "codex":
        return CodexCLIAdapter(model=model, reasoning_effort=effort, **({"timeout_s": timeout_s} if timeout_s else {}))
    if provider == "claude-cli":
        return ClaudeCLIAdapter(model=model, effort=effort, **({"timeout_s": timeout_s} if timeout_s else {}))
    if provider == "credits":
        return HackathonCreditsHTTPAdapter(model=model, **({"timeout_s": timeout_s} if timeout_s else {}))
    raise ValueError(f"Unknown provider '{provider}'; expected codex | claude-cli | credits.")


def build_vision_adapter(
    provider: str,
    model: str | None = None,
    effort: str = "high",
    fallback_codex_model: str | None = None,
) -> Any:
    if provider in ("none", "", None):
        return None
    codex_model = fallback_codex_model or (
        model if model and not model.lower().startswith(("gemini", "agy")) else None
    )
    if provider in ("auto", "t3-neon", "agy", "codex-vision"):
        return AntigravityVisionAdapter(
            model=model or "gemini-4-neon",
            effort=effort,
            fallback_codex_model=codex_model,
            mode=provider,
        )
    raise ValueError(f"Unknown vision provider '{provider}'; expected none | auto | t3-neon | agy | codex-vision.")
