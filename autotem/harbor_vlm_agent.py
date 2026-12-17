"""Minimal, neutral, zero-host-context Harbor 0.28.0 VLM+bash agent (`VLMTemAgent`).

Ported from Project 3.2's clean-room `VLMSemAgent` pattern to enable strict,
apples-to-apples comparisons across frontier models (e.g. Claude Fable 5.2,
GPT-6.3 Astra, local vLLM VLMs) inside the isolated non-root Challenge 3.13
Harbor container (`HOME=/home/agent`, zero host `AGENTS.md`/`CLAUDE.md`, zero
host skills, zero simulator source, separate no-network verifier).

Tools exposed to every model identically:
  1. `run_bash(command, timeout_sec)`: run shell commands inside `/app`
     (`tem-dev-probe`, `tem-dev-eval`, Python/NumPy/SciPy/scikit-image, write `/app/skills/<task>.py`).
  2. `view_image(path)`: download a saved PNG micrograph/figure from `/app/debug/...`
     inside the container and inject it as a multimodal image observation.

Writes full ATIF-v1.6 `trajectory.json` and `viewed_frames/*.png` to `logs_dir`.
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import shlex
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import httpx
from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .harbor_subscription import ACTION, ACTION_PROMPT, finish_feedback, subscription_turn

SYSTEM_PROMPT_TEMPLATE = """\
You are an autonomous electron microscopy and scientific Python engineer working inside a clean Linux workspace (`/app`).

Your goal is to build, test, and refine a fast, physically grounded, **zero-LLM Python microscopy skill** saved at the exact path named in the task brief (`/app/skills/<task>.py`).

You have two tools:
1. `run_bash(command, timeout_sec)`: execute a shell command inside `/app`. Read `/app/autoscript_contract.md` first, inspect behavior with `tem-dev-probe /app/probe.py --seed 1 --out-dir /app/debug`, and evaluate your skill on development seeds with `tem-dev-eval /app/skills/<task>.py --seeds 1 2 --workers 2` (then all 6 dev seeds with `--workers 3`).
2. `view_image(path)`: visually inspect a PNG micrograph or diagnostic plot saved inside the container (e.g. `/app/debug/fig.png`).

Rules:
- Respect the Stage-0 compliance rules strictly: AutoScript TEM client + pure Python (`numpy`, `scipy`, `scikit-image`, `PIL`). Zero LLM calls, zero network calls, zero `twin.*` or `.service` access, zero `subprocess`/`eval`/`exec`.
- Budget: {wall_timeout_sec} s wall clock and {max_turns} agent turns.
- Start with a quick 1-seed probe or 2-seed smoke test before running all 6 dev seeds.
- Measure physical observables directly (defocus curves, tilt shifts, diffraction/pupil geometry, pixel scales, illumination levels) rather than hardcoding constants to dev seeds — your final `/app/skills/<task>.py` will be graded on unseen held-out validation seeds in a separate no-network verifier container.
- Optimize both pass rate (target 6/6 on dev seeds) and execution speed (`score = pass_rate / (1 + mean_seconds / 300)`), restore microscope state cleanly on exit, and stop as soon as your verified skill at `/app/skills/<task>.py` passes 6/6 dev seeds cleanly and quickly.
"""

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a bash command inside /app in the isolated TEM skill-factory container.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Command timeout in seconds (default 240, max 360).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "Visually inspect a PNG micrograph or diagnostic plot saved inside the container (e.g. /app/debug/frame.png).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to PNG inside the container."},
                },
                "required": ["path"],
            },
        },
    },
]


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


def _truncate(text: str, limit: int = 10000) -> str:
    if len(text) <= limit:
        return text
    return text[: limit // 2] + f"\n...[truncated {len(text) - limit} chars]...\n" + text[-(limit // 2) :]


_PGRP_RUNNER = (
    "import os, signal, subprocess, sys, time\n"
    "t = float(sys.argv[1])\n"
    "cmd = sys.argv[2]\n"
    # A login shell resets PATH and hides the task's scientific Python environment.
    "p = subprocess.Popen(['bash', '-c', cmd], start_new_session=True)\n"
    "rc = 0\n"
    "try:\n"
    "    rc = p.wait(timeout=t)\n"
    "except subprocess.TimeoutExpired:\n"
    "    try:\n"
    "        os.killpg(p.pid, signal.SIGTERM)\n"
    "    except ProcessLookupError:\n"
    "        pass\n"
    "    try:\n"
    "        p.wait(timeout=5)\n"
    "        rc = 124\n"
    "    except subprocess.TimeoutExpired:\n"
    "        try:\n"
    "            os.killpg(p.pid, signal.SIGKILL)\n"
    "        except ProcessLookupError:\n"
    "            pass\n"
    "        p.wait()\n"
    "        rc = 137\n"
    "finally:\n"
    "    try:\n"
    "        os.killpg(p.pid, signal.SIGTERM)\n"
    "        time.sleep(0.15)\n"
    "        os.killpg(p.pid, signal.SIGKILL)\n"
    "    except ProcessLookupError:\n"
    "        pass\n"
    "sys.exit(rc)\n"
)


def _wrap_pgrp_command(cmd: str, timeout: int) -> str:
    return f"python3 -c {shlex.quote(_PGRP_RUNNER)} {int(timeout)} {shlex.quote(cmd)}"


class VLMTemAgent(BaseAgent):
    """Clean-room multimodal tool-calling Harbor agent for Challenge 3.13 skill synthesis."""

    capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(
        atif=True,
        base_url=True,
        reasoning_effort=True,
    )
    _RETRYABLE_HTTP_STATUS: ClassVar[frozenset[int]] = frozenset({429, 500, 502, 503, 504, 520, 522, 524, 529})
    _RETRY_BACKOFF_S: ClassVar[tuple[float, ...]] = (2.0, 4.0, 8.0, 16.0)

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        base_url: str | None = None,
        api_base: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        reasoning_effort: str | None = "high",
        max_turns: int = 25,
        max_tokens: int = 16384,
        temperature: float | None = None,
        allow_images: bool = True,
        transport: str = "openai_http",
        image_format: str = "chat",
        request_timeout_sec: float = 300.0,
        wall_timeout_sec: float = 840.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.api_base = (base_url or api_base or os.environ.get("AUTOTEM_AGENT_API_BASE") or "http://127.0.0.1:49390/v1").rstrip("/")
        self.api_key_env = api_key_env
        self.reasoning_effort = reasoning_effort
        self.max_turns = int(max_turns)
        self.max_tokens = int(max_tokens)
        self.temperature = temperature
        self.allow_images = bool(allow_images)
        self.transport = str(transport)
        if self.transport == "subscription" and self._model_id().startswith("claude-"):
            self.api_base = "claude-cli"
        self.image_format = str(image_format)
        self.request_timeout_sec = float(request_timeout_sec)
        self.wall_timeout_sec = float(wall_timeout_sec)

    @staticmethod
    def name() -> str:
        return "vlm-tem-agent"

    def version(self) -> str:
        return "0.2.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    def _model_id(self) -> str:
        raw = self.model_name or "openai/gpt-6.3-astra"
        return raw.split("/", 1)[1] if "/" in raw else raw

    def _active_tools(self) -> list[dict[str, Any]]:
        if self.allow_images:
            return TOOLS_SCHEMA
        return [t for t in TOOLS_SCHEMA if (t.get("function") or {}).get("name") != "view_image"]

    def _render_system_prompt(self) -> str:
        prompt = SYSTEM_PROMPT_TEMPLATE.format(
            wall_timeout_sec=round(self.wall_timeout_sec),
            max_turns=self.max_turns,
        )
        if not self.allow_images:
            prompt += "\nNote: Direct image viewing is disabled; inspect saved PNGs in `/app/debug/` quantitatively with Python.\n"
        if self.transport == "subscription":
            prompt += ACTION_PROMPT
        return prompt

    @staticmethod
    def _parse_retry_after(raw: str | None) -> float | None:
        if not raw:
            return None
        try:
            val = float(raw.strip())
        except ValueError:
            return None
        return min(val, 30.0) if (math.isfinite(val) and val > 0.0) else None

    async def _call_llm(self, client: httpx.AsyncClient, messages: list[dict[str, Any]]) -> dict[str, Any]:
        if self.transport == "litellm":
            import litellm

            model_str = self.model_name or self._model_id()
            kw: dict[str, Any] = {
                "model": model_str,
                "messages": messages,
                "tools": self._active_tools(),
                "tool_choice": "auto",
                "max_tokens": self.max_tokens,
                "timeout": self.request_timeout_sec,
                "num_retries": 4,
                "parallel_tool_calls": True,
            }
            if model_str.lower().startswith("anthropic/"):
                kw["cache_control"] = {"type": "ephemeral"}
            if self.temperature is not None:
                kw["temperature"] = self.temperature
            if self.reasoning_effort:
                kw["reasoning_effort"] = self.reasoning_effort
            api_key = os.environ.get(self.api_key_env)
            if api_key:
                kw["api_key"] = api_key
            res = await litellm.acompletion(**kw)
            return res.model_dump() if hasattr(res, "model_dump") else dict(res)

        payload: dict[str, Any] = {
            "model": self._model_id(),
            "messages": messages,
            "tools": self._active_tools(),
            "tool_choice": "auto",
            "max_tokens": self.max_tokens,
            "parallel_tool_calls": True,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        max_retries = len(self._RETRY_BACKOFF_S)
        for attempt in range(max_retries + 1):
            try:
                if self.transport == "subscription":
                    turn = await subscription_turn(client, messages, self._model_id(), self.api_base,
                                                   self.reasoning_effort, self.request_timeout_sec)
                    turn["retries"] = attempt
                    return turn
                r = await client.post(
                    f"{self.api_base}/chat/completions",
                    json=payload,
                    timeout=self.request_timeout_sec,
                )
            except httpx.HTTPStatusError as exc:
                r = exc.response
            except (httpx.TransportError, ConnectionError, TimeoutError) as exc:
                if attempt < max_retries:
                    await asyncio.sleep(self._RETRY_BACKOFF_S[attempt])
                    continue
                raise RuntimeError(f"LLM transport error from {self.api_base}: {exc}") from exc

            if (r.status_code in self._RETRYABLE_HTTP_STATUS or r.status_code >= 500) and attempt < max_retries:
                ra = self._parse_retry_after(r.headers.get("retry-after"))
                await asyncio.sleep(ra if ra is not None else self._RETRY_BACKOFF_S[attempt])
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"LLM HTTP {r.status_code} from {self.api_base}")
            return r.json()
        raise RuntimeError(f"LLM request exhausted retries at {self.api_base}")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        api_key = os.environ.get(self.api_key_env) or os.environ.get("OPENAI_API_KEY") or "codex-oauth-local"
        headers = {} if self.transport == "subscription" else {
            "Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
        }

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        frames_out = self.logs_dir / "viewed_frames"
        frames_out.mkdir(parents=True, exist_ok=True)

        destination = re.search(r"/app/skills/[A-Za-z0-9_]+\.py\b", instruction)
        if self.transport == "subscription" and not destination:
            raise ValueError("Expected a skill path in the task instruction")
        sys_prompt = self._render_system_prompt()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": instruction},
        ]
        atif_steps: list[dict[str, Any]] = [
            {"step_id": 1, "timestamp": _iso_now(), "source": "system", "message": sys_prompt},
            {"step_id": 2, "timestamp": _iso_now(), "source": "user", "message": instruction},
        ]
        step_id = 2
        total_in = 0
        total_out = 0
        total_cache = 0
        total_reasoning = 0
        length_truncations = 0
        viewed_count = 0
        turns_used = 0
        run_start = time.monotonic()
        deadline = run_start + self.wall_timeout_sec
        timed_out = False

        def _budget_footer(turn_idx: int) -> str:
            wall_left = max(0.0, self.wall_timeout_sec - (time.monotonic() - run_start))
            turns_left = max(0, self.max_turns - turn_idx)
            alert = ""
            if turns_left <= 3 or wall_left <= 90.0:
                alert = " | URGENT: verify your best skill is saved at /app/skills/<task>.py and passes Stage-0 compliance NOW."
            return f"\n[budget] turn={turn_idx}/{self.max_turns} wall_left={wall_left:.0f}s{alert}"

        def _flush_trajectory() -> None:
            final_extra = {"budget_exhausted": timed_out}
            if total_reasoning:
                final_extra["total_reasoning_tokens"] = total_reasoning
            if length_truncations:
                final_extra["length_truncations"] = length_truncations
            trajectory = {
                "schema_version": "ATIF-v1.6",
                "session_id": self.session_id or f"vlm-tem-{int(time.time())}",
                "agent": {
                    "name": self.name(),
                    "version": self.version(),
                    "model_name": self._model_id(),
                    "tool_definitions": self._active_tools(),
                    "extra": {
                        "transport": self.transport,
                        "reasoning_effort": self.reasoning_effort,
                        "api_base": self.api_base if self.transport != "litellm" else "litellm",
                        "images_viewed": viewed_count,
                        "clean_room_no_host_rules": True,
                    },
                },
                "steps": atif_steps,
                "final_metrics": {
                    "total_prompt_tokens": total_in,
                    "total_completion_tokens": total_out,
                    "total_cached_tokens": total_cache,
                    "total_steps": len(atif_steps),
                    **({"extra": final_extra} if final_extra else {}),
                },
            }
            (self.logs_dir / "trajectory.json").write_text(json.dumps(trajectory, indent=2) + "\n", encoding="utf-8")

        _flush_trajectory()
        try:
            async with httpx.AsyncClient(headers=headers) as client:
                for turn in range(1, self.max_turns + 1):
                    if time.monotonic() >= deadline:
                        timed_out = True
                        break
                    turns_used = turn
                    t0 = time.monotonic()
                    # Leave Harbor time to collect the file even if a final turn stalls.
                    limit = asyncio.timeout(deadline - t0)
                    try:
                        async with limit:
                            resp = await self._call_llm(client, messages)
                    except TimeoutError:
                        if not limit.expired():
                            raise
                        timed_out = True
                        break
                    latency_s = round(time.monotonic() - t0, 3)

                    choice = (resp.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    usage = resp.get("usage") or {}
                    in_tok = int(usage.get("prompt_tokens") or 0)
                    out_tok = int(usage.get("completion_tokens") or 0)
                    prompt_details = usage.get("prompt_tokens_details") or {}
                    cache_tok = int(
                        prompt_details.get("cached_tokens")
                        or usage.get("cache_read_input_tokens")
                        or 0
                    )
                    comp_details = usage.get("completion_tokens_details") or {}
                    reasoning_tok_raw = comp_details.get("reasoning_tokens")
                    reasoning_tok = int(reasoning_tok_raw) if reasoning_tok_raw is not None else None
                    total_in += in_tok
                    total_out += out_tok
                    total_cache += cache_tok
                    if reasoning_tok is not None:
                        total_reasoning += reasoning_tok

                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or None
                    reasoning_details = msg.get("reasoning_details") or None
                    thinking_blocks = msg.get("thinking_blocks") or None
                    if not reasoning and isinstance(thinking_blocks, list):
                        tb_parts = [b.get("thinking") for b in thinking_blocks if isinstance(b, dict) and b.get("thinking")]
                        if tb_parts:
                            reasoning = "\n".join(str(p) for p in tb_parts)
                    if not reasoning and isinstance(reasoning_details, list):
                        summary_parts = [
                            d.get("text") or d.get("summary")
                            for d in reasoning_details
                            if isinstance(d, dict) and d.get("type") in ("reasoning.summary", "summary_text")
                        ]
                        joined = "\n".join(str(p) for p in summary_parts if p)
                        if joined:
                            reasoning = joined
                    tool_calls = msg.get("tool_calls") or []

                    assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
                    if tool_calls:
                        assistant_msg["tool_calls"] = tool_calls
                    if reasoning and self.transport != "litellm":
                        assistant_msg["reasoning_content"] = reasoning
                    if reasoning_details:
                        assistant_msg["reasoning_details"] = reasoning_details
                    if thinking_blocks:
                        assistant_msg["thinking_blocks"] = thinking_blocks
                    messages.append(assistant_msg)
                    if self.transport == "subscription":
                        # Keep raw text for the next turn. ATIF records each action separately.
                        content = ACTION.sub("", content).strip()

                    step_id += 1
                    atif_tool_calls = []
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        try:
                            parsed_args = json.loads(fn.get("arguments") or "{}")
                        except (json.JSONDecodeError, TypeError):
                            parsed_args = {"raw": fn.get("arguments")}
                        atif_tool_calls.append(
                            {
                                "tool_call_id": tc.get("id", f"call_{turn}"),
                                "function_name": fn.get("name", ""),
                                "arguments": parsed_args,
                            }
                        )

                    finish_reason = choice.get("finish_reason")
                    if finish_reason == "length":
                        length_truncations += 1
                    step_extra: dict[str, Any] = {
                        "latency_s": latency_s,
                        "finish_reason": finish_reason,
                        "transport_retries": resp.get("retries", 0),
                    }
                    if reasoning_tok is not None:
                        step_extra["reasoning_tokens"] = reasoning_tok
                    step_metrics: dict[str, Any] = {
                        "prompt_tokens": in_tok,
                        "completion_tokens": out_tok,
                        "cached_tokens": cache_tok,
                        "extra": step_extra,
                    }

                    if not tool_calls:
                        atif_steps.append(
                            {
                                "step_id": step_id,
                                "timestamp": _iso_now(),
                                "source": "agent",
                                "model_name": self._model_id(),
                                "message": content,
                                **({"reasoning_content": reasoning} if reasoning else {}),
                                "metrics": step_metrics,
                            }
                        )
                        _flush_trajectory()
                        feedback = None
                        if finish_reason == "length":
                            feedback = "Your previous response reached the output limit. Call a tool now."
                        elif self.transport == "subscription":
                            path = shlex.quote(destination.group())
                            check = await environment.exec(
                                f"test -f {path} && test -s {path} && test ! -L {path}", timeout_sec=10
                            )
                            feedback = finish_feedback(content, saved=check.return_code == 0)
                            step_extra["explicit_finish"] = feedback is None
                        if feedback is None or turn >= self.max_turns:
                            break
                        reminder = feedback + _budget_footer(turn)
                        messages.append({"role": "user", "content": reminder})
                        step_id += 1
                        atif_steps.append({
                            "step_id": step_id,
                            "timestamp": _iso_now(),
                            "source": "user",
                            "message": reminder,
                        })
                        _flush_trajectory()
                        continue

                    pending_step = {
                        "step_id": step_id,
                        "timestamp": _iso_now(),
                        "source": "agent",
                        "model_name": self._model_id(),
                        "message": content,
                        **({"reasoning_content": reasoning} if reasoning else {}),
                        "tool_calls": atif_tool_calls,
                        "observation": {
                            "results": [
                                {"source_call_id": tc["tool_call_id"], "content": "[in_progress]"}
                                for tc in atif_tool_calls
                            ]
                        },
                        "metrics": step_metrics,
                    }
                    atif_steps.append(pending_step)
                    _flush_trajectory()

                    obs_results: list[dict[str, Any]] = []
                    pending_image_user_parts: list[dict[str, Any]] = []
                    exec_durations_s: list[float] = []

                    for tc in tool_calls:
                        tc_id = tc.get("id", f"call_{turn}")
                        if deadline - time.monotonic() < 1:
                            timed_out = True
                            obs_results.append({"source_call_id": tc_id, "content": "Budget exhausted before action."})
                            continue
                        fn = tc.get("function") or {}
                        fn_name = fn.get("name", "")
                        args_error: str | None = None
                        try:
                            parsed = json.loads(fn.get("arguments") or "{}")
                            if not isinstance(parsed, dict):
                                args_error = f"Tool arguments must be a JSON object (got {type(parsed).__name__})"
                                args: dict[str, Any] = {}
                            else:
                                args = parsed
                        except (json.JSONDecodeError, TypeError) as exc:
                            args_error = f"Malformed JSON arguments for {fn_name}: {exc}"
                            args = {}

                        if args_error is not None:
                            out_text = f"ERROR: {args_error}" + _budget_footer(turn)
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_text})
                            obs_results.append({"source_call_id": tc_id, "content": out_text})
                            continue

                        if fn_name == "run_bash":
                            raw_cmd = args.get("command")
                            raw_timeout = args.get("timeout_sec")
                            if not isinstance(raw_cmd, str) or not raw_cmd.strip():
                                out_text = "ERROR: run_bash requires a non-empty string 'command' argument." + _budget_footer(turn)
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_text})
                                obs_results.append({"source_call_id": tc_id, "content": out_text})
                                continue
                            try:
                                timeout = 240 if raw_timeout is None else min(360, max(5, int(raw_timeout)))
                            except (ValueError, TypeError):
                                timeout = 240
                            timeout = min(timeout, max(1, int(deadline - time.monotonic())))
                            wrapped_cmd = _wrap_pgrp_command(raw_cmd, timeout)
                            t_exec = time.monotonic()
                            try:
                                res = await environment.exec(wrapped_cmd, timeout_sec=timeout + 15)
                                exec_durations_s.append(round(time.monotonic() - t_exec, 3))
                                status_note = ""
                                if res.return_code == 124:
                                    status_note = f"\n[harbor] command timed out after {timeout}s"
                                elif res.return_code == 137:
                                    status_note = f"\n[harbor] command force-killed after {timeout}s timeout"
                                raw_out = f"exit_code={res.return_code}\nstdout:\n{res.stdout or ''}\nstderr:\n{res.stderr or ''}{status_note}"
                                out_text = _truncate(raw_out) + _budget_footer(turn)
                            except (RuntimeError, TimeoutError, OSError) as exc:
                                exec_durations_s.append(round(time.monotonic() - t_exec, 3))
                                out_text = f"exit_code=124\nstdout:\n\nstderr:\nCommand execution failed/timed out: {exc}" + _budget_footer(turn)
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_text})
                            obs_results.append({"source_call_id": tc_id, "content": out_text})

                        elif fn_name == "view_image":
                            raw_path_arg = args.get("path")
                            if not isinstance(raw_path_arg, str) or not raw_path_arg.strip():
                                out_text = "ERROR: view_image requires a non-empty string 'path' argument." + _budget_footer(turn)
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_text})
                                obs_results.append({"source_call_id": tc_id, "content": out_text})
                                continue
                            cpath = raw_path_arg.strip()
                            try:
                                with tempfile.TemporaryDirectory() as td:
                                    local_tmp = Path(td) / "img.png"
                                    await environment.download_file(cpath, local_tmp)
                                    raw_png = local_tmp.read_bytes()
                                viewed_count += 1
                                saved = frames_out / f"turn{turn:02d}_img{viewed_count:02d}.png"
                                saved.write_bytes(raw_png)
                                b64 = base64.b64encode(raw_png).decode("ascii")
                                tool_ack = f"Loaded image {cpath} ({len(raw_png)} bytes)." + _budget_footer(turn)
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_ack})
                                if self.image_format == "responses":
                                    pending_image_user_parts.append({"type": "input_text", "text": f"Image from {cpath}:"})
                                    pending_image_user_parts.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})
                                else:
                                    pending_image_user_parts.append({"type": "text", "text": f"Image from {cpath}:"})
                                    pending_image_user_parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                                obs_results.append(
                                    {
                                        "source_call_id": tc_id,
                                        "content": [
                                            {"type": "text", "text": tool_ack},
                                            {"type": "image", "source": {"media_type": "image/png", "path": f"viewed_frames/{saved.name}"}},
                                        ],
                                    }
                                )
                            except (OSError, RuntimeError, ValueError) as exc:
                                err_txt = f"Failed to read image {cpath}: {exc}" + _budget_footer(turn)
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_txt})
                                obs_results.append({"source_call_id": tc_id, "content": err_txt})
                        else:
                            err_txt = f"Unknown tool: {fn_name}" + _budget_footer(turn)
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_txt})
                            obs_results.append({"source_call_id": tc_id, "content": err_txt})

                    if pending_image_user_parts:
                        messages.append({"role": "user", "content": pending_image_user_parts})
                    if exec_durations_s:
                        step_extra["exec_durations_s"] = exec_durations_s
                        step_extra["exec_total_s"] = round(sum(exec_durations_s), 3)
                    pending_step["observation"] = {"results": obs_results}
                    _flush_trajectory()
        finally:
            context.n_input_tokens = total_in
            context.n_output_tokens = total_out
            context.n_cache_tokens = total_cache
            context.metadata = {
                "transport": self.transport,
                "api_base": self.api_base if self.transport != "litellm" else "litellm",
                "reasoning_effort": self.reasoning_effort,
                "turns_used": turns_used,
                "images_viewed": viewed_count,
                "clean_room_no_host_rules": True,
            }
            _flush_trajectory()
