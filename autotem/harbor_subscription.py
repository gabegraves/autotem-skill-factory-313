"""Use the same text action format and multimodal history on both subscriptions.

The CLI is only a model transport. Harbor executes all actions in the task container.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import urllib.parse
from typing import Any

ACTION_PROMPT = """
Use the following text protocol for your next turn. The host will run your actions in order.
Write raw Bash, including any multiline scripts, between <run_bash> and </run_bash>.
To see an image, write <view_image>/app/debug/filename.png</view_image>.
You can request multiple actions. Do not escape shell characters or use Markdown fences.
Save a working first implementation early. A progress update does not end the run.
To finish after saving and testing, send a short final answer ending with <finish/> on a line by itself.
Do not include actions in that reply. Only the explicit marker ends the run before the budget expires.
The following input is the conversation so far. Respond only with your next turn.
"""
ACTION = re.compile(r"<(run_bash|view_image)>((?:(?!<\1>).)*?)</\1>", re.DOTALL)


def finish_feedback(text: str, *, saved: bool) -> str | None:
    """An action-free message is often a progress update, even after a draft exists."""
    if "<run_bash>" in text or "<view_image>" in text:
        return "Incomplete action. Close each tool tag and send the action again."
    if not saved:
        return "No skill file found. Use run_bash now to save a working implementation at the requested path."
    if not re.search(r"(?m)^[ \t]*<finish/>\s*\Z", text):
        return "Continue with a tool call or end your final reply with <finish/> on a separate line."
    return None


def is_loopback_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme in ("http", "https") and parsed.hostname in ("127.0.0.1", "localhost", "::1")


def _history(messages: list[dict]) -> list[dict]:
    parts = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, list):
            parts.extend(content)
        else:
            parts.append({"type": "text", "text": f"\n[{msg['role']}]\n{content}\n"})
    return parts


def _claude_part(part: dict) -> dict:
    if part["type"] == "text":
        return part
    prefix, data = part["image_url"]["url"].split(",", 1)
    if prefix != "data:image/png;base64":
        raise ValueError("expected an inline PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


async def _claude(model, system, parts, effort, timeout):
    env = {k: os.environ[k] for k in ("HOME", "PATH", "USER") if k in os.environ}
    env.update(ENABLE_CLAUDEAI_MCP_SERVERS="false", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    message = {"role": "user", "content": [_claude_part(p) for p in parts]}
    payload = json.dumps({"type": "user", "message": message}) + "\n"
    # The caller's TMPDIR may be inside a repository with project instructions.
    with tempfile.TemporaryDirectory(dir="/tmp") as cwd:
        proc = await asyncio.create_subprocess_exec(
            "claude",
            "-p",
            "--model",
            model,
            "--effort",
            effort,
            "--system-prompt",
            system,
            "--setting-sources",
            "local",
            "--tools",
            "",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--no-session-persistence",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(payload.encode()), timeout)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
    if proc.returncode:
        # Classify errors without copying prompts or credentials into Harbor logs.
        error = re.search(
            rb"(?i)\b(429|5\d\d|overloaded|rate limit|ECONNRESET|ETIMEDOUT)\b", stderr + stdout[-1024:]
        )
        if error:
            raise ConnectionError(f"Claude transient error: {error[0].decode()}")
        raise RuntimeError(f"Claude CLI exited with status {proc.returncode}")
    events = [json.loads(line) for line in stdout.splitlines() if line]
    init = next((x for x in events if x.get("subtype") == "init"), None)
    if not init or any(init.get(k) for k in ("tools", "skills", "mcp_servers")):
        raise RuntimeError("Claude did not start in tool-free mode")
    result = events[-1]
    if result.get("type") != "result" or result.get("is_error"):
        raise RuntimeError(f"Claude subscription request failed ({result.get('subtype')})")
    if set(result["modelUsage"]) != {model}:
        raise RuntimeError(f"Expected {model}, received {list(result['modelUsage'])}")
    usage = result["usage"]
    return result["result"], {
        "prompt_tokens": sum(
            usage.get(k, 0)
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        ),
        "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
        "completion_tokens": usage["output_tokens"],
    }


async def subscription_turn(
    client, messages: list[dict], model: str, base: str, effort: str, timeout: float
) -> dict[str, Any]:
    system = messages[0]["content"]
    parts = _history(messages[1:])
    if model.startswith("claude-"):
        text, usage = await _claude(model, system, parts, effort, timeout)
    else:
        response = await client.post(
            f"{base}/chat/completions",
            timeout=timeout,
            json={
                "model": model,
                "reasoning_effort": effort,
                "messages": [messages[0], {"role": "user", "content": parts}],
            },
        )
        response.raise_for_status()
        data = response.json()
        if data.get("model") != model:
            raise RuntimeError(f"Expected {model}, received {data.get('model')}")
        text, usage = data["choices"][0]["message"]["content"], data["usage"]
    calls = []
    for name, value in ACTION.findall(text):
        args = {"command" if name == "run_bash" else "path": value.strip()}
        calls.append(
            {
                "id": f"call_{len(messages)}_{len(calls)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    return {
        "choices": [
            {
                "message": {"content": text, "tool_calls": calls},
                "finish_reason": "tool_calls" if calls else "stop",
            }
        ],
        "usage": usage,
    }
