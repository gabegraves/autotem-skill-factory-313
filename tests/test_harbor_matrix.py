import asyncio
import json
from collections import Counter

import pytest

from autotem.harbor_subscription import subscription_turn
from scripts.run_harbor_matrix import MODELS, schedule


def test_matrix_is_balanced_with_unique_jobs():
    tasks = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
    jobs = list(schedule("test", tasks))
    assert len({name for name, _, _ in jobs}) == len(jobs) == 60
    assert Counter((m, t) for _, m, t in jobs) == {(m, t): 3 for m in MODELS for t in tasks}


def test_subscription_turn_preserves_multiline_commands_and_rejects_model_swaps():
    class Client:
        async def post(self, url, timeout, json):
            assert json["messages"][1]["content"][1]["text"].strip() == "[tool]\nexit_code=0"
            return self

        def raise_for_status(self):
            pass

        def json(self):
            text = "I will use <run_bash> for this.\n<run_bash>cat <<'X'\n1 < 2\nX\n</run_bash><view_image>/app/a.png</view_image>"
            return {"model": "requested", "choices": [{"message": {"content": text}}], "usage": {}}

    messages = [
        {"role": "system", "content": "test"},
        {"role": "user", "content": "task"},
        {"role": "tool", "content": "exit_code=0"},
    ]
    result = asyncio.run(subscription_turn(Client(), messages, "requested", "test", "high", 2))
    calls = result["choices"][0]["message"]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["run_bash", "view_image"]
    assert json.loads(calls[0]["function"]["arguments"])["command"] == "cat <<'X'\n1 < 2\nX"
    with pytest.raises(RuntimeError, match="Expected"):
        asyncio.run(subscription_turn(Client(), messages, "different", "test", "high", 2))


def test_find_particles_only_matrix_has_three_distinct_attempts_per_model():
    jobs = list(schedule("repeat", ["find_particles"]))
    assert len(set(jobs)) == 12
    for i, model in enumerate(MODELS):
        assert [m for _, m, _ in jobs[i::4]] == [model] * 3


def test_explicit_finish_needs_a_saved_file_and_no_actions():
    from autotem.harbor_subscription import finish_feedback

    assert finish_feedback("Still investigating.", saved=False)
    assert finish_feedback("Testing the updated file.", saved=True)
    assert finish_feedback("Use <finish/> to exit.", saved=True)
    assert finish_feedback("<run_bash>cat data\n<finish/>", saved=True)
    assert "save" in finish_feedback("<finish/>", saved=False)
    assert finish_feedback("Saved and checked.\n<finish/>", saved=True) is None


def test_runner_preserves_progress_and_checks_file_before_stopping(tmp_path):
    """Reproduce a progress update after writing a stub and an early finish."""
    from types import SimpleNamespace

    pytest.importorskip("harbor.agents.base")
    from autotem.harbor_vlm_agent import VLMTemAgent

    replies = iter(["I will test the next field.", "<finish/>", "Saved.\n<finish/>"])
    file_checks = iter([True, False, True])

    class Environment:
        async def exec(self, cmd, timeout_sec):
            assert "/app/skills/find_particles.py" in cmd
            return SimpleNamespace(return_code=int(not next(file_checks)))

    class ScriptedAgent(VLMTemAgent):
        async def _call_llm(self, client, messages):
            return {"choices": [{"message": {"content": next(replies)}, "finish_reason": "stop"}]}

    agent = ScriptedAgent(logs_dir=tmp_path, model_name="test", transport="subscription")
    context = SimpleNamespace()
    asyncio.run(agent.run("Save /app/skills/find_particles.py", Environment(), context))
    trace = json.loads((tmp_path / "trajectory.json").read_text())
    turns = [s for s in trace["steps"] if s["source"] == "agent"]
    assert [t["metrics"]["extra"]["explicit_finish"] for t in turns] == [False, False, True]
    assert context.metadata["turns_used"] == 3
