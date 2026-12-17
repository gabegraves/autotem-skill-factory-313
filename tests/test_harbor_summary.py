"""One attempt can have several grading receipts but only one credited result."""

import json

from scripts.summarize_harbor import describe


def write_trial(tmp_path):
    job = tmp_path / "batch_model_count_r1"
    trial = job / "count__1"
    (trial / "agent").mkdir(parents=True)
    timing = {
        "started_at": "2026-12-16T22:00:00Z",
        "finished_at": "2026-12-16T22:00:10Z",
    }
    (trial / "result.json").write_text(json.dumps({**timing, "verifier": timing}))
    step = {
        "message": "echo unfinished</run_bash>",
        "metrics": {
            "prompt_tokens": 100,
            "completion_tokens": 22,
            "extra": {"latency_s": 1.5},
        },
    }
    transcript = {
        "agent": {
            "model_name": "model",
            "extra": {"transport": "subscription", "images_viewed": 0},
        },
        "steps": [step],
    }
    (trial / "agent/trajectory.json").write_text(json.dumps(transcript))
    return job, trial


def test_missing_submission_with_malformed_action(tmp_path):
    job, trial = write_trial(tmp_path)
    result = describe(
        job,
        "provider/model",
        "count",
        [51, 53],
        {"trial": trial.name, "issues": ["missing skill"], "hits": []},
    )
    assert result["status"] == "missing_skill"
    assert result["score"] == 0 and result["seeds"] == 0
    assert result["unpaired_action_tag"] and result["turns"] == 1
    assert result["prompt_tokens"] == 100 and result["output_tokens"] == 22
    assert result["trial_seconds"] == 10 and result["model_seconds"] == 1.5
    assert "unfinished" not in json.dumps(result)


def test_regrade_without_a_trial_stays_pending(tmp_path):
    job, trial = write_trial(tmp_path)
    skill = trial / "artifacts/app/skills/count.py"
    skill.parent.mkdir(parents=True)
    skill.write_text("# saved")
    retry = job.with_name("regrade_" + job.name)
    retry.mkdir()
    (retry / "result.json").write_text('{"finished_at": "2026-12-16T22:02:00Z"}')
    result = describe(
        job,
        "provider/model",
        "count",
        [51, 53],
        {"trial": trial.name, "issues": [], "hits": []},
    )
    assert result["status"] == "retry" and result["score"] is None
    assert "regrade_seconds" not in result


def test_recovery_prompts_and_finish_are_distinct_from_new_model_calls(tmp_path):
    job, trial = write_trial(tmp_path)
    skill = trial / "artifacts/app/skills/count.py"
    skill.parent.mkdir(parents=True)
    skill.write_text("# saved but rejected")
    (trial / "verifier").mkdir()
    (trial / "verifier/details.json").write_text(
        json.dumps(
            {
                "task": "count",
                "split": "val_seeds",
                "reason": "stage0_compliance_failed",
            }
        )
    )
    p = trial / "agent/trajectory.json"
    data = json.loads(p.read_text())
    first = data["steps"][0]
    first["metrics"]["extra"]["explicit_finish"] = False
    last = {
        "message": "<finish/>",
        "metrics": {
            "extra": {"explicit_finish": True},
            "prompt_tokens": 10,
            "completion_tokens": 2,
        },
    }
    data["steps"].extend([{"source": "user", "message": "Continue"}, last])
    data["final_metrics"] = {"extra": {"budget_exhausted": False}}
    p.write_text(json.dumps(data))
    row = describe(
        job,
        "provider/model",
        "count",
        [51, 53],
        {"trial": trial.name, "issues": [], "hits": []},
    )
    assert row["turns"] == 2 and row["prompt_tokens"] == 110
    assert row["explicit_finish"] and row["unfinished_replies"] == 1
    assert not row["budget_exhausted"]
