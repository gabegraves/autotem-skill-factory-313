import json
from hashlib import sha256

from scripts.regrade_harbor import classify, reconcile


def artifact(job, source=b"original"):
    trial = job / "count__a"
    skill = trial / "artifacts/app/skills/count.py"
    skill.parent.mkdir(parents=True)
    skill.write_bytes(source)
    (trial / "verifier").mkdir()
    (trial / "result.json").write_text(
        json.dumps({"verifier": {"finished_at": "done"}, "finished_at": "done"})
    )
    return trial


def receipt(trial, **extra):
    obj = dict(task="count", split="val_seeds", engine="python", **extra)
    (trial / "verifier/details.json").write_text(json.dumps(obj))


def graded(source=b"original"):
    return {
        "score": 0,
        "runs": [
            {
                "seed": s,
                "ok": False,
                "source_sha256_12": sha256(source).hexdigest()[:12],
            }
            for s in (51, 53)
        ],
    }


def test_zero_is_a_real_grade_and_partial_or_interrupted_grade_needs_replay(tmp_path):
    t = artifact(tmp_path)
    assert classify(t, "count", [51, 53])[0] == "retry"
    data = graded()
    receipt(t, result=data)
    assert classify(t, "count", [51, 53])[0] == "graded"
    data["runs"].pop()
    receipt(t, result=data)
    assert classify(t, "count", [51, 53])[0] == "retry"
    receipt(t, reason="stage0_compliance_failed")
    assert classify(t, "count", [51, 53])[0] == "rejected"
    (t / "artifacts/app/skills/count.py").unlink()
    receipt(t, reason="missing_skill_file")
    assert classify(t, "count", [51, 53])[0] == "missing_skill"


def test_use_only_matching_source_and_keep_original_evidence(tmp_path):
    src = tmp_path / "original"
    trial = artifact(src)
    (src / "result.json").write_text('{"id":"job-id"}')
    receipt(trial, reason="evaluation_exception")
    retry = tmp_path / "regrade_original"
    t = artifact(retry)
    (retry / "config.json").write_text('{"source_jobs":[{"action":"regrade","job_id":"job-id"}]}')
    receipt(t, result=graded())
    row = reconcile(src, "count", [51, 53], None)
    assert row["status"] == "regraded" and row["score"] == 0 and row["seeds"] == 2
    assert "evaluation_exception" in (trial / "verifier/details.json").read_text()
    (t / "artifacts/app/skills/count.py").write_bytes(b"changed")
    receipt(t, result=graded(b"changed"))
    assert reconcile(src, "count", [51, 53], None)["status"] == "unresolved"


def test_no_second_generation_and_no_grading_outside_validation(tmp_path):
    t = artifact(tmp_path)
    (t / "verifier/details.json").write_text('{"task":"count","split":"other"}')
    assert classify(t, "count", [51, 53])[0] == "unresolved"
    (t / "result.json").write_text(
        '{"verifier":null,"exception_info":{"exception_type":"AgentTimeoutError"}}'
    )
    assert classify(t, "count", [51, 53])[0] == "agent_error"


def test_retry_once_without_replacing_honest_misses(tmp_path):
    job = tmp_path / "input"
    t = artifact(job)
    (job / "result.json").write_text('{"id":"j"}')
    calls = []

    def run(src, task, dest):
        calls.append(dest)
        trial = artifact(dest)
        (dest / "config.json").write_text('{"source_jobs":[{"action":"regrade","job_id":"j"}]}')
        receipt(trial, result=graded())

    receipt(t, result=graded())
    assert reconcile(job, "count", [51, 53], run)["status"] == "graded"
    assert not calls
    receipt(t, reason="evaluation_exception")
    for _ in range(2):
        assert reconcile(job, "count", [51, 53], run)["status"] == "regraded"
    assert len(calls) == 1


def test_harbor_can_grade_after_an_agent_crash(tmp_path):
    trial = artifact(tmp_path)
    receipt(trial, result=graded())
    info = {
        "exception_info": {
            "exception_type": "RuntimeError",
            "occurred_at": "2026-12-16T20:30:00Z",
        },
        "verifier": {"started_at": "2026-12-16T20:30:01Z"},
    }
    (trial / "result.json").write_text(json.dumps(info))
    assert classify(trial, "count", [51, 53])[0] == "agent_error"
    (trial / "artifacts/app/skills/count.py").unlink()
    assert classify(trial, "count", [51, 53])[0] == "agent_error"


def test_regrade_can_confirm_compliance_rejection(tmp_path):
    job = tmp_path / "original"
    artifact(job)
    (job / "result.json").write_text('{"id":"j"}')
    replay = tmp_path / "regrade_original"
    t = artifact(replay)
    (replay / "config.json").write_text('{"source_jobs":[{"action":"regrade","job_id":"j"}]}')
    receipt(t, reason="stage0_compliance_failed")
    row = reconcile(job, "count", [51, 53], None)
    assert row["status"] == "rejected" and row["score"] == 0 and row["seeds"] == 0
    assert row["sha256"] == sha256(b"original").hexdigest()
    assert row["regrade"] == replay.name


def test_bound_harbor_preflight_failures(tmp_path):
    job = tmp_path / "original"
    artifact(job)
    attempts = []
    seen = set()

    def failed_launch(src, task, target):
        attempts.append(target)

    for _ in range(3):
        row = reconcile(job, "count", [51, 53], failed_launch, attempted=seen)
        assert row["status"] == "unresolved"
    assert len(attempts) == len(set(attempts)) == 2


def test_recovery_can_start_before_the_plan_is_published(tmp_path):
    import os
    from threading import Timer

    from scripts.regrade_harbor import read_plan

    path = tmp_path / "plan.json"
    writer = Timer(0.02, path.write_text, args=['{"jobs": []}'])
    writer.start()
    try:
        assert read_plan(tmp_path, os.getpid()) == {"jobs": []}
    finally:
        writer.join()
