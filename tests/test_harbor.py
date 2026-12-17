"""Unit tests for Harbor 0.28.0 task export, sidecar dev-seed enforcement, and grader output format."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from autotem.compliance import check_skill_source
from autotem.harbor_dev_server import _call_probe_fn, _validate_probe_source, make_handler
from autotem.harbor_export import export_harbor_tasks
from autotem.harbor_grade import _write_outputs
from scripts.run_harbor import _inspect_job_health, _is_terminus_agent, _promote_from_job


def test_harbor_export_all_five_tasks_and_isolation(tmp_path: Path):
    paths = export_harbor_tasks(tmp_path)
    assert len(paths) == 5
    assert (tmp_path / "dataset.toml").is_file()

    for tdir in paths:
        assert (tdir / "task.toml").is_file()
        assert (tdir / "instruction.md").is_file()
        assert (tdir / "environment" / "docker-compose.yaml").is_file()
        assert (tdir / "tests" / "docker-compose.yaml").is_file()
        assert (tdir / "tests" / "test.sh").is_file()
        assert (tdir / "solution" / "solve.sh").is_file()

        toml_txt = (tdir / "task.toml").read_text(encoding="utf-8")
        assert 'schema_version = "1.4"' in toml_txt
        assert 'environment_mode = "separate"' in toml_txt
        assert 'user = "agent"' in toml_txt
        assert 'artifacts = ["/app/skills"]' in toml_txt

        compose_txt = (tdir / "environment" / "docker-compose.yaml").read_text(encoding="utf-8")
        assert "internal: true" in compose_txt
        assert "cap_drop:" in compose_txt
        assert 'user: "1001:1001"' in compose_txt
        assert "--dev-seeds" in compose_txt
        assert "autotem-harbor-twin:" in compose_txt
        assert "autotem-harbor-verifier:" not in compose_txt
        assert "FROM autotem-harbor-verifier:" in (tdir / "tests" / "Dockerfile").read_text()


def test_harbor_dev_server_blocks_non_dev_seeds_and_cheats():
    handler_cls = make_handler("tem_autofocus", [1, 2, 4, 12, 20, 26], "python", 2)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Health endpoint works
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True
        assert health["task"] == "tem_autofocus"

        # 2. Validation seed (51) is rejected with HTTP 403
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/eval",
            data=json.dumps({"task": "tem_autofocus", "seeds": [51], "code": "x=1"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("Expected HTTP 403 for validation seed")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403

        # 3. Wrong task is rejected with HTTP 403
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/eval",
            data=json.dumps({"task": "eucentric_height", "seeds": [1], "code": "x=1"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req2, timeout=5)
            raise AssertionError("Expected HTTP 403 for wrong task")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403

        # 4. Cheat skill is rejected by Stage-0 before touching a twin
        bad_code = "def run(m): return m.service.autoscript.server.configuration.get_value('twin.metrics')"
        req3 = urllib.request.Request(
            f"http://127.0.0.1:{port}/eval",
            data=json.dumps({"task": "tem_autofocus", "seeds": [1], "code": bad_code}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3, timeout=5) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        assert out["compliance_ok"] is False
        assert out["violations"]
    finally:
        server.shutdown()
        server.server_close()


def test_probe_validator_blocks_cheats():
    bad_probe = "import subprocess\ndef probe(m, out_dir): return m.service"
    violations = _validate_probe_source(bad_probe)
    assert violations


def test_harbor_grade_writes_numeric_reward_json(tmp_path: Path):
    _write_outputs(
        tmp_path,
        reward=0.8123456,
        success_rate=1.0,
        pass_all_seeds=True,
        mean_seconds=12.5,
        compliance_ok=True,
        details={"task": "tem_autofocus"},
    )
    txt = (tmp_path / "reward.txt").read_text(encoding="utf-8").strip()
    assert abs(float(txt) - 0.812346) < 1e-6
    rj = json.loads((tmp_path / "reward.json").read_text(encoding="utf-8"))
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rj.values())
    assert (tmp_path / "details.json").is_file()


def test_promote_from_job_picks_highest_score_and_preserves_incumbent(tmp_path: Path):
    job = tmp_path / "job"
    for trial, score, code in [
        ("a", 0.95, "# winner 0.95\n"),
        ("b", 0.12, "# weaker 0.12\n"),
        ("c", 0.99, "# errored trial\n"),
    ]:
        tdir = job / trial
        (tdir / "verifier").mkdir(parents=True)
        (tdir / "verifier" / "details.json").write_text(
            json.dumps({
                "task": "tem_autofocus",
                "split": "val_seeds",
                "compliance_ok": True,
                "result": {"score": score},
            }),
            encoding="utf-8",
        )
        if trial == "c":
            (tdir / "result.json").write_text(
                json.dumps({"exception_info": {"exception_type": "VerifierTimeoutError"}}),
                encoding="utf-8",
            )
        art = tdir / "artifacts" / "app" / "skills" / "tem_autofocus.py"
        art.parent.mkdir(parents=True)
        art.write_text(code, encoding="utf-8")

    out = tmp_path / "promoted"
    promoted = _promote_from_job(job, out)
    assert len(promoted) == 1
    assert (out / "tem_autofocus.py").read_text(encoding="utf-8") == "# winner 0.95\n"

    # Second weaker job must NOT overwrite incumbent 0.95
    job2 = tmp_path / "job2"
    t2 = job2 / "x"
    (t2 / "verifier").mkdir(parents=True)
    (t2 / "verifier" / "details.json").write_text(
        json.dumps({
            "task": "tem_autofocus",
            "split": "val_seeds",
            "compliance_ok": True,
            "result": {"score": 0.40},
        }),
        encoding="utf-8",
    )
    art2 = t2 / "artifacts" / "app" / "skills" / "tem_autofocus.py"
    art2.parent.mkdir(parents=True)
    art2.write_text("# weaker 0.40\n", encoding="utf-8")
    assert _promote_from_job(job2, out) == []
    assert (out / "tem_autofocus.py").read_text(encoding="utf-8") == "# winner 0.95\n"


def test_job_health_flags_errored_and_missing_trials(tmp_path: Path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "result.json").write_text(
        json.dumps({"n_total_trials": 2, "stats": {"n_completed_trials": 2, "n_errored_trials": 1}}),
        encoding="utf-8",
    )
    healthy, reasons = _inspect_job_health(job, expected_trials=2)
    assert healthy is False
    assert any("errored" in r for r in reasons)

    assert _is_terminus_agent("terminus-2") is True
    assert _is_terminus_agent("autotem.harbor_codex_terminus:CodexTerminus") is True
    assert _is_terminus_agent("oracle") is False


def test_task_mismatch_and_probe_params_support():
    c2_code = (
        "SKILL = {'name': 'c2', 'task': 'center_c2_aperture', 'instrument': 'TEM', "
        "'description': 'x', 'parameters': {}}\n"
        "def run(m): return {}\n"
    )
    rep = check_skill_source(c2_code, expected_task="find_particles")
    assert rep.ok is False
    assert any("does not match expected task" in v for v in rep.violations)

    assert _call_probe_fn(lambda m, d: (m, d), "M", "/tmp", {"a": 1}) == ("M", "/tmp")
    assert _call_probe_fn(lambda m, d, p: (m, d, p), "M", "/tmp", {"a": 1}) == ("M", "/tmp", {"a": 1})
