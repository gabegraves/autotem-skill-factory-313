"""Unit tests for parallel port allocator, LLM adapters, bounded factory loop, and chart rendering."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from autotem.factory import FactoryConfig, run_factory_for_task
from autotem.llm_adapters import (
    ClaudeCLIAdapter,
    CodexCLIAdapter,
    MockLLMAdapter,
    _parse_codex_jsonl_usage,
    build_llm_adapter,
)
from autotem.parallel import allocate_port_slots
from autotem.reporting import (
    render_c2_silent_failure_chart,
    render_factory_convergence,
    render_scorecard_comparison,
    save_micrograph_panel,
)


def test_allocate_port_slots_are_disjoint():
    a = allocate_port_slots(4, need_workbench=True)
    b = allocate_port_slots(4, need_workbench=True)
    ports_a = {s.port for s in a}
    ports_b = {s.port for s in b}
    assert len(ports_a) == 4
    assert len(ports_b) == 4
    assert ports_a.isdisjoint(ports_b)


def test_parse_codex_jsonl_usage():
    sample = "\n".join([
        "not json",
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1200, "output_tokens": 450}}),
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 300, "output_tokens": 150}}),
    ])
    assert _parse_codex_jsonl_usage(sample) == (1500, 600)


def test_factory_stage0_rejection_then_pass_with_mock(tmp_path: Path):
    bad_code = "```python\nimport requests\nSKILL={'name':'tem_autofocus','task':'tem_autofocus','instrument':'TEM','description':'x','parameters':{}}\ndef run(m): return {}\n```"
    good_code = "```python\nSKILL={'name':'tem_autofocus','task':'tem_autofocus','instrument':'TEM','description':'x','parameters':{}}\ndef run(m): return {'defocus_m': 0.0}\n```"
    mock_llm = MockLLMAdapter([bad_code, good_code])

    def _fake_eval_parallel(*, seeds, tasks, **kwargs):
        task = tasks[0]
        return {
            "total_wall_seconds": 1.25,
            "tasks": {
                task: {
                    "score": 0.99,
                    "success_rate": 1.0,
                    "pass_all_seeds": True,
                    "mean_seconds": 1.0,
                    "runs": [{"seed": s, "ok": True, "seconds": 1.0} for s in seeds],
                }
            },
        }

    promote_dir = tmp_path / "promoted"
    cfg = FactoryConfig(
        task="tem_autofocus",
        out_dir=tmp_path / "factory_out",
        workers=2,
        promote_dir=promote_dir,
        smoke_seeds=[1, 2],
        dev_seeds=[1, 2, 4],
    )
    with patch("autotem.factory.evaluate_parallel", side_effect=_fake_eval_parallel):
        res = run_factory_for_task(cfg, mock_llm)

    assert res["total_llm_calls"] == 2
    assert res["best_attempt_id"] == "tem_autofocus_r1"
    assert res["best_dev_score"] > 0.95
    assert (promote_dir / "tem_autofocus.py").exists()

    log_lines = [json.loads(l) for l in Path(res["log_path"]).read_text().splitlines()]
    assert len(log_lines) == 2
    assert log_lines[0]["stage0_ok"] is False
    assert log_lines[1]["stage0_ok"] is True
    assert log_lines[1]["passed_all_dev"] is True


def test_reporting_charts_render_cleanly(tmp_path: Path):
    receipt = tmp_path / "c2.json"
    receipt.write_text(json.dumps({
        "provenance": "MEASURED",
        "engine": "chrome",
        "tasks": {
            "center_c2_aperture": {
                "score": 0.0,
                "runs": [
                    {
                        "seed": 1,
                        "ok": False,
                        "check_details": {"end": 0.4027},
                        "returned": {"vendor_result": "RunApertureCenteringResults(quality=Good, off_center_distances=[CenteringResult(name=C2, off_center_distance=1.68e-08)])"},
                    }
                ],
            }
        },
    }))
    p1 = render_c2_silent_failure_chart(receipt, tmp_path / "c2.png")
    assert p1.exists() and p1.stat().st_size > 10_000

    p2 = render_scorecard_comparison({"Control": receipt}, tmp_path / "scorecard.png")
    assert p2.exists() and p2.stat().st_size > 10_000

    flog = tmp_path / "factory_log.jsonl"
    flog.write_text(
        json.dumps({"smoke_score": 0.0, "dev_score": None, "twin_seconds": 5.0}) + "\n"
        + json.dumps({"smoke_score": 0.9, "dev_score": 0.92, "twin_seconds": 12.0}) + "\n"
    )
    p3 = render_factory_convergence({"tem_autofocus": flog}, tmp_path / "conv.png")
    assert p3.exists() and p3.stat().st_size > 10_000

    p4 = save_micrograph_panel(
        [("Before", np.zeros((64, 64))), ("After", np.eye(64))],
        "Panel Test",
        tmp_path / "panel.png",
    )
    assert p4.exists() and p4.stat().st_size > 5_000


def test_cli_adapters_use_cli_default_unless_overridden(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("AUTOTEM_CODEX_MODEL", raising=False)
    monkeypatch.delenv("AUTOTEM_CLAUDE_CLI_MODEL", raising=False)

    codex_default = build_llm_adapter("codex")
    assert isinstance(codex_default, CodexCLIAdapter)
    assert codex_default.model is None
    cmd_default = codex_default._build_cmd("codex", str(tmp_path), tmp_path / "out.txt")
    assert "-m" not in cmd_default

    monkeypatch.setenv("AUTOTEM_CODEX_MODEL", "gpt-5.4")
    codex_env = build_llm_adapter("codex")
    assert isinstance(codex_env, CodexCLIAdapter)
    assert codex_env.model == "gpt-5.4"
    cmd_env = codex_env._build_cmd("codex", str(tmp_path), tmp_path / "out.txt")
    assert "-m" in cmd_env and "gpt-5.4" in cmd_env

    claude_default = build_llm_adapter("claude-cli")
    assert isinstance(claude_default, ClaudeCLIAdapter)
    assert claude_default.model is None
    cmd_claude = claude_default._build_cmd("claude")
    assert "--model" not in cmd_claude

    claude_explicit = build_llm_adapter("claude-cli", model="sonnet")
    assert isinstance(claude_explicit, ClaudeCLIAdapter)
    assert claude_explicit.model == "sonnet"
    assert "--model" in claude_explicit._build_cmd("claude")


def test_factory_does_not_promote_failed_smoke_or_wrong_task(tmp_path: Path):
    fail_code = (
        "```python\n"
        "SKILL={'name':'center_c2_aperture','task':'center_c2_aperture','instrument':'TEM','description':'x','parameters':{}}\n"
        "def run(m): return {}\n```"
    )
    mock_llm = MockLLMAdapter([fail_code])

    def _fake_smoke_fail(*, seeds, tasks, **kwargs):
        task = tasks[0]
        return {
            "total_wall_seconds": 0.5,
            "tasks": {
                task: {
                    "score": 0.0,
                    "success_rate": 0.0,
                    "pass_all_seeds": False,
                    "mean_seconds": 0.5,
                    "runs": [{"seed": s, "ok": False, "seconds": 0.5} for s in seeds],
                }
            },
        }

    promote_dir = tmp_path / "promoted"
    cfg = FactoryConfig(
        task="center_c2_aperture",
        out_dir=tmp_path / "factory_fail",
        workers=1,
        max_repairs=0,
        max_premise_escalations=0,
        promote_dir=promote_dir,
        smoke_seeds=[1, 2],
        dev_seeds=[1, 2, 4],
    )
    with patch("autotem.factory.evaluate_parallel", side_effect=_fake_smoke_fail):
        res = run_factory_for_task(cfg, mock_llm)

    assert res["promoted_path"] is None
    assert res["best_dev_score"] is None
    assert not (promote_dir / "center_c2_aperture.py").exists()
    row = json.loads(Path(res["log_path"]).read_text(encoding="utf-8").splitlines()[0])
    assert "git_sha" in row and row["git_sha"]


def test_load_verified_splits_requires_lockfile(monkeypatch, tmp_path: Path):
    import pytest
    from autotem import paths as paths_mod

    fake_splits = tmp_path / "splits.json"
    fake_splits.write_text(json.dumps({"splits": {"dev_seeds": [1]}}), encoding="utf-8")
    monkeypatch.setattr(paths_mod, "SPLITS_PATH", fake_splits)
    monkeypatch.setattr(paths_mod, "SPLITS_SHA_PATH", tmp_path / "missing.sha256")
    with pytest.raises(FileNotFoundError):
        paths_mod.load_verified_splits(require_lock=True)
    unlocked = paths_mod.load_verified_splits(require_lock=False)
    assert unlocked["_lock_verified"] is False
    assert unlocked["_verified_sha256"] is None


def test_factory_seed_from_baseline_skips_round0_and_repairs(tmp_path: Path):
    base_dir = tmp_path / "baseline"
    (base_dir / "skills").mkdir(parents=True)
    (base_dir / "skills" / "center_c2_aperture.py").write_text(
        "SKILL={'name':'center_c2_aperture','task':'center_c2_aperture','instrument':'TEM','description':'v0','parameters':{}}\n"
        "def run(m): return {'c2_position_m': [0.0, 0.0]}\n",
        encoding="utf-8",
    )
    (base_dir / "eval.json").write_text(
        json.dumps({
            "tasks": {
                "center_c2_aperture": {
                    "runs": [
                        {"seed": 1, "ok": False, "seconds": 4.0, "check_details": {"end": 0.25}},
                        {"seed": 2, "ok": True, "seconds": 3.0, "check_details": {"end": 0.004}},
                    ]
                }
            }
        }),
        encoding="utf-8",
    )

    repaired_code = (
        "```python\n"
        "SKILL={'name':'center_c2_aperture','task':'center_c2_aperture','instrument':'TEM','description':'v1','parameters':{}}\n"
        "def run(m): return {'c2_position_m': [1e-6, -1e-6]}\n"
        "```"
    )
    seen_prompts: list[str] = []

    def _mock_llm(prompt: str):
        seen_prompts.append(prompt)
        return MockLLMAdapter([repaired_code])(prompt)

    def _fake_eval_parallel(*, seeds, tasks, **kwargs):
        task = tasks[0]
        return {
            "total_wall_seconds": 1.5,
            "tasks": {
                task: {
                    "score": 0.99,
                    "success_rate": 1.0,
                    "pass_all_seeds": True,
                    "mean_seconds": 2.0,
                    "runs": [{"seed": s, "ok": True, "seconds": 2.0} for s in seeds],
                }
            },
        }

    promote_dir = tmp_path / "promoted"
    cfg = FactoryConfig(
        task="center_c2_aperture",
        out_dir=tmp_path / "factory_seeded",
        workers=2,
        promote_dir=promote_dir,
        seed_from_baseline=base_dir,
        smoke_seeds=[1, 2],
        dev_seeds=[1, 2, 4],
    )
    with patch("autotem.factory.evaluate_parallel", side_effect=_fake_eval_parallel):
        res = run_factory_for_task(cfg, _mock_llm)

    assert res["total_llm_calls"] == 1
    assert res["best_attempt_id"] == "center_c2_aperture_r1"
    assert (promote_dir / "center_c2_aperture.py").exists()
    assert len(seen_prompts) == 1
    assert "Bounded Repair Turn 1/2" in seen_prompts[0]
    assert "0.25" in seen_prompts[0]

    rows = [json.loads(l) for l in Path(res["log_path"]).read_text(encoding="utf-8").splitlines()]
    assert [r["stage"] for r in rows] == ["seed_baseline", "repair_1"]


def test_factory_seed_from_baseline_promotes_passing_baseline_with_zero_llm_calls(tmp_path: Path):
    base_dir = tmp_path / "baseline_pass"
    (base_dir / "skills").mkdir(parents=True)
    (base_dir / "skills" / "tem_autofocus.py").write_text(
        "SKILL={'name':'tem_autofocus','task':'tem_autofocus','instrument':'TEM','description':'ok','parameters':{}}\n"
        "def run(m): return {'defocus_m': 0.0}\n",
        encoding="utf-8",
    )
    (base_dir / "eval.json").write_text(
        json.dumps({
            "tasks": {
                "tem_autofocus": {
                    "runs": [
                        {"seed": 1, "ok": True, "seconds": 10.0},
                        {"seed": 2, "ok": True, "seconds": 12.0},
                    ]
                }
            }
        }),
        encoding="utf-8",
    )

    def _fail_if_called(prompt: str):
        raise AssertionError("LLM should not be called when seeded baseline already passes all dev seeds")

    promote_dir = tmp_path / "promoted"
    cfg = FactoryConfig(
        task="tem_autofocus",
        out_dir=tmp_path / "factory_pass",
        workers=2,
        promote_dir=promote_dir,
        seed_from_baseline=base_dir,
        smoke_seeds=[1, 2],
        dev_seeds=[1, 2],
    )
    res = run_factory_for_task(cfg, _fail_if_called)

    assert res["total_llm_calls"] == 0
    assert res["best_attempt_id"] == "tem_autofocus_baseline"
    assert (promote_dir / "tem_autofocus.py").exists()


def test_diagnostics_pareto_and_experience_bank(tmp_path: Path):
    from autotem.diagnostics import (
        ExperienceBank,
        classify_failure_modes,
        render_failure_panel,
    )
    from autotem.pareto import ParetoArchive

    fake_run = {
        "seed": 1,
        "ok": False,
        "seconds": 25.0,
        "check_details": {"start_um": 44.8, "end_um": 44.8},
        "metrics_before": {"eucentricZ_um": 44.8},
        "metrics_after": {"eucentricZ_um": 44.8},
        "trace_summary": {
            "n_calls": 18,
            "n_images": 6,
            "images": [
                {"min": 0.0, "mean": 18000.0, "p99": 420000.0, "contrast": 10.0, "saturated_frac": 0.01}
            ],
        },
    }
    tags = classify_failure_modes("eucentric_height", fake_run)
    assert "illuminated_fov_clipping" in tags
    assert "detector_saturation" in tags
    assert "zero_net_actuation" in tags

    png = render_failure_panel(
        [{"frame_idx": 0, "t_s": 1.2, "stats": {"pixel_size_nm": 15.8, "mean": 18000, "contrast": 10.0}, "array": np.eye(64) * 50000}],
        "Test Failure Panel",
        tmp_path / "panel.png",
    )
    assert png is not None and png.exists() and png.stat().st_size > 3_000

    bank = ExperienceBank(tmp_path / "exp.json")
    rec = bank.add_candidate(
        task="eucentric_height",
        note="Verify illuminated beam fills ROI before tilt-pair phase correlation.",
        failure_tags=tags,
        source_attempt="eucentric_height_r1",
        analyst_model="claude-fable-5-2",
    )
    assert rec is not None and rec["status"] == "candidate"
    assert bank.active_notes(task="eucentric_height") == []
    gated = bank.gate_candidates_on_val(task="eucentric_height", val_before=0.0, val_after=0.92)
    assert gated[0]["status"] == "validated"
    assert len(bank.active_notes(task="eucentric_height")) == 1

    arc = ParetoArchive(tmp_path / "pareto.json")
    arc.record(attempt_id="a1", task="tem_autofocus", code_path="a1.py", code_sha12="111", dev_pass_rate=1.0, dev_mean_seconds=80.0, dev_score=0.789, passed_all_dev=True)
    arc.record(attempt_id="a2", task="tem_autofocus", code_path="a2.py", code_sha12="222", dev_pass_rate=1.0, dev_mean_seconds=20.0, dev_score=0.937, passed_all_dev=True)
    arc.record(attempt_id="a3", task="tem_autofocus", code_path="a3.py", code_sha12="333", dev_pass_rate=0.5, dev_mean_seconds=50.0, dev_score=0.428, passed_all_dev=False)
    frontier_ids = [c.attempt_id for c in arc.frontier()]
    assert frontier_ids == ["a2"]
    assert arc.best_official().attempt_id == "a2"


def test_factory_three_role_specialists_and_val_gating(tmp_path: Path):
    from autotem.factory import LLMReply

    base_dir = tmp_path / "baseline"
    (base_dir / "skills").mkdir(parents=True)
    (base_dir / "skills" / "eucentric_height.py").write_text(
        "SKILL={'name':'eucentric_height','task':'eucentric_height','instrument':'TEM','description':'v0','parameters':{}}\n"
        "def run(m): return {'stage_z_m': 0.0}\n",
        encoding="utf-8",
    )
    fake_panel = tmp_path / "seed1.png"
    fake_panel.write_bytes(b"PNG")
    (base_dir / "eval.json").write_text(
        json.dumps({
            "tasks": {
                "eucentric_height": {
                    "runs": [
                        {
                            "seed": 1,
                            "ok": False,
                            "seconds": 25.0,
                            "check_details": {"start_um": 44.8, "end_um": 44.8},
                            "failure_panel_png": str(fake_panel),
                            "trace_summary": {"n_calls": 10, "n_images": 4, "images": []},
                        }
                    ]
                }
            }
        }),
        encoding="utf-8",
    )

    repaired_code = (
        "```python\n"
        "SKILL={'name':'eucentric_height','task':'eucentric_height','instrument':'TEM','description':'v1','parameters':{}}\n"
        "def run(m): return {'stage_z_m': 4.48e-5}\n"
        "```"
    )
    vision_calls = []
    analyst_calls = []

    def _mock_vision(prompt: str, images):
        vision_calls.append((prompt, images))
        return LLMReply(text="Tiny bright beam disc surrounded by 95% dark background.", model="agy:gemini-4-neon:high")

    def _mock_analyst(prompt: str):
        analyst_calls.append(prompt)
        body = json.dumps({
            "root_cause": "Stationary beam edge dominated phase correlation at low mag.",
            "broken_assumption": "Assumed beam fills FOV at 7.3 kx.",
            "orthogonal_check": "Verify zero-count fraction < 5% inside ROI.",
            "repair_plan": ["Keep high mag or spread beam before alpha tilt registration."],
            "experience_note": "Verify beam fills analysis ROI before tilt-pair registration.",
        })
        return LLMReply(text=f"```json\n{body}\n```", model="claude-cli:claude-fable-5-2:high")

    def _fake_eval(*, seeds, tasks, split_name="dev_seeds", **kwargs):
        task = tasks[0]
        return {
            "total_wall_seconds": 2.0,
            "tasks": {
                task: {
                    "score": 0.94,
                    "success_rate": 1.0,
                    "pass_all_seeds": True,
                    "mean_seconds": 18.0,
                    "runs": [{"seed": s, "ok": True, "seconds": 18.0} for s in seeds],
                }
            },
        }

    promote_dir = tmp_path / "promoted"
    cfg = FactoryConfig(
        task="eucentric_height",
        out_dir=tmp_path / "factory_3role",
        workers=2,
        promote_dir=promote_dir,
        seed_from_baseline=base_dir,
        smoke_seeds=[1, 2],
        dev_seeds=[1, 2],
        val_seeds=[51, 53],
        capture_failure_frames=True,
        validate_on_val=True,
    )
    with patch("autotem.factory.evaluate_parallel", side_effect=_fake_eval):
        res = run_factory_for_task(
            cfg,
            MockLLMAdapter([repaired_code]),
            image_analyst=_mock_vision,
            failure_analyst=_mock_analyst,
        )

    assert len(vision_calls) == 1
    assert len(analyst_calls) == 1
    assert res["total_llm_calls"] == 1
    assert res["total_specialist_calls"] == 2
    assert res["val_summary"]["val_pass_all"] is True
    exp_doc = json.loads(Path(res["experience_bank_path"]).read_text(encoding="utf-8"))
    assert exp_doc[0]["status"] == "validated"
    assert exp_doc[0]["val_delta"] > 0.0
    pareto_doc = json.loads(Path(res["pareto_path"]).read_text(encoding="utf-8"))
    assert pareto_doc["best_official"]["attempt_id"] == "eucentric_height_r1"


def test_codex_vision_adapter_does_not_pass_gemini_model_and_raises_on_empty_output(tmp_path: Path):
    import pytest
    import subprocess
    from autotem.llm_adapters import build_vision_adapter

    v = build_vision_adapter("codex-vision", model="gemini-4-neon", fallback_codex_model="gpt-6.3-astra")
    assert v.fallback_codex_model == "gpt-6.3-astra"
    v_default = build_vision_adapter("codex-vision", model="gemini-4-neon", fallback_codex_model=None)
    assert v_default.fallback_codex_model is None

    adapter = CodexCLIAdapter(model="gpt-6.3-astra")
    fake_proc = subprocess.CompletedProcess(args=["codex"], returncode=1, stdout="", stderr="invalid model")
    with patch("autotem.llm_adapters.shutil.which", return_value="/usr/bin/codex"), patch(
        "autotem.llm_adapters.subprocess.run", return_value=fake_proc
    ):
        with pytest.raises(RuntimeError, match="codex exec failed"):
            adapter("hello")


def test_t3_neon_vision_adapter_parses_delegate_response(monkeypatch, tmp_path: Path):
    import subprocess
    from autotem.llm_adapters import build_vision_adapter

    png = tmp_path / "panel.png"
    png.write_bytes(b"PNG")
    monkeypatch.setenv("T3_ACP_MCP_NODE", "/usr/bin/node")
    monkeypatch.setenv("T3_ACP_MCP_ENTRYPOINT", "/app/t3.js")

    fake_out = json.dumps({
        "isError": False,
        "structuredContent": {
            "taskId": "task-1",
            "status": "completed",
            "executedModel": "gemini-4-neon-high",
            "summary": "Severely condensed astigmatic beam ellipse in black FOV.",
        },
    })
    fake_proc = subprocess.CompletedProcess(args=["node"], returncode=0, stdout=fake_out, stderr="")
    v = build_vision_adapter("t3-neon", model="gemini-4-neon", effort="high")
    with patch("autotem.llm_adapters.subprocess.run", return_value=fake_proc):
        reply = v("Inspect panel", images=[png])
    assert reply.model == "t3-antigravity:gemini-4-neon-high"
    assert "astigmatic beam ellipse" in reply.text




