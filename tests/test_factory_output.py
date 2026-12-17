"""Repeating the generation experiment must leave the evaluated skill set intact."""

from scripts import run_factory_swarm as launcher


def test_candidates_are_separate_unless_output_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        launcher,
        "load_verified_splits",
        lambda: {
            "cold_task_factory_split": {"factory_development_tasks": ["raster_count"]}
        },
    )
    saved = tmp_path / "skills" / "raster_count.py"
    saved.parent.mkdir()
    saved.write_text("verified procedure")

    def save_candidate(cfg, *args, **kwargs):
        cfg.promote_dir.mkdir(parents=True, exist_ok=True)
        target = cfg.promote_dir / f"{cfg.task}.py"
        target.write_text("new candidate")
        return {
            "task": cfg.task,
            "best_dev_score": 1,
            "total_llm_calls": 1,
            "total_twin_seconds": 2,
            "promoted_path": str(target),
        }

    monkeypatch.setattr(launcher, "run_factory_for_task", save_candidate)
    launcher.main(["--run-name", "repeat"])
    assert saved.read_text() == "verified procedure"
    assert (
        tmp_path / "results/factory/repeat/candidates/raster_count.py"
    ).read_text() == "new candidate"
    launcher.main(["--run-name", "second", "--promote-dir", str(tmp_path / "explicit")])
    assert (tmp_path / "explicit/raster_count.py").read_text() == "new candidate"


def test_baseline_retry_preserves_attempts_and_skips_cached_drafts(
    tmp_path, monkeypatch
):
    import json

    import pytest

    from autotem.llm_adapters import LLMReply
    from scripts import run_launch_baseline as baseline

    monkeypatch.setattr(baseline, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        baseline,
        "load_verified_splits",
        lambda: {
            "official_tasks": ["find_particles"],
            "splits": {"dev_seeds": [1]},
        },
    )
    reply = LLMReply(
        text="def run(m): return {}", model="test", input_tokens=7, output_tokens=2
    )
    replies = iter([TimeoutError("private details"), reply])

    def request(prompt):
        output = next(replies)
        if isinstance(output, Exception):
            raise output
        return output

    monkeypatch.setattr(baseline, "build_llm_adapter", lambda *args, **kwargs: request)
    monkeypatch.setattr(
        baseline,
        "evaluate_parallel",
        lambda **kwargs: {
            "official_5task_score": 0,
            "tasks_passing_all_seeds": 0,
            "total_wall_seconds": 1,
            "effective_parallel_speedup": 1,
        },
    )
    args = ["--skip-existing", "--run-name", "retry"]
    with pytest.raises(SystemExit, match="1"):
        baseline.main([*args, "--timeout", "300"])
    baseline.main(args)
    baseline.main(args)
    directory = tmp_path / "results/baselines/retry"
    assert len(json.loads((directory / "generation.json").read_text())) == 1
    data = (directory / "attempts.jsonl").read_text()
    first, second = map(json.loads, data.splitlines())
    assert first["error"] == "TimeoutError" and first["timeout_s"] == 300
    assert "input_tokens" not in first and second["input_tokens"] == 7
    assert "private details" not in data and str(tmp_path) not in data
