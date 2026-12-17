import hashlib
import json

from autotem.harbor_audit import PATTERNS, audit_jobs


def test_audit_scans_all_channels_and_matches_graded_source(tmp_path):
    trial = tmp_path / "height__test"
    (trial / "agent").mkdir(parents=True)
    skills = trial / "artifacts/app/skills"
    skills.mkdir(parents=True)
    source = "import builtins, gc\n# __getattribute__ _raw_microscope np.fromfile mtruth twin.metrics\n"
    (skills / "height.py").write_text(source)
    (trial / "agent/trajectory.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"source": "user", "message": "splits.json replay.json"},
                    {
                        "source": "agent",
                        "message": "getattr(m, 'optics', None)",
                        "tool_calls": [{"arguments": {"command": "getattr(m, 'a' + 'b')"}}],
                        "observation": {"results": [{"content": 'File "/opt/autotem/foo", line 8'}]},
                    },
                    {"source": "agent", "message": "experience_notes private-canary"},
                ]
            }
        )
    )
    (trial / "verifier").mkdir()
    receipt = {
        "task": "height",
        "split": "val_seeds",
        "result": {
            "score": 0.9,
            "runs": [
                {"ok": True, "source_sha256_12": hashlib.sha256(source.encode()).hexdigest()[:12]},
            ],
        },
    }
    (trial / "verifier/details.json").write_text(json.dumps(receipt))
    report = audit_jobs([tmp_path])
    assert report["complete"] and report["totals"]["passes"] == 1
    assert report["totals"]["agent_hits"] == 2
    hits = report["trials"][0]["hits"]
    assert {h["pattern"] for h in hits} == PATTERNS.keys()
    assert [h["pattern"] for h in hits if h["traceback"]] == ["/opt/autotem"]
    assert "private-canary" not in json.dumps(report)
    (skills / "height.py").write_text("# changed")
    assert "submitted skill does not match verifier" in audit_jobs([tmp_path])["trials"][0]["issues"]


def test_empty_incomplete_and_corrupt_jobs_are_visible(tmp_path):
    assert not audit_jobs([tmp_path])["complete"]
    agent = tmp_path / "count__test/agent"
    agent.mkdir(parents=True)
    (agent / "trajectory.json").write_text("{")
    report = audit_jobs([tmp_path])
    assert not report["complete"]
    assert len(report["trials"][0]["issues"]) == 3
    assert report["totals"]["transcripts"] == report["totals"]["skills"] == 0
