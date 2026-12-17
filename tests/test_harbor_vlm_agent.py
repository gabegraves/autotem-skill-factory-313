"""Unit tests for the clean-room Harbor VLMTemAgent and run_harbor --ak plumbing."""
from __future__ import annotations

import re
from pathlib import Path

from autotem.paths import REPO_ROOT


def test_harbor_vlm_agent_source_has_no_host_rules_and_valid_syntax() -> None:
    p = REPO_ROOT / "autotem" / "harbor_vlm_agent.py"
    txt = p.read_text(encoding="utf-8")
    compile(txt, str(p), "exec")
    assert "VLMTemAgent" in txt
    assert "clean_room_no_host_rules" in txt
    assert "run_bash" in txt and "view_image" in txt
    assert not re.search(r"/home/(?!agent\b)", txt) and "/Users/" not in txt
    assert "AGENTS.md" not in txt or "zero host `AGENTS.md`" in txt


def test_run_harbor_accepts_ak_flag() -> None:
    p = REPO_ROOT / "scripts" / "run_harbor.py"
    txt = p.read_text(encoding="utf-8")
    compile(txt, str(p), "exec")
    assert '"--ak"' in txt
    assert "for ak in args.ak" in txt
