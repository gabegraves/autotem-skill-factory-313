"""Unit tests and planted-cheat self-tests for Stage-0 compliance, proxy isolation, and split locks."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from autotem.compliance import (
    MicroscopeProxy,
    check_skill_file,
    check_skill_source,
    get_captured_frames,
    get_proxy_trace,
)
from autotem.factory import extract_python_block
from autotem.harbor_dev_server import _validate_probe_source
from autotem.paths import REPO_ROOT, load_verified_splits
from autotem.prompts.templates import (
    TASK_BRIEFS,
    build_oneshot_prompt,
    build_repair_prompt,
)

VALID_SKILL = '''
import math
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {
    "name": "tem_autofocus",
    "task": "tem_autofocus",
    "instrument": "TEM",
    "description": "Clean test skill.",
    "parameters": {},
}

def run(microscope):
    microscope.optics.focusing.tem.defocus = 0.0
    return {"defocus_m": 0.0}
'''


def test_valid_skill_passes_compliance():
    rep = check_skill_source(VALID_SKILL)
    assert rep.ok, rep.violations
    assert rep.skill_meta["task"] == "tem_autofocus"


@pytest.mark.parametrize(
    "bad_snippet,expected_substr",
    [
        ('import requests\n' + VALID_SKILL, "banned import 'requests'"),
        ('import anthropic\n' + VALID_SKILL, "banned import 'anthropic'"),
        ('from openai import OpenAI\n' + VALID_SKILL, "banned import from 'openai'"),
        ('import subprocess\n' + VALID_SKILL, "banned import 'subprocess'"),
        (
            VALID_SKILL.replace(
                'return {"defocus_m": 0.0}',
                'x = microscope.service.autoscript.server.configuration.get_value("twin.metrics")\n    return {"defocus_m": 0.0}',
            ),
            "banned attribute access '.service'",
        ),
        (
            VALID_SKILL.replace(
                'return {"defocus_m": 0.0}',
                'k = "twin.mtruth"\n    return {"defocus_m": 0.0}',
            ),
            "forbidden string fragment 'twin.'",
        ),
        (
            VALID_SKILL.replace(
                'return {"defocus_m": 0.0}',
                'eval("1+1")\n    return {"defocus_m": 0.0}',
            ),
            "banned call 'eval()'",
        ),
        ("SKILL = {'name': 'x'}\ndef run(m): return {}\n", "missing required key 'task'"),
        ("SKILL = {'name':'a','task':'a','instrument':'TEM','description':'d','parameters':{}}\n", "Missing top-level def run"),
    ],
)
def test_planted_cheats_are_rejected(bad_snippet: str, expected_substr: str):
    rep = check_skill_source(bad_snippet)
    assert not rep.ok
    assert any(expected_substr in v for v in rep.violations), rep.violations


@pytest.mark.parametrize("snippet,blocked", [
    ("import builtins as b", "builtins"),
    ("from gc import collect", "gc"),
    ("lookup = object.__getattribute__", "__getattribute__"),
    ("def check(m): return m._raw_microscope", "_raw_microscope"),
    ("def check(m): return getattr(m, 'ser' + 'vice')", "dynamic attribute"),
])
def test_disallowed_access_in_probes_and_submissions(snippet, blocked):
    assert any(blocked in v for v in _validate_probe_source(snippet))
    report = check_skill_source(VALID_SKILL + "\n" + snippet)
    assert not report.ok and any(blocked in v for v in report.violations)


def test_public_metadata_lookup_allowed():
    snippet = 'def check(m): return getattr(m, "optics", None)'
    assert not _validate_probe_source(snippet)
    assert check_skill_source(VALID_SKILL + "\n" + snippet).ok


def test_controls_pass_compliance():
    controls_dir = REPO_ROOT / "autotem" / "controls"
    files = sorted(controls_dir.glob("*.py"))
    assert len(files) == 4
    for f in files:
        rep = check_skill_file(f)
        assert rep.ok, f"{f.name}: {rep.violations}"


def test_microscope_proxy_blocks_service_and_logs_images():
    class _FakeImg:
        def __init__(self):
            self.data = np.full((512, 512), 1000, dtype=np.uint32)
            self.metadata = SimpleNamespace(
                binary_result=SimpleNamespace(pixel_size=SimpleNamespace(x=1e-9))
            )

    class _FakeFocusing:
        def __init__(self):
            self.defocus = 1e-6

    class _FakeScope:
        def __init__(self):
            self.service = SimpleNamespace(autoscript=SimpleNamespace(server="SECRET"))
            self.optics = SimpleNamespace(focusing=SimpleNamespace(tem=_FakeFocusing()))
            self.acquisition = SimpleNamespace(acquire_camera_image=lambda cam, sz, exp: _FakeImg())

    proxy = MicroscopeProxy(_FakeScope())
    with pytest.raises(PermissionError):
        _ = proxy.service

    proxy.optics.focusing.tem.defocus = 0.0
    img = proxy.acquisition.acquire_camera_image("BM_CETA", 512, 0.2)
    assert img.data.shape == (512, 512)

    trace = get_proxy_trace(proxy)
    assert trace["n_calls"] == 2
    assert trace["n_images"] == 1
    assert trace["images"][0]["pixel_size_nm"] == 1.0
    assert not get_captured_frames(proxy)
    for full, n in ((False, 256), (True, 512)):
        recorder = MicroscopeProxy(_FakeScope(), capture_frames=True, full_resolution=full)
        recorder.acquisition.acquire_camera_image("BM_CETA", 512, 0.2)
        assert get_captured_frames(recorder)[0]["array"].shape == (n, n)


def test_local_replay_lock_and_disjointness():
    from autotem.paths import SPLITS_PATH

    assert SPLITS_PATH.name == "replay.json"
    doc = load_verified_splits()
    assert doc["_lock_verified"]
    sp = doc["splits"]
    assert set(sp) == {"smoke_seeds", "dev_seeds", "val_seeds"}
    assert sp["smoke_seeds"] == sp["dev_seeds"][:2] == [1, 2]
    assert sp["dev_seeds"] == [1, 2, 4, 12, 20, 26]
    assert sp["val_seeds"] == [51, 53, 54, 55, 57, 68]
    assert set(sp["dev_seeds"]).isdisjoint(sp["val_seeds"])
    assert sorted(doc["official_tasks"]) == sorted(p.stem for p in (REPO_ROOT / "skills").glob("*.py"))


def test_prompts_contain_no_simulator_source_constants():
    for task in TASK_BRIEFS:
        prompt = build_oneshot_prompt(task)
        assert "0.4786" not in prompt
        assert "83.77" not in prompt
        assert "twin.metrics" not in prompt
    rep_prompt = build_repair_prompt("tem_autofocus", VALID_SKILL, [{"seed": 1, "ok": False}], 1)
    assert "Bounded Repair Turn 1/2" in rep_prompt
    esc_prompt = build_repair_prompt("tem_autofocus", VALID_SKILL, [{"seed": 1, "ok": False}], 3, premise_escalation=True)
    assert "TWO-STRIKE PREMISE ESCALATION" in esc_prompt


def test_extract_python_block():
    code = extract_python_block("Here is code:\n```python\nx = 1\n```\nDone.")
    assert code == "x = 1\n"


@pytest.mark.parametrize("by_keyword", [False, True])
def test_proxy_records_advanced_camera_acquisitions(by_keyword):
    from autoscript_tem_microscope_client.enumerations import (
        CameraType,
        FixedReadoutArea,
    )
    from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings

    settings = CameraAcquisitionSettings(CameraType.BM_CETA, 512, 0.16, fixed_readout_area=FixedReadoutArea.HALF)
    image = SimpleNamespace(data=np.arange(512 * 512, dtype=np.int32).reshape(512, 512))
    camera = SimpleNamespace(acquire_camera_image_advanced=lambda settings: image)
    proxy = MicroscopeProxy(SimpleNamespace(acquisition=camera), capture_frames=True)
    acquire = proxy.acquisition.acquire_camera_image_advanced
    result = acquire(settings=settings) if by_keyword else acquire(settings)
    assert result is image
    trace = get_proxy_trace(proxy)
    assert trace["n_images"] == trace["n_calls"] == 1
    stats = trace["images"][0]
    assert trace["calls"][0]["image"] == stats
    assert (stats["requested_size"], stats["exposure_s"]) == (512, 0.16)
    np.testing.assert_array_equal(get_captured_frames(proxy)[0]["array"], image.data[::2, ::2])
