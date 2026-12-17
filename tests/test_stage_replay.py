"""The new and historical replays must stay distinguishable even at 100% success."""

import json

import pytest

from scripts.check_receipts import DATA, REPO_ROOT, verify_local


def test_historical_grades_cannot_be_relabeled_as_exact_moves(tmp_path):
    # Use the same skill hashes to isolate the version check.
    for n in (3, 6):
        name = f"upstream_val{n}.json"
        receipt = json.loads((DATA / name).read_text())
        (tmp_path / name).write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Upstream version"):
        verify_local(tmp_path, "baseline", timed_only=True, exact_stage=True)


def test_public_replay_matches_setup_pins():
    setup = (REPO_ROOT / "scripts/setup_env.sh").read_text()
    for n in (3, 6):
        receipt = json.loads((REPO_ROOT / f"results/checked_e87da64/upstream_val{n}.json").read_text())
        assert f'EDMORE_COMMIT="{receipt["twin"]}"' in setup
        assert f'MLM3_COMMIT="{receipt["grader"]}"' in setup
