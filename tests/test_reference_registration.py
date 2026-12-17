"""The origin must survive contrast reversal and a misleading first image."""

import json

import numpy as np
import pytest

from autotem.evaluator import _load_skill_module
from autotem.paths import ensure_vendor_paths
from scripts.replay_alignment import IMAGES, STUDY, replay
from skills import find_particles as locator


@pytest.mark.parametrize("sign", [-1, 1])
def test_anchor_uses_overlapping_views_for_both_contrast_signs(sign):
    rng = np.random.default_rng(21)
    specimen = rng.normal(size=(880, 880)).astype(np.float32)

    def image(x, y):
        return specimen[y + 180 : y + 692, x + 180 : x + 692]

    # Give the reference a distracting copy of a feature unique to the first
    # image. The other two overlaps still agree on the true origin.
    positions = [(-150, -150), (150, -150), (150, 150)]
    reference = image(0, 0).copy()
    reference[360:490, 160:290] += 15 * image(*positions[0])[:130, :130]
    anchor = locator._pad_spectrum(sign * reference)
    tiles = [locator._pad_spectrum(image(*p)) for p in positions]
    offset, _ = locator._linear_shift(sign * anchor, tiles[0])
    assert np.linalg.norm(offset - positions[0]) > 20
    aligned, centers, _ = locator._anchor_translation(sign * reference, [image(*p) for p in positions], 8.5)
    np.testing.assert_allclose(centers, np.array(positions) * 8.5, atol=0.5)
    np.testing.assert_array_equal(aligned, sign * anchor)


def test_weak_reference_displacement_and_strong_reference_control():
    """The weak anchor was off by 17 nm. Absolute contrast alone also hurt clear cases."""
    ensure_vendor_paths()
    from mlm3 import skills

    previous, _ = _load_skill_module(STUDY / "revised/find_particles.py")
    records = json.loads((IMAGES / "survey_pairs.json").read_text())["surveys"]
    with np.load(IMAGES / "survey_pairs.npz", allow_pickle=False) as data:
        weak = replay(data, records[6], 6, skills, previous, locator)
        strong = replay(data, records[3], 3, skills, previous, locator)
    assert weak["previous"]["offset_nm"] > 15
    assert weak["revised"]["offset_nm"] < 5
    assert weak["revised"]["matched"] == weak["previous"]["matched"] == 16
    assert strong["revised"] == strong["previous"]
