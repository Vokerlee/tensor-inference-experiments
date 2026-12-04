"""Offsets preserve the previous split and keep an adjacent holdout disjoint."""

from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vision_sample_indices import select


def test_zero_offset_preserves_previous_rule_and_new_range_is_disjoint():
    samples = [(str(i), i // 50) for i in range(500)]
    rng = random.Random(20261122)
    expected = []
    for label in range(10):
        available = [i for i, (_, target) in enumerate(samples) if target == label]
        rng.shuffle(available)
        expected.extend(available[8:18])
    rng.shuffle(expected)
    assert select(samples, 10) == expected
    holdout = select(samples, 20, offset=10)
    assert len(holdout) == len(set(holdout)) == 200
    assert not set(expected).intersection(holdout)
    assert all(
        sum(samples[i][1] == label for i in holdout) == 20 for label in range(10)
    )
