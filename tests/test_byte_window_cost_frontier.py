from fractions import Fraction
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from byte_window_cost_frontier import envelope, score, winner


def work(high, rows, centers=0):
    return dict(
        low_vectors=128,
        high_vectors=high,
        sparse_weight_rows=rows,
        nonzero_integer_center_vectors=centers,
    )


def test_stronger_baseline_changes_exact_breakpoints_and_closes_false_advantage():
    controls = {
        "binary/limit0": work(128, 0),
        "binary/limit4": work(80, 80),
        "binary/limit16": work(20, 200),
        "header/limit8": work(10, 160),
    }
    intervals = envelope(controls)
    assert intervals == [
        dict(
            from_ratio="0",
            until="1/2",
            baseline="binary/limit16",
            selected="header/limit8",
        ),
        dict(
            from_ratio="1/2",
            until="3/5",
            baseline="binary/limit4",
            selected="header/limit8",
        ),
        dict(
            from_ratio="3/5",
            until="59/80",
            baseline="binary/limit0",
            selected="header/limit8",
        ),
        dict(
            from_ratio="59/80",
            until=None,
            baseline="binary/limit0",
            selected="binary/limit0",
        ),
    ]
    # Above59/80 the dense baseline defeats the apparently faster header, even
    # though header still looks cheaper against the weak fixed limit16.
    assert score(controls["header/limit8"], Fraction(1), Fraction(0)) < score(
        controls["binary/limit16"], Fraction(1), Fraction(0)
    )


def test_envelope_winners_match_brute_force_inside_each_interval():
    controls = {
        "binary/limit0": work(128, 0, 100),
        "binary/limit16": work(10, 280, 100),
        "header/limit4": work(70, 90, 20),
        "header/limit16": work(5, 270, 120),
    }
    for center in (Fraction(0), Fraction(1, 64), Fraction(1)):
        regions = envelope(controls, center_cost=center)
        assert regions[0]["from_ratio"] == "0" and regions[-1]["until"] is None
        for region in regions:
            first = Fraction(region["from_ratio"])
            last = Fraction(region["until"]) if region["until"] else first + 10
            sample = (first + last) / 2
            assert winner(controls, sample, center) == region["selected"]
            binary = {
                key: value
                for key, value in controls.items()
                if key.startswith("binary/")
            }
            assert winner(binary, sample, center) == region["baseline"]


def test_envelope_requires_a_real_baseline():
    with pytest.raises(ValueError, match="binary"):
        envelope({"header/limit4": work(0, 5)})
