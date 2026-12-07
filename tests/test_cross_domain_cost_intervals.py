from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_cross_domain_winograd_digits import interval


def point(arrays, reads):
    return dict(array_vectors=arrays, weight_row_equivalents=reads)


@pytest.mark.parametrize(
    "candidate,others,expected",
    [
        (
            point(1, 10),
            [point(3, 0), point(0, 30)],
            dict(lower_exclusive=5.0, upper_exclusive=20.0),
        ),
        (point(3, 10), [point(1, 0)], None),
        (point(1, 10), [point(1, 9)], None),
        (point(1, 0), [point(3, 10)], dict(lower_exclusive=0.0, upper_exclusive=None)),
        (point(1, 10), [point(1, 10)], dict(lower_exclusive=0.0, upper_exclusive=None)),
    ],
)
def test_analytic_lower_upper_and_dominated_resource_cases(candidate, others, expected):
    assert interval(candidate, others) == expected
