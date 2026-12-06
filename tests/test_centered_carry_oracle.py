"""Histogram-window oracle checked against scalar candidate enumeration."""

import numpy as np
import pytest

from audit_centered_carry_codes import oracle


@pytest.mark.parametrize("mode", ("sign", "midrange", "exhaustive"))
@pytest.mark.parametrize("price", (0, 1, 2, 4))
def test_histogram_oracle_against_scalar(mode, price):
    rng = np.random.default_rng(8156)
    q = rng.integers(-255, 256, (6, 256), dtype=np.int32)
    q[0] = 0
    q[1] = np.arange(256)
    q[2] = -np.arange(256)
    centers, degrees, scores, _, _ = oracle(q, mode, price)
    for i, row in enumerate(q):
        candidates = [0]
        if mode == "sign":
            candidates += [-127, 128]
        elif mode == "midrange":
            candidates += [
                max(-127, min(128, (int(min(row)) + int(max(row)) + 1) // 2))
            ]
        else:
            candidates += list(range(-127, 129))
        score = lambda c: sum(
            v - c < -128 or v - c > 127 for v in map(int, row)
        ) + price * (c != 0)
        center = min(candidates, key=score)
        assert centers[i] == center
        assert scores[i] == score(center)
        assert degrees[i] == score(center) - price * (center != 0)
