"""Finite distinguishability under a common activation anchor with clipping."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

from check_activation_anchor import anchor, ceil_ratio, variants
from check_activation_lift import LEVELS
from check_activation_beats import GRID, HALF, bf16, nearest


COPIES = 32


def multiplier(peak, level, alpha):
    return min(8, max(1, ceil_ratio(peak * level, 16 * 7 * alpha)))


def peak_proof(max_early, m):
    """Prove that even a joint 4 x 4 search has to keep the late peak."""
    assert m == bf16(m) and 12 * m > 16 * max_early
    full = anchor(m, 56)
    possible = {multiplier(max_early, level, full) for level in LEVELS}
    assert len(possible) == 1
    step = full * possible.pop()
    assert max_early <= 7 * step
    assert multiplier(m, 16, full) == 8 and nearest(m, 8 * full) == 7
    # Bound for every early vector whose peak does not exceed this cover.
    four_times_error_limit = HALF * step ** 2 + 4 * COPIES * (m - 56 * full) ** 2
    minimum = None
    for level in LEVELS[:-1]:
        clipped = anchor(m * level, 16 * 56)
        overshoot = m - 56 * clipped
        assert overshoot > 0
        lower = 4 * COPIES * overshoot ** 2
        gap = F(lower - four_times_error_limit, 4 * m ** 2)
        assert gap > 0
        minimum = min(gap, minimum) if minimum is not None else gap
    return step, minimum


def test_response(left, right, peak, step):
    """Check all implemented selectors directly on one common continuation."""
    late = [peak] * COPIES + [0] * (HALF - COPIES)
    choices = variants([left, right, GRID] + [0] * (HALF - 3) + late)
    for name in ("anchor", "four", "sixteen"):
        _, alpha, c = choices[name]
        assert c[0] != c[1] and alpha * c[0] == step * nearest(left, step)
        assert alpha * c[1] == step * nearest(right, step)


def moderate():
    # A coordinate equal to one fixes the first peak. All remaining entries
    # can vary independently, including the first 96 independent columns.
    probes = [n * (GRID // 64) for n in range(171, 192)]
    tests = [peak_proof(GRID, m) for m in probes]
    steps = [s for s, _ in tests]
    assert all(s == 3 * anchor(m, 56) for s, m in zip(steps, probes, strict=True))
    values = [0] + [n << (149 + e - 7) for e in range(-4, 0) for n in range(128, 256)] + [GRID]
    representatives = {}
    for value in values:
        assert bf16(value) == value
        profile = tuple(nearest(value, s) for s in steps)
        representatives.setdefault(profile, value)
    distinct = list(representatives.items())
    for (a, v), (b, w) in zip(distinct, distinct[1:]):
        assert all(i <= j for i, j in zip(a, b, strict=True))
        k = next(k for k, (i, j) in enumerate(zip(a, b, strict=True)) if i < j)
        test_response(v, w, probes[k], steps[k])
    count = len(distinct)
    return dict(levels=count, operand_bits=(count ** 127 - 1).bit_length(),
                accumulator_bits=(count ** 96 - 1).bit_length(),
                min_clipping_excess=str(min(gap for _, gap in tests)),
                representatives=[str(F(v, GRID)) for _, v in distinct])


def wide():
    scale = [(128 + 3 * (q % 40)) << (149 + q // 40 - 7) for q in range(128)]
    gaps = []
    for v, w in zip(scale, scale[1:]):
        limit = 112 * v
        unit = 1 << (limit.bit_length() - 8)
        m = (limit // unit + 1) * unit
        step, gap = peak_proof(scale[-1], m)
        # Smaller early peaks cannot change a multiplier already at one.
        assert step == anchor(m, 56) and 2 * v < step < 2 * w
        test_response(v, w, m, step)
        gaps.append(gap)
    return dict(levels=len(scale), operand_bits=7 * 128, accumulator_bits=7 * 96,
                min_clipping_excess=str(min(gaps)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = dict(late_peaks=COPIES, wide=wide(), moderate=moderate())
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
