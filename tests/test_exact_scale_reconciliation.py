from fractions import Fraction
from itertools import product
from math import gcd
from pathlib import Path
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_scale_reconciliation import contiguous_parts, minimum_lifted_peak


def summarize(scales, codes):
    return (np.asarray(scales, dtype=np.float32),
            np.asarray([gcd(*row) for row in codes], dtype=np.int16),
            np.asarray([max(map(abs, row)) for row in codes], dtype=np.int16))


def brute_admission(scales, codes, limit):
    values = [Fraction(float(scale)) * code
              for scale, row in zip(scales, codes, strict=True) for code in row]
    anchor = next((abs(value) for value in values if value), None)
    if anchor is None:
        return True
    # Any valid integer representation assigns this coordinate code 1..limit.
    for code in range(1, limit + 1):
        scalar = anchor / code
        normalized = [value / scalar for value in values]
        if all(value.denominator == 1 and abs(value) <= limit for value in normalized):
            return True
    return False


def test_unequal_scales_can_merge_when_actual_codes_supply_headroom():
    assert minimum_lifted_peak(*summarize([1, 2], [[-126, 2], [63, 1]])) == 63
    assert minimum_lifted_peak(*summarize([1, 1.5], [[126, 3], [84, 2]])) == 42
    assert minimum_lifted_peak(*summarize([1, 2], [[127, 1], [127, 1]])) == 254


def test_subnormal_scales_are_exact_dyadics_without_float_product_underflow():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    assert minimum_lifted_peak(*summarize([tiny, 2 * tiny], [[127, 1], [127, 1]])) == 254


def test_zero_atoms_do_not_create_spurious_partials():
    data = summarize([0, 1, 0, 2, 0], [[0], [127, 1], [0], [127, 1], [0]])
    assert contiguous_parts(*data) == ((0, 3), (3, 5))
    assert contiguous_parts(*summarize([0, 1], [[0], [0]])) == ()


def test_exact_admission_matches_independent_scalar_search():
    generator = random.Random(20261209)
    for _ in range(96):
        scales = [generator.choice([0.5, 1, 1.5, 2]) for _ in range(3)]
        codes = [[generator.randrange(-7, 8) for _ in range(3)] for _ in scales]
        peak = minimum_lifted_peak(*summarize(scales, codes))
        for limit in (3, 7, 127):
            assert (peak <= limit) == brute_admission(scales, codes, limit)


def test_contiguous_greedy_matches_every_partition_on_small_rows():
    for scales in product((0.5, 1, 1.5, 2), repeat=4):
        data = summarize(scales, [[127, 1]] * 4)
        feasible = []
        for mask in range(8):
            cuts = [0] + [i + 1 for i in range(3) if mask & (1 << i)] + [4]
            if all(minimum_lifted_peak(*(field[a:b] for field in data)) <= 127
                   for a, b in zip(cuts[:-1], cuts[1:], strict=True)):
                feasible.append(len(cuts) - 1)
        assert len(contiguous_parts(*data)) == min(feasible)


@pytest.mark.parametrize("scales,divisors,peaks", [
    ([0], [1], [127]), ([1], [2], [127]), ([float("nan")], [1], [1]),
    ([1], [0], [1]), ([1], [1], [128]),
])
def test_invalid_summary_is_rejected(scales, divisors, peaks):
    with pytest.raises(ValueError):
        minimum_lifted_peak(np.array(scales, dtype=np.float32),
                            np.array(divisors, dtype=np.int16), np.array(peaks, dtype=np.int16))


def test_existing_pot_continuation_preserves_a_real_overlapping_query():
    from probe_exact_local_scales import analyze

    source = np.zeros((1, 128, 6, 6), dtype=np.float32)
    source[0, 0, 0, 0] = 1.25
    source[0, 127, 0, 0] = 127
    source[0, 127, 0, 1] = 254
    arrays, summary = analyze(source)
    assert arrays["g0_pot_plain_early_changes"][0, 0] == 1
    assert not np.any(arrays["g0_pot_continuation_changes"])
    assert arrays["g0_linear_minimum_signed_bits"][0, 0] == 9
    assert arrays["g0_pot_minimum_contiguous_parts"][0, 0] == 2
    assert summary["source_pot9_payload_bytes"] == 36 * 146
