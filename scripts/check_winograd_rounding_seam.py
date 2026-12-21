"""Verify translated rounding at a K seam and exact original-sum fallback."""

import argparse
from itertools import product
import json
from pathlib import Path

from check_paired_winograd_tile import (
    OUTPUTS, PLANES, SCALED_WEIGHT_TRANSFORM, SOURCE_TRANSFORM,
    examples, inverse, issue_forms, output_column, transform,
)
from check_shared_dyadic_error import rounded


def translated(prefix, value, step):
    residue = prefix % (2 * step)
    return residue + rounded(prefix + value - residue, step)


def translated_single_bit(prefix, value, step):
    assert prefix % step == 0
    if step == 1:
        return prefix + value
    quotient, fraction = divmod(prefix + value, step)
    tie_up = (quotient & 1) ^ ((prefix // step) & 1)
    up = fraction > step // 2 or (fraction == step // 2 and tie_up)
    return (quotient + up) * step


def separate_forms_at_egress(first, last, step):
    if step == 1:
        return first + last
    total_code, total_remainder = divmod(first + last, step)
    quotient_one, remainder_one = divmod(first % (2 * step), step)
    remainder_two = (total_remainder - remainder_one) % step
    borrow = total_remainder < remainder_one
    quotient_two = total_code - quotient_one - borrow
    half = step // 2
    up_one = remainder_one > half or (remainder_one == half and quotient_one % 2 == 1)
    up_two = remainder_two > half or (remainder_two == half and quotient_two % 2 == 1)
    carry = int(up_one) + int(up_two) - int(borrow)
    assert carry in (-1, 0, 1)
    return (total_code + carry) * step


def check_state():
    cases = 0
    for exponent in range(1, 7):
        step = 1 << exponent
        patterns = {}
        for residue in range(2 * step):
            prefix = rounded(residue, step)
            parity = (prefix // step) % 2
            raw_delta = residue - prefix
            patterns[residue] = (parity, raw_delta)
            assert (step * parity + raw_delta) % (2 * step) == residue
        assert len(set(patterns.values())) == 2 * step
        assert {error for parity, error in patterns.values() if parity == 0} == set(
            range(-step // 2, step // 2 + 1))
        assert {error for parity, error in patterns.values() if parity == 1} == set(
            range(-step // 2 + 1, step // 2))
        for first, last in product(range(-18, 19), repeat=2):
            prefix = rounded(first, step)
            total = prefix + last
            ref = prefix + rounded(last, step)
            assert total + (first - prefix) == first + last
            assert translated(prefix, last, step) == translated_single_bit(prefix, last, step) == ref
            assert separate_forms_at_egress(first, last, step) == ref
            cases += 1
    assert translated_single_bit(0, 6, 4) == 8
    assert translated_single_bit(4, 2, 4) == 4
    return cases


def check_mixed():
    cases = 0
    for steps in product((1, 2, 4, 8), repeat=3):
        ordered = tuple(sorted(steps, reverse=True))
        for values in product(range(-5, 6), repeat=3):
            prefix = 0
            for value, step in zip(values, ordered, strict=True):
                prefix = translated_single_bit(prefix, value, step)
            assert prefix == sum(rounded(v, w) for v, w in zip(values, ordered, strict=True))
            prefix = 0
            for value, step in zip(values, steps, strict=True):
                prefix = translated(prefix, value, step)
            assert prefix == sum(rounded(v, w) for v, w in zip(values, steps, strict=True))
            cases += 1
    return cases


def verify_tile(patches, filters):
    forms = issue_forms()
    separate = [(((plane, 1),), output_column(*plane)) for plane in PLANES]
    activations = [transform(patch, SOURCE_TRANSFORM) for patch in patches]
    weights = [[transform(kernel, SCALED_WEIGHT_TRANSFORM) for kernel in lane] for lane in filters]
    by_plane = {plane: [sum(a[plane] * b[plane] for a, b in zip(activations, lane, strict=True))
                         for lane in weights] for plane in PLANES}
    scenarios = [
        {p: d for p in PLANES} for d in (2, 4, 8, 16)
    ] + [{(i, j): 1 << (1 + (i + j) % 3) for i, j in PLANES}]
    for steps in scenarios:
        reference = [[rounded(x, steps[p]) for x in by_plane[p]] for p in PLANES]
        pairs = []
        for operands, _ in forms:
            ordered = sorted(operands, key=lambda term: -steps[term[0]])
            lanes = []
            for lane in range(OUTPUTS):
                state = 0
                for plane, sign in ordered:
                    state = translated_single_bit(state, sign * by_plane[plane][lane], steps[plane])
                lanes.append(state)
            pairs.append(lanes)
        exact = inverse(separate, reference)
        assert inverse(forms, pairs) == exact
        assert inverse(forms[:5], pairs[:5])[0] == exact[0]
    return len(scenarios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = {name: verify_tile(patches, weights) for name, patches, weights in examples()}
    data = dict(signed_pairs=check_state(), signed_mixed_triples=check_mixed(),
                tile_scenarios=checks,
                fixed_total_tie={"step": 4, "total": 6, "rounded_results": [8, 4]},
                branch_recovery="Residue modulo twice the step recovers both tie parity and discarded error.")
    print(data)
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
