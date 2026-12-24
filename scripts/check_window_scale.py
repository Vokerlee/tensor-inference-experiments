"""Exact interval certificates and a constructive paired scale format."""
import argparse
import json
from itertools import product
from pathlib import Path


PREDICATES = {
    "none": (0, 0, 0, 0),
    "sign": (0, 0, 1, 1),
    "magnitude": (1, 0, 0, 1),
    "parity": (0, 1, 0, 1),
    "both": (0, 1, 2, 3),
}


def observations(labels, scale_states):
    """Integer units of 1/16. No finite-width assumption about either encoder."""
    levels = (-3, -1, 1, 3)
    records = set()
    for a, b, c, d in product(levels, repeat=4):
        tag = labels[levels.index(a)]
        first = 16 * (a+b+c)
        for state in scale_states:
            records.add((tag, first, 16*(b+c+d) + state*d))
    return sorted(records)


def representable(word):
    # BF16 has eight significant bits. A scaled integer here has no smaller bit than 2^-4.
    return abs(word) < 256


def certificate(labels, states, radius):
    records = observations(labels, states)
    lower = []
    code = []
    for tag, x, y in records:
        if not any(t == tag and max(abs(x-u), abs(y-v)) <= radius for t, u, v in code):
            lower.append((tag, x, y))
            code.append((tag, x, y+radius))
    # Verify an upper and a lower certificate directly, without a gap or orbit formula.
    assert all(any(t == tag and max(abs(x-u), abs(y-v)) <= radius for t, u, v in code)
               for tag, x, y in records)
    assert all(t != tag or max(abs(x-u), abs(y-v)) > 2*radius
               for index, (tag, x, y) in enumerate(lower) for t, u, v in lower[:index])
    assert all(representable(x) and representable(y) for t, x, y in code)
    return dict(count=len(code), witness=lower, reconstruction=code)


def nominal_groups():
    groups = {}
    for a, b, c, d in product((-3, -1, 1, 3), repeat=4):
        groups.setdefault((a+b+c, b+c+d, int(a > 0)), set()).add(d)
    robust = []
    separated = []
    for label, offsets in sorted(groups.items()):
        assert max(offsets)-min(offsets) <= 2
        if max(map(abs, offsets)) > 2:
            separated.append(label)
        else:
            assert max(offsets | {0}) - min(offsets | {0}) <= 2
            robust.append(label)
    return dict(common=robust, needs_scale=separated)


def verify_blocks():
    # A two-bit low part leaves one digit in 0..18.
    checked = {}
    for length, width in ((4, 17), (2, 9)):
        for digits in product(range(19), repeat=length):
            value = sum(d * 19**i for i, d in enumerate(digits))
            assert value < 2**width
            for expected in digits:
                quotient = (value * 220753) >> 22
                assert value - 19*quotient == expected
                value = quotient
            assert value == 0
        checked[length] = 19**length
    assert all(4*(index >> 2) + (index & 3) == index for index in range(76))
    assert 20 + 17 + 17 + 9 + 1 == 64
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proofs = {name: [certificate(labels, (1,), radius) for radius in range(4)]
              for name, labels in PREDICATES.items()}
    curves = {name: [case["count"] for case in cases] for name, cases in proofs.items()}
    assert curves["none"] == [112, 74, 62, 58]
    assert curves["sign"] == [112, 76, 76, 76]
    assert curves["magnitude"] == [112, 94, 94, 90]
    groups = nominal_groups()
    common, separate = len(groups["common"]), len(groups["needs_scale"])
    assert (common, separate) == (20, 56)
    mixed = certificate(PREDICATES["sign"], (0, 1), 1)
    assert mixed["count"] == common + 2*separate
    counts = {lanes: 2*76**(5*lanes)-20**(5*lanes) for lanes in (1, 2)}
    assert counts[1] > 2**32 and counts[2] <= 2**64
    result = dict(curves=curves, mode_counts=counts, radix_blocks=verify_blocks(),
                  common=common, separate=separate, proofs=proofs,
                  sign_both_modes=mixed, sign_groups=groups)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
