"""Check step-four phase reconstruction on the scaled integer F(2,3) lattice."""

import argparse
from itertools import product
import json
from pathlib import Path
from random import Random

from check_paired_winograd_tile import (
    CHANNELS, OUTPUTS, PLANES, SCALED_WEIGHT_TRANSFORM, SOURCE_TRANSFORM,
    examples, transform,
)
from check_shared_dyadic_error import rounded
from check_winograd_joint_phase import (
    C, FORMS, INNER, LEFT, RIGHT, SINGLE_FORMS, describe, outer_terms, outputs,
    paired_returns,
)
from check_winograd_phase_return import LIMIT, fp32


MIDDLES = ((0, 1), (1, 1), (2, 1), (1, 2), (3, 1))
PLUS = (0, 1, 2, 3, 5)
ORDER = (-1, 1, 0, 1)
TWICE_ORDER = ((0, 0, -1), *C, (1, 0, 1), (3, 2, -1))
BASIS = (C, LEFT, INNER, RIGHT)
STEP = 4
PERIOD = 2 * STEP


def decode_fields(paired, tags):
    low = {
        MIDDLES[0]: paired[0] % 4,
        MIDDLES[1]: (paired[1] & 1) + 2 * tags[1],
        MIDDLES[3]: (paired[3] - paired[0]) % 4,
        MIDDLES[4]: paired[5] % 4,
    }
    low[MIDDLES[2]] = (paired[2] - paired[1] + low[MIDDLES[1]]) % 4
    return {p: low[p] + (0 if i == 1 else 4 * tags[i])
            for i, p in enumerate(MIDDLES)}


def wire_return(paired, planes):
    tags = tuple((planes[p] % PERIOD) // (2 if i == 1 else 4)
                 for i, p in enumerate(MIDDLES))
    tagged = dict(zip(PLUS, tags, strict=True))
    raw = []
    opened = []
    for index, value in enumerate(paired):
        if index not in tagged:
            raw.append(value)
            continue
        width = 2 if index == 1 else 1
        packed = (value << width) + tagged[index]
        on_wire = fp32(packed)
        assert on_wire == packed
        restored, field = divmod(int(on_wire), 1 << width)
        assert restored == value
        raw.append(restored)
        opened.append(field)
    assert tuple(opened) == tags
    recovered = decode_fields(raw, opened)
    assert all(r == planes[p] % PERIOD for p, r in recovered.items())
    return tuple(raw), recovered


def corrected_pairs(paired, phases):
    result = []
    for value, (operands, _) in zip(paired, FORMS, strict=True):
        if len(operands) == 1:
            result.append(rounded(value, STEP))
        else:
            (middle, sign), = ((p, s) for p, s in operands if p in phases)
            prefix = sign * phases[middle]
            result.append(rounded(value - prefix, STEP) + rounded(prefix, STEP))
    return outputs(FORMS, result)


def separate_reference(planes):
    return outputs(SINGLE_FORMS, [rounded(planes[p], STEP) for p in PLANES])


def check_one(planes):
    raw, phases = wire_return(paired_returns(planes), planes)
    assert corrected_pairs(raw, phases) == separate_reference(planes)


def kernel_shift(middle_row, row0, row2, row3, vertical):
    t = (4 * row0, 2 * middle_row, 2 * middle_row + 4 * row2, 4 * row3)
    return {p: t[p[0]] * ORDER[p[1]] + (4 * vertical * ORDER[p[0]] if p[1] == 2 else 0)
            for p in PLANES}


def kernel_terms(middle_row, row0, row2, row3, vertical):
    parts = (
        (C, TWICE_ORDER, middle_row),
        (LEFT, TWICE_ORDER, row0),
        (INNER, TWICE_ORDER, -row2),
        (RIGHT, TWICE_ORDER, -row3),
        (TWICE_ORDER, INNER, -vertical),
    )
    return [term for a, b, q in parts for term in outer_terms(a, b, q)]


def vary(planes, shift):
    return {p: planes[p] + shift[p] for p in PLANES}


def check_kernel():
    knobs = list(product(range(4), *([range(2)] * 4)))
    candidates = []
    fixed_filters = None
    for setting in knobs:
        analytic = kernel_shift(*setting)
        terms = kernel_terms(*setting)
        # Within the whole kernel family the same raw filters are used.
        keys = [term[:4] for term in terms]
        if fixed_filters is None:
            fixed_filters = keys
        assert keys == fixed_filters and all(abs(term[4]) <= 3 for term in terms)
        actual = describe(terms)
        assert actual == analytic and not any(paired_returns(actual))
        check_one(actual)
        candidates.append(analytic)
    assert len({tuple(s[p] % PERIOD for p in MIDDLES) for s in candidates}) == 64
    return fixed_filters, candidates


def search_output_witness(shifts):
    rng = Random(538)
    best = None
    for _ in range(512):
        coefficients = [rng.randrange(8) for _ in range(16)]
        terms = [term for (a, b), scale in zip(product(BASIS, repeat=2), coefficients, strict=True)
                 for term in outer_terms(a, b, scale)]
        base = describe(terms)
        reference = paired_returns(base)
        distinct = {separate_reference(vary(base, shift)) for shift in shifts}
        if best is None or len(distinct) > best["distinct_rounded_tiles"]:
            best = dict(distinct_rounded_tiles=len(distinct), base_impulses=terms,
                        paired_returns=reference, output_examples=sorted(distinct)[:8])
        if len(distinct) == 64:
            break
    assert best is not None
    base = describe(best["base_impulses"])
    for shift in shifts:
        planes = vary(base, shift)
        assert paired_returns(planes) == best["paired_returns"]
        check_one(planes)
    return best


def complete_tiles():
    names = []
    for name, patches, filters in examples():
        source = [transform(patch, SOURCE_TRANSFORM) for patch in patches]
        for lane in filters:
            weights = [transform(kernel, SCALED_WEIGHT_TRANSFORM) for kernel in lane]
            planes = {p: sum(a[p] * b[p] for a, b in zip(source, weights, strict=True))
                      for p in PLANES}
            check_one(planes)
        assert len(filters) == OUTPUTS
        names.append(name)
    return names


def run():
    fixed, shifts = check_kernel()
    witness = search_output_witness(shifts)
    assert len(fixed) + len(witness["base_impulses"]) <= CHANNELS
    assert 4 * (2 * CHANNELS * LIMIT**2) + 3 < 1 << 24
    return dict(kernel_phase_vectors=len(shifts), fixed_kernel_impulses=fixed,
                representative_channels=len(fixed) + len(witness["base_impulses"]),
                observed_output_witness=witness, constructed_tiles=complete_tiles(),
                plus_issue_tags=[1, 2, 1, 1, 1],
                separate_reference_step=STEP)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = run()
    print({k: v for k, v in data.items() if k != "observed_output_witness"})
    print("distinct exact outputs at one paired return =", data["observed_output_witness"]["distinct_rounded_tiles"])
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
