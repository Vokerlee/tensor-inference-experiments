"""Check phase-carrying integer returns in the paired F(2,3) model."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
from itertools import product

from check_paired_winograd_tile import (
    CHANNELS, INVERSE_COLUMNS, OUTPUTS, PERIOD, PLANES, POSITIONS, RETURN_DELAY,
    SCALED_WEIGHT_TRANSFORM, SOURCE_TRANSFORM, check_calendar, dot, examples,
    inverse, issue_forms, output_column, transform,
)
from check_shared_dyadic_error import rounded


LIMIT = 127
PHASE_BITS = 2
PHASES = 1 << PHASE_BITS
ISSUE_TICKS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11)
INCOMING = tuple(2 if t in (*range(5), *range(7, 12)) else int(t in (5, 6))
                 for t in range(PERIOD))
TRIPLES = (*(tuple((i, j) for j in (0, 1, 3)) for i in range(4)), ((0, 2), (1, 2), (3, 2)))
MIDDLE = {triple[1] for triple in TRIPLES}
DELTA = (0, -1, 0, 1)


def fp32(value):
    return struct.unpack(">f", struct.pack(">f", value))[0]


def pack(value, residue):
    word = PHASES * value + residue
    wire = fp32(word)
    assert wire == word
    return wire


def unpack(word):
    return divmod(int(word), PHASES)


def fix_rounding(value, residue):
    return value + DELTA[residue] + DELTA[(value - residue) % PHASES]


def check_bounds():
    bound = 2 * CHANNELS * LIMIT**2
    packed_max = PHASES * bound + PHASES - 1
    assert packed_max < 1 << 24
    for value, remainder in product((-bound, -bound + 1, -1, 0, 1, bound - 1, bound), range(PHASES)):
        assert unpack(pack(value, remainder)) == (value, remainder)
    inverse_bound = 9 * CHANNELS * LIMIT**2
    assert 1 << 24 < inverse_bound < 1 << 25
    assert inverse_bound % 2 == 0
    assert fp32(inverse_bound) == inverse_bound
    assert fp32(inverse_bound - 2) == inverse_bound - 2
    assert fp32(inverse_bound - 1) != inverse_bound - 1
    assert fp32(8 * bound + 1) != 8 * bound + 1
    return dict(max_paired_dot=bound, max_tagged_integer=packed_max,
                maximum_inverse_even=inverse_bound, exact_binary32_integer_limit=1 << 24)


def check_triples():
    for a, b, c in product(range(-9, 10), repeat=3):
        value_plus, value_minus = a + b, c - b
        expected = rounded(a, 2) + rounded(b, 2), rounded(c, 2) - rounded(b, 2)
        actual = (
            fix_rounding(*unpack(pack(value_plus, b % PHASES))),
            fix_rounding(*unpack(pack(value_minus, -b % PHASES))),
        )
        assert actual == expected
    return 19**3


def verify_tile(patches, filters, forms):
    activations = [transform(patch, SOURCE_TRANSFORM) for patch in patches]
    weights = [[transform(kernel, SCALED_WEIGHT_TRANSFORM) for kernel in lane] for lane in filters]
    reference_forms = [(((plane, 1),), output_column(*plane)) for plane in PLANES]
    reference = []
    for plane in PLANES:
        reference.append([rounded(dot([a[plane] for a in activations],
                                      [w[plane] for w in lane]), 2)
                          for lane in weights])
    encoded = []
    for operands, _ in forms:
        outputs = []
        if len(operands) == 1:
            (plane, sign), = operands
            assert sign == 1
            lhs = [a[plane] for a in activations]
            for lane in weights:
                outputs.append(rounded(dot(lhs, [w[plane] for w in lane]), 2))
        else:
            (phase_plane, phase_sign), (later_plane, later_sign) = operands
            assert phase_plane in MIDDLE and later_plane not in MIDDLE
            phase_lhs = [a[phase_plane] for a in activations]
            later_lhs = [a[later_plane] for a in activations]
            for lane in weights:
                prefix = dot(phase_lhs, [phase_sign * w[phase_plane] for w in lane])
                suffix = dot(later_lhs, [later_sign * w[later_plane] for w in lane])
                outputs.append(fix_rounding(*unpack(pack(prefix + suffix, prefix % PHASES))))
        assert len(outputs) == OUTPUTS and all(v % 2 == 0 for v in outputs)
        encoded.append(outputs)
    assert inverse(forms, encoded) == inverse(reference_forms, reference)
    assert inverse(forms[:5], encoded[:5])[0] == inverse(reference_forms, reference)[0]


def moves(forms, tagged_extra, uniform_extra=0):
    updates = Counter()
    end = [-1] * 4
    for issue, (operands, column) in zip(ISSUE_TICKS, forms, strict=True):
        delay = uniform_extra + (tagged_extra if len(operands) == 2 else 0)
        live = [i for i, v in enumerate(column) if v]
        for offset, pos in enumerate(live):
            y, x = POSITIONS[pos]
            tick = issue + RETURN_DELAY + delay + offset // 2
            updates[tick, (y + x) % 2] += 1
            end[pos] = max(end[pos], tick)
    return dict(corner_ready=end[0], bank_peak=max(updates.values()),
                collision_slots=[[t, b] for (t, b), n in sorted(updates.items()) if n > 1])


def phase_residency(forms):
    uses = {}
    for issue, (operands, _) in zip(ISSUE_TICKS, forms, strict=True):
        for plane, _ in operands:
            if plane in MIDDLE:
                uses.setdefault(plane, []).append(issue + RETURN_DELAY)
    intervals = list(uses.values())
    assert len(intervals) == 5 and all(len(times) == 2 for times in intervals)
    peak = max(sum(a <= t < b for a, b in intervals) for t in range(PERIOD + RETURN_DELAY))
    assert peak == 5
    return dict(positive_only_return_intervals=intervals, peak_cross_return_tags=peak,
                cross_return_bytes=peak * PHASE_BITS * OUTPUTS // 8,
                both_return_tags=10, positive_only_return_tags=5)


def run():
    assert len(INVERSE_COLUMNS) == 4 and len(INCOMING) == PERIOD
    old = issue_forms()
    reordered = tuple((tuple(sorted(operands, key=lambda item: item[0] not in MIDDLE)), column)
                      for operands, column in old)
    assert [set(o) for o, _ in old] == [set(o) for o, _ in reordered]
    for operands, _ in reordered[:5]:
        assert all(max(plane) < 3 for plane, _ in operands)
    calendar = check_calendar(reordered, INCOMING, 0)
    uncharged = moves(reordered, 0)
    slowed_tags = moves(reordered, 1)
    slowed_all = moves(reordered, 0, uniform_extra=1)
    assert uncharged["corner_ready"] == calendar["output_ready_relative_ticks"][0] == 7
    assert slowed_tags["collision_slots"] and slowed_all["bank_peak"] == 1
    example_names = []
    for name, patches, filters in examples():
        verify_tile(patches, filters, reordered)
        example_names.append(name)
    return dict(bounds=check_bounds(), tested_triples=check_triples(), tiles=example_names,
                calendar=calendar, immediate_consume=uncharged,
                one_tick_only_tagged=slowed_tags, one_tick_uniform=slowed_all,
                phase_residency=phase_residency(reordered))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
