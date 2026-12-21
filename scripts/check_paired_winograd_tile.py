"""Check exact paired integer Winograd and a fixed warm issue model."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random


CHANNELS = 128
OUTPUTS = 128
PERIOD = 13
RETURN_DELAY = 3
SOURCE_TRANSFORM = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
SCALED_WEIGHT_TRANSFORM = ((2, 0, 0), (1, 1, 1), (1, -1, 1), (0, 0, 2))
INVERSE_COLUMNS = ((1, 0), (1, 1), (1, -1), (0, -1))
POSITIONS = tuple((i, j) for i in range(2) for j in range(2))
PLANES = tuple((i, j) for i in range(4) for j in range(4))


def output_column(i, j):
    return tuple(INVERSE_COLUMNS[i][h] * INVERSE_COLUMNS[j][w] for h, w in POSITIONS)


def issue_forms():
    first = [((((i, 0), 1), ((i, 1), 1)), output_column(i, 0)) for i in range(4)]
    second = [((((i, 3), 1), ((i, 1), -1)), output_column(i, 3)) for i in range(4)]
    last_column_top = ((((0, 2), 1), ((1, 2), 1)), output_column(0, 2))
    last_column_bottom = ((((3, 2), 1), ((1, 2), -1)), output_column(3, 2))
    singleton = ((((2, 2), 1),), output_column(2, 2))
    return (*first[:3], last_column_top, singleton, first[3], *second, last_column_bottom)


def transform(tile, rows):
    return {plane: sum(rows[plane[0]][i] * rows[plane[1]][j] * tile[i][j]
                       for i in range(len(tile)) for j in range(len(tile[i])))
            for plane in PLANES}


def dot(lhs, rhs):
    return sum(a * b for a, b in zip(lhs, rhs, strict=True))


def direct_result(patches, filters):
    return [[sum(patch[i + y][j + x] * kernel[i][j]
                 for patch, kernel in zip(patches, bank, strict=True)
                 for i in range(3) for j in range(3))
             for bank in filters] for y, x in POSITIONS]


def inverse(forms, values):
    return [[sum(col[pos] * lane for (_, col), lane in zip(forms, lanes, strict=True))
             for lanes in zip(*values, strict=True)] for pos in range(4)]


def check_basis(forms):
    for plane in PLANES:
        codes = [[sum(sign for p, sign in operands if p == plane)] for operands, _ in forms]
        assert [out[0] for out in inverse(forms, codes)] == list(output_column(*plane))
    assert all(max(i, j) < 3 for operands, _ in forms[:5] for (i, j), _ in operands)
    assert all(col[0] == 0 for _, col in forms[5:])


def validate_tile(patches, filters, forms):
    activations = [transform(patch, SOURCE_TRANSFORM) for patch in patches]
    weights = [[transform(kernel, SCALED_WEIGHT_TRANSFORM) for kernel in bank]
               for bank in filters]
    assert all(abs(word) <= 28 for group in activations for word in group.values())
    assert all(abs(word) <= 63 for bank in weights for group in bank for word in group.values())
    packed = []
    for operands, _ in forms:
        lhs = [group[plane] for plane, _ in operands for group in activations]
        assert len(lhs) <= 256
        result = []
        for bank in weights:
            rhs = [sign * group[plane] for plane, sign in operands for group in bank]
            result.append(dot(lhs, rhs))
        packed.append(result)
    plane_forms = [(((plane, 1),), output_column(*plane)) for plane in PLANES]
    ordinary = [[sum(a[plane] * w[plane] for a, w in zip(activations, bank, strict=True))
                 for bank in weights] for plane in PLANES]
    expected = [[4 * x for x in row] for row in direct_result(patches, filters)]
    result = inverse(forms, packed)
    assert result == inverse(plane_forms, ordinary) == expected
    assert inverse(forms[:5], packed[:5])[0] == expected[0]
    assert max(map(abs, (word for row in result for word in row))) < (1 << 21)
    assert max(map(abs, (word for row in packed for word in row))) < (1 << 19)


def examples():
    yield "constant", [[[7] * 4 for _ in range(4)] for _ in range(CHANNELS)], [
        [[[-7] * 3 for _ in range(3)] for _ in range(CHANNELS)] for _ in range(OUTPUTS)
    ]
    for seed in (19, 47, 169):
        rng = Random(seed)
        yield f"integer-seed-{seed}", [
            [[rng.randrange(-7, 8) for _ in range(4)] for _ in range(4)]
            for _ in range(CHANNELS)
        ], [
            [[[rng.randrange(-7, 8) for _ in range(3)] for _ in range(3)]
             for _ in range(CHANNELS)] for _ in range(OUTPUTS)
        ]


def scale_pair(lhs, rhs, exponents, signs):
    basis = min(exponents)
    shifted = [[sgn * (word << (e - basis)) for word in plane]
               for plane, e, sgn in zip(rhs, exponents, signs, strict=True)]
    if any(abs(word) > 127 for plane in shifted for word in plane):
        return None
    return dot([word for plane in lhs for word in plane],
               [word for plane in shifted for word in plane]), basis


def check_scales():
    lhs = ([3, -7, 2], [-2, 4, 7])
    rhs = ([63, -1, 5], [-63, 23, -3])
    signs = (1, -1)
    accepted = []
    for exponents in ((0, 0), (0, 1), (1, 0), (3, 4)):
        combined, basis = scale_pair(lhs, rhs, exponents, signs)
        expected = sum(sign * (dot(a, b) << exponent)
                       for a, b, exponent, sign in zip(lhs, rhs, exponents, signs, strict=True))
        assert combined << basis == expected
        accepted.append(exponents)
    assert scale_pair(lhs, rhs, (0, 2), signs) is None
    return dict(passing_exponents=accepted, refused_exponents=(0, 2))


def check_calendar(forms, incoming, initial_half_slots):
    issue_ticks = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11)
    assert len(forms) == len(issue_ticks)
    outgoing = []
    latch = initial_half_slots
    reads = 0
    updates = Counter()
    completed = [-1] * 4
    for tick in range(PERIOD):
        latch += incoming[tick]
        assert 0 <= latch <= 2
        if tick in issue_ticks:
            assert latch == 2
            latch -= 2
            reads += 1
        outgoing.append(min(3 - incoming[tick], 2, 16 - sum(outgoing)))
    assert latch == initial_half_slots and reads == 11 and sum(outgoing) == 16

    for issue, (_, col) in zip(issue_ticks, forms, strict=True):
        live_outputs = [pos for pos, coefficient in enumerate(col) if coefficient]
        for offset, pos in enumerate(live_outputs):
            y, x = POSITIONS[pos]
            bank = (y + x) % 2
            tick = issue + RETURN_DELAY + offset // 2
            if len(live_outputs) == 4:
                assert issue == 4 and 5 not in issue_ticks
            updates[tick, bank] += 1
            completed[pos] = max(completed[pos], tick)
    assert max(updates.values()) == 1
    assert completed[0] == 4 + RETURN_DELAY
    last_ready = max(completed)
    assert last_ready < RETURN_DELAY + PERIOD
    output_phase = (last_ready // PERIOD + 1) * PERIOD
    captures = {last_ready + k * PERIOD for k in range(4)}
    drains = {output_phase + k * PERIOD + max(i for i, n in enumerate(outgoing) if n)
              for k in range(4)}
    peak = live = 0
    for tick in sorted(captures | drains):
        live += tick in captures
        peak = max(peak, live)
        live -= tick in drains
        assert live >= 0
    assert live == 0 and peak <= 2
    return dict(period=PERIOD, issues=len(issue_ticks), input_slots=sum(incoming),
                output_slots=sum(outgoing), issue_ticks=issue_ticks,
                output_ready_relative_ticks=completed, update_bank_peak=max(updates.values()),
                egress_buffer_peak=peak, carried_lhs_half_slots=latch,
                return_delay=RETURN_DELAY, prefetch_required=bool(initial_half_slots))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    forms = issue_forms()
    check_basis(forms)
    checked = []
    for name, patches, filters in examples():
        validate_tile(patches, filters, forms)
        checked.append(name)
    carry = tuple(1 if t in (0, 5, 6, 12) else 2 for t in range(PERIOD))
    no_carry = (2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 0)
    calendars = dict(with_half_carry=check_calendar(forms, carry, 1),
                     without_half_carry=check_calendar(forms, no_carry, 0))
    result = dict(geometry=dict(channels=CHANNELS, outputs=OUTPUTS, spatial_tile=(2, 2)),
                  inverse_basis_cases=len(PLANES), exact_integer_tiles=checked,
                  paired_forms=len(forms), plane_operand_uses=sum(len(terms) for terms, _ in forms),
                  first_corner_forms=5, scale_check=check_scales(), calendars=calendars)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
