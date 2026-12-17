"""Find legal same-message residuals beyond permutations of the measured magnitudes."""

from collections import defaultdict

import numpy as np

from contrast_operand_lowering import cover, quantize
from dyadic_signed_observer import exact_outputs, square_norm
from packet_cell_witness import significant_bits
from quantizer_cell_support import signed_cell


def reflect(values, normal):
    """Reflect about a zero-sum plane when the result is on the integer lattice."""
    square = sum(c*c for c in normal)
    dot = sum(v*c for v, c in zip(values, normal, strict=True))
    multiplier, remainder = divmod(2*dot, square)
    return tuple(v-multiplier*c for v, c in zip(values, normal, strict=True)) if not remainder else None


def four_or_three(rng, group, normal):
    size = len(normal)
    order = rng.permutation(group)
    return (order[index:index+size].tolist() for index in range(0, len(order)-size+1, size))


def seed_permutation(signed, signs, raw_min, raw_max, codes, lower, upper, groups, scores, source_unit=1):
    """Reorder within equal cell and resolution classes, respecting exact source endpoints."""
    candidate = signed.copy()
    for group in groups:
        buckets = defaultdict(list)
        for index in group:
            s, q = int(signs[index]), codes[index]
            ends = (s*(q-raw_min[index]), s*(q-raw_max[index]))
            lo, hi = max(lower[index], min(ends)), min(upper[index], max(ends))
            magnitude = max(abs(q-s*lo), abs(q-s*hi))
            unit = max(source_unit, 1 << max(0, magnitude.bit_length()-8))
            if (q-s*signed[index]) % unit:
                continue
            buckets[lo, hi, unit, (s*q) % unit].append(index)
        for indices in buckets.values():
            order = sorted(indices, key=lambda lane: scores[lane])
            for index, value in zip(order, sorted(signed[i] for i in indices), strict=True):
                candidate[index] = value
    return candidate


def address_classes(layout, spans, fixed, address_bits):
    free, couples = [], []
    for (lo, _), groups, bit in zip(spans, layout.packets, address_bits, strict=True):
        pairs = []
        for group in groups:
            split = tuple(tuple(i for i in group if i not in fixed and ((i-lo) >> bit) & 1 == level)
                          for level in (0, 1))
            free.extend(part for part in split if part)
            if all(split):
                pairs.append(split)
        if len(pairs) > 1:
            couples.append(pairs)
    return free, couples


def paired_moves(rng, couples):
    for packet in couples:
        order = rng.permutation(len(packet))
        for i, j in zip(order[::2], order[1::2]):
            left, right = packet[i], packet[j]
            count = min(8, *(len(part) for part in (*left, *right)))
            yield from zip(*(rng.permutation(part).tolist()[:count] for part in (*left, *right)), strict=True)


def alternate(matrix, exponent, signs, layout, spans, raw, codes, bits, y, seed, rounds, axis=None,
              address_bits=None, codebook=None, source_lift=0, divisor=64, reported_intervals=()):
    """Ascend exact relative risk while retaining codes, ranges, energy and sums."""
    assert codebook is not None or source_lift == 0
    source_unit = 1 << source_lift
    width = len(raw)
    signed = [int(s)*(q-x) for s, q, x in zip(signs, codes, raw, strict=True)]
    initial = signed.copy()
    if codebook is None:
        lower, upper = signed_cell(raw, codes, bits, spans, signs, True)
    else:
        lower, upper = codebook.signed_cells(raw, codes, spans, signs, source_lift)
        assert all(lo <= value <= hi for value, lo, hi in zip(initial, lower, upper, strict=True))

    for index, lo, hi in reported_intervals:
        lower[index] = max(lo, lower[index])
        upper[index] = min(hi, upper[index])
        assert lower[index] <= initial[index] <= upper[index]

    minimum, maximum = [0]*width, [0]*width
    fixed = set()
    for lo, hi in spans:
        values = raw[lo:hi]
        mn, mx = min(values), max(values)
        minimum[lo:hi], maximum[lo:hi] = [mn]*(hi-lo), [mx]*(hi-lo)
        fixed.update((lo + values.index(mn), lo + values.index(mx)))
    if address_bits is None:
        free = [tuple(i for i in group if i not in fixed) for group in layout.groups]
        couples = []
    else:
        free, couples = address_classes(layout, spans, fixed, address_bits)
    weights = matrix.astype(object) * signs
    scale = 1 << exponent

    def output(residual):
        return exact_outputs(matrix, [[int(s)*d for s, d in zip(signs, residual, strict=True)]])[0] * scale

    def risk(vector):
        return divisor**2*square_norm(vector) - square_norm(y-vector)

    error = output(signed)
    before = risk(error)
    original_risk = before
    if axis is not None:
        scores = weights.astype(np.float64).T @ axis
        for direction in (scores, -scores):
            proposal = seed_permutation(initial, signs, minimum, maximum, codes, lower, upper, free, direction,
                                        source_unit)
            vector = output(proposal)
            score = risk(vector)
            if score > before:
                signed, error, before = proposal, vector, score
    seed_risk = before
    rng = np.random.default_rng(seed)
    accepted = 0
    cross_updates = 0

    def try_move(indices, normal):
        nonlocal error, before
        prior = tuple(signed[i] for i in indices)
        proposed = reflect(prior, normal)
        if proposed is None or prior == proposed:
            return False
        for i, value in zip(indices, proposed, strict=True):
            source = codes[i] - int(signs[i])*value
            if not (lower[i] <= value <= upper[i] and minimum[i] <= source <= maximum[i]
                    and not source % source_unit and significant_bits(source) <= 8):
                return False
        delta = np.asarray([a-b for a, b in zip(proposed, prior, strict=True)], dtype=object)
        outcome = error + (weights[:, list(indices)] @ delta) * scale
        score = risk(outcome)
        if score <= before:
            return False
        for i, value in zip(indices, proposed, strict=True):
            signed[i] = value
        error, before = outcome, score
        return True

    for _ in range(rounds):
        for normal in ((1, 1, -2), (1, 1, -1, -1)):
            for group in free:
                for indices in four_or_three(rng, group, normal):
                    accepted += try_move(indices, normal)
        for indices in paired_moves(rng, couples):
            cross_updates += try_move(indices, (1, -1, -1, 1))
    assert before >= original_risk
    candidate = tuple(q-int(s)*d for q, s, d in zip(codes, signs, signed, strict=True))
    for lo, hi in spans:
        if codebook is None:
            assert cover(candidate[lo:hi], bits) == cover(raw[lo:hi], bits)
            assert quantize(candidate[lo:hi], bits) == codes[lo:hi]
        assert (min(candidate[lo:hi]), max(candidate[lo:hi])) == (min(raw[lo:hi]), max(raw[lo:hi]))
        assert square_norm(initial[lo:hi]) == square_norm(signed[lo:hi])
    if codebook is not None:
        assert all(value % source_unit == 0 for value in candidate)
        assert all(code or (original < 0) == (changed < 0)
                   for code, original, changed in zip(codes, raw, candidate, strict=True))
        raw_unscaled = tuple(value >> source_lift for value in raw)
        rebuilt, lattice, scales = codebook.packet_row(tuple(value >> source_lift for value in candidate), spans)
        assert rebuilt == codes and lattice == source_lift
        assert scales == codebook.packet_row(raw_unscaled, spans)[2]
    for group in layout.groups:
        assert sum(initial[i] for i in group) == sum(signed[i] for i in group)
        if address_bits is None:
            assert sum(initial[i]**2 for i in group) == sum(signed[i]**2 for i in group)
    if address_bits is not None:
        for (lo, hi), bit in zip(spans, address_bits, strict=True):
            assert sum(((-1)**(((i-lo) >> bit) & 1))*(signed[i]-initial[i]) for i in range(lo, hi)) == 0
    assert np.array_equal(error, exact_outputs(matrix, [[q-x for q, x in zip(codes, candidate, strict=True)]])[0] * scale)
    assert all(significant_bits(x) <= 8 for x in candidate)
    assert all(lo <= signed[index] <= hi for index, lo, hi in reported_intervals)
    histogram_changed = any(sorted(initial[i] for i in group) != sorted(signed[i] for i in group)
                            for group in layout.groups)
    return dict(operations=accepted, cross_updates=cross_updates, original_risk=original_risk, seed_risk=seed_risk,
                risk=before, histogram_changed=histogram_changed, error=square_norm(error),
                signal=square_norm(y-error), candidate=candidate if original_risk <= 0 < before else None)
