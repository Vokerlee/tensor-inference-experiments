"""Find legal same-message residuals beyond permutations of the measured magnitudes."""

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


def alternate(matrix, exponent, signs, layout, spans, raw, codes, bits, y, seed, rounds):
    """Ascend exact relative risk while retaining codes, ranges, energy and sums."""
    width = len(raw)
    signed = [int(s)*(q-x) for s, q, x in zip(signs, codes, raw, strict=True)]
    initial = signed.copy()
    lower, upper = signed_cell(raw, codes, bits, spans, signs, True)
    minimum, maximum = [0]*width, [0]*width
    fixed = set()
    for lo, hi in spans:
        values = raw[lo:hi]
        mn, mx = min(values), max(values)
        minimum[lo:hi], maximum[lo:hi] = [mn]*(hi-lo), [mx]*(hi-lo)
        fixed.update((lo + values.index(mn), lo + values.index(mx)))
    free = [tuple(i for i in group if i not in fixed) for group in layout.groups]
    weights = matrix.astype(object) * signs
    scale = 1 << exponent
    error = exact_outputs(matrix, [[int(s)*d for s, d in zip(signs, signed, strict=True)]])[0] * scale

    def risk(vector):
        return 64**2*square_norm(vector) - square_norm(y-vector)

    before = risk(error)
    original_risk = before
    rng = np.random.default_rng(seed)
    accepted = 0
    for _ in range(rounds):
        for normal in ((1, 1, -2), (1, 1, -1, -1)):
            for group in free:
                for indices in four_or_three(rng, group, normal):
                    prior = tuple(signed[i] for i in indices)
                    proposed = reflect(prior, normal)
                    if proposed is None or prior == proposed:
                        continue
                    for i, value in zip(indices, proposed, strict=True):
                        source = codes[i] - int(signs[i])*value
                        if not (lower[i] <= value <= upper[i] and minimum[i] <= source <= maximum[i]
                                and significant_bits(source) <= 8):
                            break
                    else:
                        delta = np.asarray([a-b for a, b in zip(proposed, prior, strict=True)], dtype=object)
                        outcome = error + (weights[:, indices] @ delta) * scale
                        score = risk(outcome)
                        if score > before:
                            for i, value in zip(indices, proposed, strict=True):
                                signed[i] = value
                            error, before = outcome, score
                            accepted += 1
    assert before >= original_risk
    candidate = tuple(q-int(s)*d for q, s, d in zip(codes, signs, signed, strict=True))
    for lo, hi in spans:
        assert cover(candidate[lo:hi], bits) == cover(raw[lo:hi], bits)
        assert quantize(candidate[lo:hi], bits) == codes[lo:hi]
        assert (min(candidate[lo:hi]), max(candidate[lo:hi])) == (min(raw[lo:hi]), max(raw[lo:hi]))
    for group in layout.groups:
        assert sum(initial[i] for i in group) == sum(signed[i] for i in group)
        assert sum(initial[i]**2 for i in group) == sum(signed[i]**2 for i in group)
    assert np.array_equal(error, exact_outputs(matrix, [[q-x for q, x in zip(codes, candidate, strict=True)]])[0] * scale)
    return dict(operations=accepted, original_risk=original_risk, risk=before, error=square_norm(error),
                signal=square_norm(y-error), candidate=candidate if original_risk <= 0 < before else None)
