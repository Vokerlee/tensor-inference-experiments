"""Rearrange exact integer residuals while holding the encoded packets fixed."""

from collections import defaultdict

from contrast_operand_lowering import cover, quantize


def significant_bits(value):
    value = abs(int(value))
    return value.bit_length() - ((value & -value).bit_length() - 1) if value else 0


def reorder_packet(raw, codes, gradient, bits, significand=None, observed_signs=None, group_labels=None):
    exponent = cover(raw, bits)
    stride = 1 << exponent
    residual = [q-x for q, x in zip(codes, raw, strict=True)]
    altered = residual.copy()
    anchor = max(range(len(raw)), key=lambda index: abs(raw[index]))
    buckets = defaultdict(list)
    for index, value in enumerate(residual):
        if index == anchor:
            continue
        # A tie in an odd code's cell would change the candidate.
        tie = 2 * abs(value) == stride
        if observed_signs is not None and tie:
            continue
        resolution = max(0, (abs(codes[index]) + stride // 2).bit_length() - significand) if significand else 0
        if value % (1 << resolution):
            continue
        group = (resolution, int(observed_signs[index]) if observed_signs is not None else 0,
                 int(group_labels[index]) if group_labels is not None else 0)
        buckets[group].append(index)
    for indices in buckets.values():
        if observed_signs is not None:
            # Permute within equal observed signs, preserving their sum.
            order = sorted(indices, key=lambda ix: gradient[ix])
            values = sorted(residual[ix] for ix in indices)
            for index, value in zip(order, values, strict=True):
                altered[index] = value
        else:
            magnitudes = sorted((abs(residual[ix]) for ix in indices), reverse=True)
            count_ties = sum(2 * value == stride for value in magnitudes)
            eligible = sorted((ix for ix in indices if (codes[ix] // stride) % 2 == 0),
                              key=lambda ix: abs(gradient[ix]), reverse=True)
            assert len(eligible) >= count_ties
            ties = eligible[:count_ties]
            free = sorted(set(indices) - set(ties), key=lambda ix: (-abs(gradient[ix]), ix))
            for index, value in zip((*ties, *free), magnitudes, strict=True):
                altered[index] = -value if gradient[index] < 0 else value
    candidate_raw = tuple(q-e for q, e in zip(codes, altered, strict=True))
    assert cover(candidate_raw, bits) == exponent
    assert quantize(candidate_raw, bits) == tuple(codes)
    assert sum(value**2 for value in altered) == sum(value**2 for value in residual)
    if significand is not None:
        assert all(significant_bits(x) <= significand for x in candidate_raw)
    if observed_signs is not None:
        assert sum(int(s) * (a-b) for s, a, b in zip(observed_signs, altered, residual, strict=True)) == 0
    if group_labels is not None:
        sums = defaultdict(int)
        for label, sign, prior, current in zip(group_labels, observed_signs, residual, altered, strict=True):
            sums[int(label)] += int(sign) * (current-prior)
        assert all(delta == 0 for delta in sums.values())
    return altered
