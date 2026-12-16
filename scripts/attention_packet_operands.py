"""Numerical operands for conditional BF16 and E4M3FN attention packets."""

from bisect import bisect_left
from itertools import chain

from attention_native_coalescing import intersection, scalar_interval
from attention_selective_precision import probability_error
from attention_value_certificate import interval, value_summary


E4_CODES = tuple(chain(range(8), ((8 + (raw & 7)) << ((raw >> 3) - 1) for raw in range(8, 127))))


def bf16(value, exponent):
    a = abs(value)
    if not a:
        return value
    step = 1 << max(0, a.bit_length() - 8, -133 - exponent)
    q, remainder = divmod(a, step)
    bump = 2 * remainder > step or (2 * remainder == step and q % 2)
    return (-1 if value < 0 else 1) * (q + bump) * step


def e4_encode(values):
    maximum = max(map(abs, values))
    if not maximum:
        return values
    # Find the smallest safe power-of-two scale relative to
    # the integer lattice of the captured values.
    shift = maximum.bit_length() - 9
    while 448 << max(0, shift) < maximum << max(0, -shift):
        shift += 1
    trim = shift - 9
    quantum = 1 << max(0, trim)
    divider = 1 << max(0, -trim)
    result = []
    for raw in values:
        target = abs(raw) * divider
        upper = bisect_left(E4_CODES, -(-target // quantum))
        assert upper < len(E4_CODES)
        lower = max(0, upper - 1)
        code = min((lower, upper), key=lambda k: (abs(E4_CODES[k] * quantum - target), k % 2))
        decoded, remainder = divmod(E4_CODES[code] * quantum, divider)
        assert not remainder
        result.append(-decoded if raw < 0 else decoded)
    return result


def matched(p, v, ep, ev):
    probabilities = [[bf16(x, ep) for x in row] for row in p]
    dim = len(v[0])
    encoded = e4_encode(list(chain.from_iterable(v)))
    assert all(bf16(x, ev) == x for x in encoded)
    values = [encoded[i:i + dim] for i in range(0, len(encoded), dim)]
    return probabilities, values


def make_boxes(p, v, width):
    choices = {}
    n = len(v)
    for start in range(0, n, 2 * width):
        end = min(start + 4 * width, n)
        probability = p[start:end]
        receivers = v[start:end]
        r4 = []
        for i in range(0, len(probability), width):
            r4.extend(probability_error(probability[i:i + width], 4, "nearest"))
        raw4 = [x + e for x, e in zip(probability, r4, strict=True)]
        r8 = [x - y for x, y in zip(e4_encode(probability), probability, strict=True)]
        profile = value_summary(receivers, list(range(len(receivers))))
        columns = list(zip(*receivers, strict=True))
        for name, e in (("direct", r8), ("rebase", r4)):
            if name == "rebase" and intersection([scalar_interval(x, 0, "e4m3fn") for x in set(raw4)]) is None:
                continue
            lower, upper = interval(e, [profile], True)
            delta = [sum(a*b for a, b in zip(e, c, strict=True)) for c in columns]
            choices[start, name] = (end, tuple(upper + [-x for x in lower]), tuple(delta + [-x for x in delta]))
    return choices


def semantic_errors(original_p, original_v, p, v, path, width):
    """Measure drift against the unchanged archived attention product."""
    codes = []
    for start, end, kind in path:
        chunk = p[start:end]
        if kind == "bf16":
            codes.extend(chunk)
        elif kind == "direct":
            codes.extend(e4_encode(chunk))
        else:
            for i in range(0, len(chunk), width):
                block = chunk[i:i + width]
                codes.extend(x + e for x, e in zip(block, probability_error(block, 4, "nearest"), strict=True))
    assert len(codes) == len(p)
    return max(abs(sum(x*a - y*b for x, a, y, b in zip(codes, q, original_p, column, strict=True)))
               for q, column in zip(zip(*v, strict=True), zip(*original_v, strict=True), strict=True))
