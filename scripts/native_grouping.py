"""Restricted exact-format controls for the frozen grouping-source experiment."""

from fractions import Fraction

from audit_continuation_summary import round_significand
from packet_grouping import optimal_plan


def rational(value):
    if type(value) not in (int, Fraction):
        raise ValueError("use explicit integer or rational source values")
    return Fraction(value)


def quantize(values, scale=None):
    """Signed INT4, nearest-even, with an explicit range-covering contract."""
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError("quantization needs a nonempty finite vector")
    values = tuple(rational(value) for value in values)
    maximum = max(map(abs, values))
    if scale is None:
        scale = Fraction(1)
        if maximum:
            while 7 * scale < maximum:
                scale *= 2
            while 7 * scale / 2 >= maximum:
                scale /= 2
    else:
        scale = rational(scale)
    if scale <= 0 or maximum > 7 * scale:
        raise ValueError("the declared scale does not cover the source")
    codes = tuple(round(value / scale) for value in values)
    return scale, codes, tuple(code * scale for code in codes)


def family(size):
    if type(size) is not int or not 1 <= size <= 32:
        raise ValueError("the frozen source family uses m=1..32")
    return (64,) + tuple(1 if ((i - 1) // 4) % 2 == 0 else 64
                         for i in range(1, 4 * size + 1))


def observer(source, initial):
    """Include the initial and every post-unit state, irrespective of packets."""
    if not source or any(type(value) is not int or value not in (1, 64) for value in source):
        raise ValueError("outside the declared source range")
    return (rational(initial), *(Fraction(value) for value in source))


def choices(source, states, underfill=False, alignment="free"):
    if len(states) != len(source) + 1 or alignment not in ("free", "four", "both"):
        raise ValueError("invalid logical history or alignment contract")
    result = []
    for start in range(len(source)):
        row = []
        for capacity in (1, 2, 4):
            if capacity == 4 and alignment != "free" and start % 4:
                continue
            if capacity == 2 and alignment == "both" and start % 2:
                continue
            for valid in (range(1, capacity + 1) if underfill else (capacity,)):
                if start + valid > len(source):
                    continue
                window = source[start:start + valid]
                if capacity == 2 and states[start] > 64:
                    continue
                if capacity == 4:
                    _, _, reconstructed = quantize(window)
                    if max(abs(x - y) for x, y in zip(window, reconstructed, strict=True)) > Fraction(1, 4):
                        continue
                row.append((valid, capacity))
        result.append(tuple(sorted(row)))
    return tuple(result)


def plan(options, policy):
    """Packets are (logical start, valid units, physical capacity)."""
    if policy == "optimal":
        lengths = [sorted({length for length, _ in row}) for row in options]
        selected, _ = optimal_plan(lengths)
        return tuple((start, length, max(cap for size, cap in options[start] if size == length))
                     for start, length in selected)
    if policy not in ("greedy", "lookahead"):
        raise ValueError("unknown grouping policy")
    selected = []
    start = 0
    while start < len(options):
        valid, capacity = max(options[start])
        if (policy == "lookahead" and (4, 4) not in options[start]
                and start + 1 < len(options) and (4, 4) in options[start + 1]):
            valid, capacity = 1, 1
        selected.append((start, valid, capacity))
        start += valid
    return tuple(selected)


def kernel(capacity, units):
    """One cached physical packet with 128 identical RHS-one output columns."""
    if (type(capacity) is not int or capacity not in (1, 2, 4)
            or not 1 <= len(units) <= capacity
            or any(type(value) is not int or value not in (1, 64) for value in units)):
        raise ValueError("outside the frozen physical-packet domain")
    raw = tuple(Fraction(value) for value in units for _ in range(128))
    raw += (Fraction(0),) * (128 * (capacity - len(units)))
    if capacity == 4:
        scale, codes, reconstructed = quantize(raw)
        trace = [0]
        for code in codes:
            trace.append(trace[-1] + code)
        if any(abs(value) >= 1 << 31 for value in trace):
            raise ValueError("integer accumulation overflow")
        partial = round_significand(round_significand(trace[-1], 24) * scale, 24)
    else:
        scale = Fraction(1)
        precision = 8 if capacity == 1 else 4
        reconstructed = tuple(round_significand(value, precision) for value in raw)
        encoding = {0: 0, 1: 0x3F80, 64: 0x4280} if capacity == 1 else {0: 0, 1: 0x38, 64: 0x68}
        codes = tuple(encoding[value] for value in reconstructed)
        trace = [Fraction(0)]
        for value in reconstructed:
            product = round_significand(value * 1, 24)
            trace.append(round_significand(trace[-1] + product, 24))
        partial = trace[-1]
    return dict(capacity=capacity, units=list(units), scale=scale, codes=codes,
                reconstructed=reconstructed, accumulator=tuple(trace), partial=partial,
                accumulator_kind="int32" if capacity == 4 else "fp32",
                physical_coordinates=128 * capacity, valid_coordinates=128 * len(units),
                payload_bytes=256, identical_rhs_columns=128)
