"""Equivalent linear contrast workloads with fixed-size matrix operands."""

from dataclasses import dataclass
from itertools import product


INPUT = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
KERNEL_X2 = ((2, 0, 0), (1, 1, 1), (1, -1, 1), (0, 0, 2))
RIGHT_MINUS_LEFT = (-1, 0, -2, -1)
MODES = ("full", "input-difference", "filter-difference", "winograd")


@dataclass(frozen=True)
class Term:
    source: tuple[int, ...]
    filter: tuple[int, ...]
    coefficient: int


def difference(rows):
    return tuple(tuple(b - a for a, b in zip(left, right, strict=True))
                 for left, right in zip(rows, rows[1:]))


def differenced_filter(rows):
    zero = (0,) * len(rows[0])
    padded = (zero, *rows, zero)
    return tuple(tuple(a - b for a, b in zip(left, right, strict=True))
                 for left, right in zip(padded, padded[1:]))


def transform(matrix, rows):
    return tuple(tuple(sum(coeff * value for coeff, value in zip(row, lane, strict=True))
                       for lane in zip(*rows, strict=True)) for row in matrix)


def flatten(rows):
    return tuple(value for row in rows for value in row)


def source_terms(mode, frames):
    assert len(frames) == 4
    if mode == "full":
        return flatten(frames[:3]), flatten(frames[1:])
    if mode == "input-difference":
        return (flatten(difference(frames)),)
    if mode == "filter-difference":
        return (flatten(frames),)
    assert mode == "winograd"
    return tuple(row for row, coeff in zip(transform(INPUT, frames), RIGHT_MINUS_LEFT, strict=True) if coeff)


def weight_terms(mode, filters):
    assert len(filters) == 3
    if mode == "full":
        kernel = flatten(filters)
        return (kernel, -2), (kernel, 2)
    if mode == "input-difference":
        return ((flatten(filters), 2),)
    if mode == "filter-difference":
        return ((flatten(differenced_filter(filters)), 2),)
    assert mode == "winograd"
    return tuple((row, coeff) for row, coeff in zip(
        transform(KERNEL_X2, filters), RIGHT_MINUS_LEFT, strict=True) if coeff)


def pair_terms(values, kernels):
    return tuple(Term(left, right, coefficient) for left, (right, coefficient) in zip(values, kernels, strict=True))


def term_plan(mode, frames, filters):
    """Contract one receiving contrast along an axis. The result is scaled by two."""
    return pair_terms(source_terms(mode, frames), weight_terms(mode, filters))


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def exact(terms):
    return sum(term.coefficient * dot(term.source, term.filter) for term in terms)


def rnd_div(value, stride):
    quotient, remainder = divmod(value, stride)
    return quotient + (2 * remainder > stride or (2 * remainder == stride and quotient & 1))


def cover(values, bits):
    maximum = max(map(abs, values))
    cap = (1 << (bits - 1)) - 1
    shift = max(0, (maximum // cap).bit_length() - 1)
    while rnd_div(maximum, 1 << shift) > cap:
        shift += 1
    return shift


def quantize(values, bits):
    shift = cover(values, bits)
    stride = 1 << shift
    return tuple(rnd_div(value, stride) * stride for value in values)


def round_binary(value, unit, bits, min_unit):
    """Round a dyadic value on a declared IEEE-style exponent grid."""
    if not value:
        return 0
    shift = max(0, abs(value).bit_length() - bits, min_unit - unit)
    rounded = rnd_div(value, 1 << shift) << shift
    assert rounded == 0 or abs(rounded).bit_length() - 1 + unit <= 127
    return rounded


def arithmetic(terms, width, source_bits, weight_bits, unit, source_unit=None):
    """Block quantization and a serial nearest-even FP32 partial accumulator."""
    accumulator = exact_value = issues = 0
    max_weight = 0
    for term in terms:
        result = target = 0
        for start in range(0, len(term.source), width):
            left = term.source[start:start + width]
            right = term.filter[start:start + width]
            if source_unit is not None:
                left = tuple(round_binary(value, source_unit, 8, -133) for value in left)
            if source_bits is not None:
                left = quantize(left, source_bits)
            if weight_bits is not None:
                right = quantize(right, weight_bits)
            max_weight = max(max_weight, max(map(abs, right)))
            partial = dot(left, right)
            target += partial
            result = round_binary(result + round_binary(partial, unit, 24, -149), unit, 24, -149)
            issues += 1
        exact_value += term.coefficient * target
        accumulator = round_binary(accumulator + term.coefficient * result, unit, 24, -149)
    return dict(exact=exact_value, fp32=accumulator, issues=issues, max_weight=max_weight)


def expected_counts(lanes, width):
    k3, k4, k1 = (-(-factor * lanes // width) for factor in (3, 4, 1))
    return dict(full=2 * k3, **{"input-difference": k3, "filter-difference": k4, "winograd": 3 * k1})


def controls():
    checked = 0
    # Checking every basis pair proves bilinear equivalence over the
    # declared signed integer operands, independently of cancellation.
    for source_index, weight_index in product(range(8), range(6)):
        frames = tuple(tuple(int(2 * t + k == source_index) for k in range(2)) for t in range(4))
        filters = tuple(tuple(int(2 * t + k == weight_index) for k in range(2)) for t in range(3))
        t, k = divmod(source_index, 2)
        u, l = divmod(weight_index, 2)
        expected = 2 * (int(t == u + 1 and k == l) - int(t == u and k == l))
        for mode, width in product(MODES, (1, 2, 3)):
            commands = term_plan(mode, frames, filters)
            assert exact(commands) == expected
            results = arithmetic(commands, width, None, None, 0)
            assert results["exact"] == results["fp32"] == expected
            assert results["issues"] == expected_counts(2, width)[mode]
            checked += 1
    assert round_binary((1 << 24) + 1, 0, 24, -149) == 1 << 24
    assert round_binary((1 << 24) + 3, 0, 24, -149) == (1 << 24) + 4
    assert quantize((0, -4, 7), 4) == (0, -4, 7)
    assert quantize((-21, 127), 4) == (-32, 128)
    return checked
