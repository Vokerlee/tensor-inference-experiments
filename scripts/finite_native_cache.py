"""Finite-codebook queries from native witnesses and sparse range exceptions.

This is an exact scalar reference, not a device codec. Initial witness validity
is a preparation precondition. A query receives neither original source words
nor parent maxima. Compact exception lookup explicitly charges prefix scans.
"""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

from floating_observations import power
from safe_retargeting import Refused, _exact_words, decode
from scalar_witnesses import _normalized, _structure

PARAMETERS = {
    'e4m3fn': (4, -9, 448), 'e5m2': (3, -16, 57344),
    'symmetric_int4': (3, 0, 7), 'symmetric_int8': (7, 0, 127),
}


@lru_cache(maxsize=4)
def words(name):
    if name not in PARAMETERS:
        raise Refused('unsupported finite target book')
    if name in ('e4m3fn', 'e5m2'):
        return _exact_words(name)
    bound = PARAMETERS[name][2]
    # Logical INT4 still occupies one byte in this reference.
    return {F(n): n & 255 for n in range(-bound, bound + 1)}


@lru_cache(maxsize=4)
def book(name):
    return tuple(sorted(words(name)))


def value(word, name):
    if name in ('e4m3fn', 'e5m2'):
        return decode(word, name)
    result = word if word < 128 else word - 256
    if F(result) not in words(name):
        raise Refused('invalid logical integer code')
    return F(result)


def is_power(y):
    return bool(y) and _structure(y)[0] == 1


def anchor(y):
    if not is_power(y):
        raise ValueError('a nonzero power of two is required')
    exponent = _structure(y)[1] - 1
    if not -133 <= exponent <= 128:
        raise ValueError('power is outside the virtual BF16 index domain')
    return (1 << (exponent + 133) if exponent < -126
            else (exponent + 127) * 128)


def source_value(word):
    sign, mantissa, exponent = _normalized(word)
    return sign * mantissa * power(exponent)


@dataclass(frozen=True)
class Point:
    value: F
    delta: int | None = None


def point(y, source_word=None):
    if not is_power(y):
        return Point(y)
    if source_word is None:
        raise ValueError('a power exception needs a source word at preparation')
    x = source_value(source_word)
    delta = (source_word & 0x7fff) - anchor(y)
    if not x or (x < 0) != (y < 0) or not -128 <= delta <= 64:
        raise ValueError('invalid signed power exception')
    return Point(y, delta)


def recover(p):
    if not is_power(p.value) or type(p.delta) is not int or not -128 <= p.delta <= 64:
        raise ValueError('a valid power exception is required')
    index = anchor(p.value) + p.delta
    if not 0 < index < 0x7f80:
        raise ValueError('recovered source must be finite and nonzero')
    return index | (0x8000 if p.value < 0 else 0)


def profile(points, epsilon):
    """Mathematical full profile; native queries below acquire deltas lazily."""
    precision, failures, ranges = 1, [], [F(0)]
    for p in points:
        required, failure = _structure(p.value)
        precision = max(precision, required)
        if failure is not None:
            failures.append(failure)
        ranges.append(abs(source_value(recover(p))) - epsilon
                      if is_power(p.value) else abs(p.value))
    return precision, min(failures, default=None), max(ranges)


def admissible(fields, name, scale):
    p, b, effective_maximum = fields
    target_p, target_g, target_maximum = PARAMETERS[name]
    return (p <= target_p and (b is None or scale + target_g < b)
            and effective_maximum <= target_maximum * power(scale))


@dataclass(frozen=True)
class FiniteCache:
    source_id: str
    epoch: int
    epsilon: F
    format: str
    scale: int
    payload: bytes
    exceptions: bytes


@dataclass(frozen=True)
class ExactCache:
    source_id: str
    epoch: int
    epsilon: F
    format: str
    scale: int
    payload: bytes


@dataclass(frozen=True)
class Answer:
    payload: bytes
    exception_reads: int = 0
    prefix_inspections: int = 0


class FiniteRefused(Refused):
    def __init__(self, reason, reads=0, inspections=0):
        super().__init__(reason)
        self.reason = reason
        self.exception_reads = reads
        self.prefix_inspections = inspections


def prepare(group, source_words):
    """Discard the old parent header, retaining only its fixed tolerance."""
    source_words = tuple(source_words)
    if len(source_words) != len(group.payload) or not source_words:
        raise ValueError('one source word per retained byte is required')
    exceptions = []
    for w, code in zip(source_words, group.payload, strict=True):
        source_value(w)
        y = decode(code, group.format) * power(group.scale)
        if is_power(y):
            exceptions.append(point(y, w).delta & 255)
    return FiniteCache(group.source_id, group.epoch, group.header.epsilon,
                       group.format, group.scale, group.payload, bytes(exceptions))


def _validate(groups, coordinates, name, scale, epsilon, expected_bindings):
    groups, coordinates = tuple(groups), tuple(coordinates)
    if (not groups or not coordinates or name not in PARAMETERS
            or type(scale) is not int or not isinstance(epsilon, F) or epsilon <= 0):
        raise Refused('nonempty inputs and an exact positive query budget are required')
    if tuple((g.source_id, g.epoch) for g in groups) != tuple(expected_bindings):
        raise Refused('source/version bindings do not match')
    if any(g.epsilon != epsilon for g in groups):
        raise Refused('the original fixed tolerance is required')
    for g, i in coordinates:
        if (type(g) is not int or type(i) is not int or not 0 <= g < len(groups)
                or not 0 <= i < len(groups[g].payload)):
            raise Refused('a coordinate is outside its retained parent')
    return groups, coordinates


def query(groups, coordinates, name, scale, *, epsilon, expected_bindings):
    groups, coordinates = _validate(groups, coordinates, name, scale, epsilon,
                                    expected_bindings)
    ys = tuple(decode(groups[g].payload[i], groups[g].format) * power(groups[g].scale)
               for g, i in coordinates)
    precision, grid, maximum = PARAMETERS[name]
    step, bound = power(scale), maximum * power(scale)
    # All cheap checks precede any logical access to the side array.
    for y in ys:
        p, b = _structure(y)
        if p > precision or (b is not None and scale + grid >= b):
            raise FiniteRefused('precision_grid')
    if any(abs(y) > bound and not is_power(y) for y in ys):
        raise FiniteRefused('nonpower_range')
    reads = inspections = 0
    fetched = {}
    for coordinate, y in zip(coordinates, ys, strict=True):
        if abs(y) <= bound:
            continue
        g, i = coordinate
        if coordinate not in fetched:
            group = groups[g]
            ordinal = sum(is_power(decode(c, group.format)) for c in group.payload[:i])
            inspections += i
            delta = group.exceptions[ordinal]
            delta = delta if delta < 128 else delta - 256
            fetched[coordinate] = source_value(recover(Point(y, delta)))
            reads += 1
        if abs(fetched[coordinate]) - epsilon > bound:
            raise FiniteRefused('power_range', reads, inspections)
    table = words(name)
    output = bytes(table[max(-bound, min(bound, y)) / step] for y in ys)
    return Answer(output, reads, inspections)


def exact_prepare(source_words, epsilon, *, source_id, epoch):
    """Strong control: return a numerically lossless native FP8 cache if one fits."""
    xs = tuple(source_value(w) for w in source_words)
    if not xs:
        raise ValueError('nonempty source required')
    maximum = max(map(abs, xs))
    for name in ('e5m2', 'e4m3fn'):
        bound = PARAMETERS[name][2]
        a = 0
        if maximum:
            while maximum > bound * power(a):
                a += 1
            while maximum <= bound * power(a - 1):
                a -= 1
        table, step = words(name), power(a)
        if all(x / step in table for x in xs):
            return ExactCache(source_id, epoch, epsilon, name, a,
                              bytes(table[x / step] for x in xs))
    return None


def exact_query(groups, coordinates, name, scale, *, epsilon, expected_bindings):
    groups, coordinates = _validate(groups, coordinates, name, scale, epsilon,
                                    expected_bindings)
    table, values, step, memo = words(name), book(name), power(scale), {}
    output = []
    for g, i in coordinates:
        x = decode(groups[g].payload[i], groups[g].format) * power(groups[g].scale)
        if x not in memo:
            normalized = x / step
            j = bisect_left(values, normalized)
            near = values[max(0, j - 1):min(len(values), j + 1)]
            selected = min(near, key=lambda y: (abs(y - normalized), table[y] & 1, table[y]))
            if abs(selected * step - x) > epsilon:
                raise Refused('finite target distance exceeds the budget')
            memo[x] = table[selected]
        output.append(memo[x])
    return Answer(bytes(output))
