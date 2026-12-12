"""Integer norm-envelope summaries for a fixed geometric grouping (factor two).

Squared bounds avoid square roots and floating logarithms. These are bounds
on a real receiving product, not certificates for a native GEMM backend.
"""

from dataclasses import dataclass
import math
import struct


@dataclass(frozen=True)
class Norms:
    l1: int
    maximum: int
    square_sum: int

    @classmethod
    def of(cls, vector):
        if not vector or any(type(value) is not int for value in vector):
            raise ValueError("a nonempty integer vector is required")
        return cls(sum(map(abs, vector)), max(map(abs, vector)), sum(value * value for value in vector))

    def values(self):
        return [self.l1, self.maximum, self.square_sum]


def maximum_norms(norms):
    return Norms(max((value.l1 for value in norms), default=0),
                 max((value.maximum for value in norms), default=0),
                 max((value.square_sum for value in norms), default=0))


def shape_cell(norm):
    if norm.l1 == 0:
        return None
    first = second = 0
    while norm.l1 > norm.maximum * (1 << first):
        first += 1
    while norm.l1**2 > norm.square_sum * (1 << (2 * second)):
        second += 1
    return first, second


def group_limit(dimension):
    if type(dimension) is not int or dimension < 1:
        raise ValueError("positive integer dimension required")
    first = second = 0
    while 1 << first < dimension:
        first += 1
    while 1 << (2 * second) < dimension:
        second += 1
    return (first + 1) * (second + 1)


@dataclass(frozen=True)
class Prepared:
    columns: tuple
    norms: tuple
    groups: tuple

    @classmethod
    def of(cls, columns):
        if not columns or not columns[0] or any(len(value) != len(columns[0]) for value in columns):
            raise ValueError("nonempty receiving vectors with one dimension required")
        columns = tuple(tuple(value) for value in columns)
        norms = tuple(Norms.of(value) for value in columns)
        buckets = {}
        for index, value in enumerate(norms):
            cell = shape_cell(value)
            if cell is not None:
                buckets.setdefault(cell, []).append(index)
        groups = tuple((cell, maximum_norms([norms[index] for index in members]), tuple(members))
                       for cell, members in sorted(buckets.items()))
        return cls(columns, norms, groups)

    def group_records(self):
        return [[*cell, *norm.values(), list(members)] for cell, norm, members in self.groups]


def bound_squared(source, receiving):
    return min(source.maximum**2 * receiving.l1**2,
               source.l1**2 * receiving.maximum**2,
               source.square_sum * receiving.square_sum)


def evaluate(source, prepared):
    if len(source) != len(prepared.columns[0]):
        raise ValueError("source and receiving dimensions differ")
    norm = Norms.of(source)
    per_output = [bound_squared(norm, value) for value in prepared.norms]
    envelope = max(per_output)
    collapsed = bound_squared(norm, maximum_norms(prepared.norms))
    grouped = max((bound_squared(norm, value) for _, value, _ in prepared.groups), default=0)
    actual = max(abs(sum(a * b for a, b in zip(source, column))) for column in prepared.columns)
    return dict(source_norms=norm.values(), receiver_norms=[value.values() for value in prepared.norms],
                global_norms=maximum_norms(prepared.norms).values(), per_output_squared=per_output,
                T_squared=envelope, R_squared=collapsed, grouped_squared=grouped,
                actual_squared=actual**2, groups=prepared.group_records())


def violations(dimension, result):
    t, r, grouped, actual = (result[key] for key in
                             ("T_squared", "R_squared", "grouped_squared", "actual_squared"))
    checks = dict(receiving=actual <= t, max_min=t <= r,
                  cube_root=r**3 <= dimension**2 * t**3,
                  grouped=t <= grouped <= 4 * t,
                  group_count=len(result["groups"]) <= min(
                      sum(value[0] > 0 for value in result["receiver_norms"]), group_limit(dimension)))
    return [key for key, valid in checks.items() if not valid]


def ternary_vector(dimension, code):
    if type(code) is not int or not 0 <= code < 3**dimension or dimension < 1:
        raise ValueError("valid ternary vector code required")
    values = []
    for _ in range(dimension):
        code, digit = divmod(code, 3)
        values.append(digit - 1)
    return values


def collision(u, *, expanded):
    dimension = u**3
    source = [int(index < u) for index in range(dimension)]
    second = [u * int(index < u if expanded else index == 0) for index in range(dimension)]
    return source, [[1] * dimension, second]


def rn32(value):
    if not math.isfinite(value):
        raise ValueError("finite RN32 input required")
    try:
        result = struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError as error:
        raise ValueError("finite RN32 result required") from error
    if not math.isfinite(result):
        raise ValueError("finite RN32 result required")
    return result


def fp32_word(value):
    return struct.unpack("<I", struct.pack("<f", rn32(value)))[0]


def ordered_trace(source, columns):
    """The fixed small-integer RN32 K128 reference, including its merge."""
    traces = []
    for column in columns:
        merged, partials, primitives = 0.0, [], []
        for start in range(0, len(source), 128):
            accumulator, words = 0.0, []
            for left, right in zip(source[start:start + 128], column[start:start + 128]):
                accumulator = rn32(accumulator + left * right)
                words.append(fp32_word(accumulator))
            primitives.append(words)
            merged = rn32(merged + accumulator)
            partials.append(fp32_word(merged))
        traces.append(dict(primitives=primitives, merges=partials, output_word=fp32_word(merged)))
    return traces
