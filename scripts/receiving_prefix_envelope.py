"""Prepared capped-L1 receiving envelopes with explicit upward FP32 queries.

Weights are exact integer multiples of one declared power of two. Preparation
may inspect every weight; the live query only uses a maximum and an L1 upper
bound. This is a software reference, not a hardware implementation. The sharp
real envelope is a classical rearrangement/linear-programming bound.
"""

from dataclasses import dataclass

from norm_summary_native import INF, multiply, operation, ratio_word, require_word, root_word, units149


def scaled_word(integer, exponent):
    """Least nonnegative FP32 upper bound of integer * 2**exponent."""
    return ratio_word(integer << max(exponent, 0), 1 << max(-exponent, 0))


def dyadic_ranks(size):
    if type(size) is not int or size < 1:
        raise ValueError("a positive physical reduction size is required")
    result = [1]
    while result[-1] < size:
        result.append(min(2 * result[-1], size))
    return tuple(result)


@dataclass(frozen=True)
class PreparedPrefix:
    size: int
    exponent: int
    columns: tuple
    prefixes: tuple
    ranks: tuple
    maxima: tuple
    tails: tuple
    maximum_words: tuple
    tail_words: tuple
    norm_words: tuple

    def metadata(self):
        """Small prepared summaries; full weights/prefix tables are ephemeral."""
        return dict(size=self.size, exponent=self.exponent, ranks=list(self.ranks),
                    maxima=[str(value) for value in self.maxima],
                    tails=[str(value) for value in self.tails],
                    maximum_words=list(self.maximum_words), tail_words=list(self.tail_words),
                    norm_words=[list(item) for item in self.norm_words])


def prepare(columns, exponent):
    if type(exponent) is not int or not columns or not columns[0]:
        raise ValueError("nonempty exact receiving columns and an integer exponent required")
    size = len(columns[0])
    if any(len(column) != size or any(type(value) is not int for value in column)
           for column in columns):
        raise ValueError("equally sized integer receiving columns required")
    magnitudes = tuple(tuple(sorted(map(abs, column), reverse=True)) for column in columns)
    prefixes = []
    norms = []
    for column in magnitudes:
        prefix = [0]
        for value in column:
            prefix.append(prefix[-1] + value)
        prefixes.append(tuple(prefix))
        square = sum(value * value for value in column)
        norms.append((scaled_word(prefix[-1], exponent), scaled_word(column[0], exponent),
                      root_word(square << max(2 * exponent, 0), 1 << max(-2 * exponent, 0))))
    ranks = dyadic_ranks(size)
    maxima = tuple(max(prefix[rank] for prefix in prefixes) for rank in ranks)
    tails = tuple(max(column[rank] for column in magnitudes) if rank < size else 0 for rank in ranks)
    return PreparedPrefix(size, exponent, magnitudes, tuple(prefixes), ranks, maxima, tails,
                          tuple(scaled_word(value, exponent) for value in maxima),
                          tuple(scaled_word(value, exponent) for value in tails), tuple(norms))


def source_coordinates(maximum, absolute_sum, size):
    for word in (maximum, absolute_sum):
        require_word(word)
    if not maximum or not absolute_sum:
        return 0, 0
    a = min(units149(maximum), units149(absolute_sum))
    return a, min(units149(absolute_sum), size * a)


def bracket(ranks, a, s):
    right = next(index for index, rank in enumerate(ranks) if a * rank >= s)
    left = right if a * ranks[right] == s else right - 1
    return left, right


def exact_query(profile, maximum, absolute_sum):
    """Numerators share the exact unit 2**(profile.exponent - 149)."""
    a, s = source_coordinates(maximum, absolute_sum, profile.size)
    if not a:
        return dict(phi=0, step=0, left=0, combined=0, lower_rank=0, upper_rank=0)
    q, remainder = divmod(s, a)
    phi = max(a * prefix[q] + remainder * (column[q] if q < profile.size else 0)
              for column, prefix in zip(profile.columns, profile.prefixes))
    left, right = bracket(profile.ranks, a, s)
    step = a * profile.maxima[right]
    majorant = a * profile.maxima[left] + (s - profile.ranks[left] * a) * profile.tails[left]
    return dict(phi=phi, step=step, left=majorant, combined=min(step, majorant),
                lower_rank=profile.ranks[left], upper_rank=profile.ranks[right])


def nonnegative_product(left, right):
    # This branch is a declared zero certificate, before potentially infinite
    # metadata. It avoids introducing an undefined zero-times-infinity value.
    return 0 if not left or not right else multiply(left, right)


def native_query(profile, maximum, absolute_sum):
    a, s = source_coordinates(maximum, absolute_sum, profile.size)
    if not a:
        return dict(step=0, left=0, combined=0)
    left, right = bracket(profile.ranks, a, s)
    a_word = min(maximum, absolute_sum)
    step = nonnegative_product(a_word, profile.maximum_words[right])
    remainder = scaled_word(s - profile.ranks[left] * a, -149)
    base = nonnegative_product(a_word, profile.maximum_words[left])
    tail = nonnegative_product(remainder, profile.tail_words[left])
    majorant = operation("add", base, tail)
    return dict(step=step, left=majorant, combined=min(step, majorant))


def three_norm_query(profile, maximum, absolute_sum, root_sum_squares):
    for word in (maximum, absolute_sum, root_sum_squares):
        require_word(word)
    if not maximum or not absolute_sum or not root_sum_squares:
        return 0
    return max(min(nonnegative_product(coefficient, norm) for coefficient, norm
                   in zip((maximum, absolute_sum, root_sum_squares), column))
               for column in profile.norm_words)
