"""Exact finite unary dot-product laws; no PaYN implementation is assumed."""

from collections import Counter
from fractions import Fraction
from itertools import product
from typing import Sequence

Histogram = dict[int, int]


def field_product(left: int, right: int, polynomial: int) -> int:
    """Multiply binary polynomials modulo a supplied irreducible polynomial."""
    degree = polynomial.bit_length() - 1
    result = 0
    while right:
        if right & 1:
            result ^= left
        right >>= 1
        left <<= 1
        if left & (1 << degree):
            left ^= polynomial
    return result


def affine_words(size: int, polynomial: int) -> list[tuple[int, ...]]:
    """All affine seeds, including slope zero, in a declared binary field."""
    if size != 1 << (polynomial.bit_length() - 1):
        raise ValueError("field size and polynomial degree differ")
    # This exhaustive permutation check rejects reducible polynomials here.
    multiples = [tuple(field_product(a, k, polynomial) for k in range(size))
                 for a in range(size)]
    if any(len(set(row)) != size for row in multiples[1:]):
        raise ValueError("the polynomial does not define the requested field")
    return [tuple(value ^ b for value in multiples[a])
            for a, b in product(range(size), repeat=2)]


def convolve(left: Histogram, right: Histogram) -> Histogram:
    result: Counter[int] = Counter()
    for a, count_a in left.items():
        for b, count_b in right.items():
            result[a + b] += count_a * count_b
    return dict(result)


def cycle_histogram(words: Sequence[Sequence[int]], counts: Sequence[int],
                    thresholds: Sequence[int], signs: Sequence[int],
                    cycle: int) -> Histogram:
    return dict(Counter(
        sum(sign for word, count, threshold, sign in
            zip(row, counts, thresholds, signs, strict=True)
            if cycle < count and word < threshold)
        for row in words
    ))


def fresh_stream_histogram(words: Sequence[Sequence[int]], counts: Sequence[int],
                           thresholds: Sequence[int], signs: Sequence[int],
                           length: int) -> tuple[Histogram, list[Histogram]]:
    """Fresh independent seed each cycle; independence is a model assumption."""
    cycles = [cycle_histogram(words, counts, thresholds, signs, t)
              for t in range(length)]
    accumulated = {0: 1}
    for histogram in cycles:
        accumulated = convolve(accumulated, histogram)
    return accumulated, cycles


def reused_stream_histogram(words: Sequence[Sequence[int]], counts: Sequence[int],
                            thresholds: Sequence[int], signs: Sequence[int]) -> Histogram:
    """One fixed seed across all cycles, an intentionally different model."""
    return dict(Counter(
        sum(sign * count for word, count, threshold, sign in
            zip(row, counts, thresholds, signs, strict=True) if word < threshold)
        for row in words
    ))


def independent_histogram(counts: Sequence[int], thresholds: Sequence[int],
                          signs: Sequence[int], size: int) -> Histogram:
    """Fully independent threshold words, including independence across time."""
    result = {0: 1}
    for count, threshold, sign in zip(counts, thresholds, signs, strict=True):
        step = {key: value for key, value in ((0, size - threshold), (sign, threshold))
                if value}
        for _ in range(count):
            result = convolve(result, step)
    return result


def moments(histogram: Histogram, divisor: int) -> tuple[Fraction, Fraction]:
    total = sum(histogram.values())
    mean = Fraction(sum(value * count for value, count in histogram.items()), total)
    second = Fraction(sum(value * value * count for value, count in histogram.items()), total)
    return mean / divisor, (second - mean * mean) / (divisor * divisor)


def tail_probability(histogram: Histogram, divisor: int, reference: Fraction,
                     tolerance: Fraction) -> Fraction:
    failed = sum(count for value, count in histogram.items()
                 if abs(Fraction(value, divisor) - reference) > tolerance)
    return Fraction(failed, sum(histogram.values()))


def reference_value(counts: Sequence[int], thresholds: Sequence[int],
                    signs: Sequence[int], size: int, length: int) -> Fraction:
    return Fraction(sum(sign * count * threshold for count, threshold, sign in
                        zip(counts, thresholds, signs, strict=True)), size * length)


def variance_laws(counts: Sequence[int], thresholds: Sequence[int],
                  signs: Sequence[int], size: int, length: int) -> dict[str, Fraction]:
    probabilities = [Fraction(value, size) for value in thresholds]
    independent = sum(count * p * (1 - p) for count, p in zip(counts, probabilities))
    common = sum(
        signs[i] * signs[j] * min(counts[i], counts[j])
        * (min(probabilities[i], probabilities[j]) - probabilities[i] * probabilities[j])
        for i in range(len(counts)) for j in range(len(counts))
    )
    reused = sum(count * count * p * (1 - p)
                 for count, p in zip(counts, probabilities))
    scale = length * length
    return {"independent": independent / scale, "affine_fresh": independent / scale,
            "common_fresh": common / scale, "affine_reused": reused / scale}


def balanced_prefix_value(counts: Sequence[int], thresholds: Sequence[int],
                           signs: Sequence[int], size: int, length: int) -> Fraction:
    """Half-up phase accumulator on weights, gated by thermometer activations."""
    codes = [(2 * count * threshold + size) // (2 * size)
             for count, threshold in zip(counts, thresholds, strict=True)]
    return Fraction(sum(sign * code for sign, code in zip(signs, codes)), length)
