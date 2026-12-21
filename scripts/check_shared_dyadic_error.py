"""Cross-check exact errors of several dyadic rounders sharing one input."""

import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path


def next_relation(bit, bound_bit, previous):
    if bit == bound_bit:
        return previous
    return 1 if bit else -1


def nonnegative_extrema(lower, upper, coefficients):
    bits = max(upper.bit_length(), len(coefficients))
    tails = [0] * bits
    weight = 0
    for bit_index in range(bits - 1, -1, -1):
        tails[bit_index] = weight
        if bit_index < len(coefficients):
            weight += coefficients[bit_index]
    states = {(False, 0, 0, 0): ((0, 0), (0, 0))}
    for index in range(bits):
        next_states = {}
        place = 1 << index
        coefficient = coefficients[index] if index < len(coefficients) else 0
        lo_bit = (lower >> index) & 1
        hi_bit = (upper >> index) & 1
        for (sticky, previous, lo, hi), (small, large) in states.items():
            for bit in (0, 1):
                key = (sticky or bool(previous), bit,
                       next_relation(bit, lo_bit, lo), next_relation(bit, hi_bit, hi))
                round_up = bool(previous and (sticky or bit))
                delta = place * (coefficient * round_up - tails[index] * bit)
                small_next = (small[0] + delta, small[1] + place * bit)
                large_next = (large[0] + delta, large[1] + place * bit)
                if key in next_states:
                    best_small, best_large = next_states[key]
                    small_next = min(small_next, best_small)
                    large_next = max(large_next, best_large)
                next_states[key] = (small_next, large_next)
        states = next_states
    valid = [extrema for (_, _, lo, hi), extrema in states.items() if lo >= 0 and hi <= 0]
    return min(pair[0] for pair in valid), max(pair[1] for pair in valid)


def extrema(lower, upper, coefficients):
    parts = []
    if upper >= 0:
        parts.append(nonnegative_extrema(max(lower, 0), upper, coefficients))
    if lower < 0:
        small, large = nonnegative_extrema(max(-upper, 1), -lower, coefficients)
        parts.append(((-large[0], -large[1]), (-small[0], -small[1])))
    return min(p[0] for p in parts), max(p[1] for p in parts)


def rounded(x, step):
    quotient, remainder = divmod(x, step)
    half = step // 2
    if step != 1 and (remainder > half or (remainder == half and quotient % 2)):
        quotient += 1
    return quotient * step


def error(x, coefficients):
    return sum(coefficient * (rounded(x, 1 << k) - x)
               for k, coefficient in enumerate(coefficients) if coefficient)


def check_table(lower, upper, coefficients):
    low, high = extrema(lower, upper, coefficients)
    expected = [error(x, coefficients) for x in range(lower, upper + 1)]
    assert low[0] == min(expected) and high[0] == max(expected), (lower, upper, coefficients)
    for value, witness in (low, high):
        assert lower <= witness <= upper and error(witness, coefficients) == value
    return low, high


def run():
    menus = ((0, 1, -1), (0, 1, 1), (3, 0, -2, 0, 1),
             (0, -4, 2, -3, 6), (0, 0, 0, 1),
             (0, 2, -1, 0, 0, 1), (0, 0, 0), (0, 3, 0, 0, -2, 1))
    checks = 0
    for lower, upper in combinations_with_replacement(range(-16, 17), 2):
        for coefficients in menus:
            check_table(lower, upper, coefficients)
            checks += 1
    for k in range(1, 19):
        # Deliberately cross both midpoint parities, including at a high bit.
        weight = 1 << k
        coefficients = (0, 1, *([0] * (k - 1)), -3, 2)
        for center in (2 * weight, 3 * weight, 5 * weight):
            check_table(center - 4, center + 4, coefficients)
            check_table(-center - 4, -center + 4, coefficients)
            checks += 2
    examples = []
    for coefficients in menus:
        low, high = check_table(-32, 32, coefficients)
        separate = sum(abs(c) * (1 << (k - 1)) for k, c in enumerate(coefficients) if k)
        assert max(abs(low[0]), abs(high[0])) <= separate
        examples.append(dict(coefficients=coefficients, minimum=low, maximum=high,
                             separate_upper_bound=separate))
    wide_worked = extrema(0, (1 << 60) - 1, (0, 1, -1))
    assert tuple(pair[0] for pair in wide_worked) == (-2, 2)
    return dict(signed_interval_checks=checks, examples=examples,
                wide_input=dict(bits=60, minimum=wide_worked[0], maximum=wide_worked[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
