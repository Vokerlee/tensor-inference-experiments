"""Exact fixed-grid ordered rounding from a base prefix and tie-parity masks."""

from fractions import Fraction


def grid_prefixes(initial_code: int, ratios: list[Fraction]) -> dict:
    """Return every hypothetical nearest-even prefix in the supplied unit."""
    if not 0 < len(ratios) <= 32:
        raise ValueError("a nonempty segment of at most 32 terms is required")
    prefix, total, tie_mask, odd_tie_mask = [], 0, 0, 0
    for index, ratio in enumerate(ratios):
        lower = ratio.numerator // ratio.denominator
        residual = ratio - lower
        tie = residual == Fraction(1, 2)
        total += lower + int(residual > Fraction(1, 2))
        prefix.append(total)
        if tie:
            tie_mask |= 1 << index
            odd_tie_mask |= (total & 1) << index
    corrections = 0
    for index in range(len(ratios)):
        if not tie_mask & (1 << index):
            continue
        earlier = tie_mask & ((1 << index) - 1)
        previous = ((odd_tie_mask >> (earlier.bit_length() - 1)) & 1
                    if earlier else initial_code & 1)
        current = (odd_tie_mask >> index) & 1
        corrections |= (previous ^ current) << index
    codes = [initial_code + value + (corrections & ((1 << (index + 1)) - 1)).bit_count()
             for index, value in enumerate(prefix)]
    return {"base_prefixes": prefix, "tie_mask": tie_mask,
            "odd_tie_mask": odd_tie_mask, "correction_mask": corrections,
            "prefix_codes": codes}


def admitted(initial_code: int, ratios: list[Fraction], precision: int) -> dict:
    """Certify strict interior prefixes in one positive normal binade."""
    if precision < 2 or not (1 << (precision - 1)) <= initial_code < (1 << precision):
        raise ValueError("initial code must be in the supplied precision's binade")
    result = grid_prefixes(initial_code, ratios)
    result["accepted"] = all((1 << (precision - 1)) < value < (1 << precision)
                             for value in result["prefix_codes"])
    return result
