"""Find dyadic suffix totals compatible with an exact reduction prefix."""

from dataclasses import dataclass

from dyadic_reduction_exactness import ExtremalSubsets


@dataclass(frozen=True)
class CongruenceInterval:
    low: int
    high: int
    exponent: int
    residue: int

    def first(self):
        step = 1 << self.exponent
        candidate = self.low + (self.residue - self.low) % step
        return candidate if candidate <= self.high else None


def admissible_totals(prefix: ExtremalSubsets, precision, low, high, exponent=0, residue=0):
    """Describe exactly the allowable singleton suffixes within a lattice interval."""
    if low > high or prefix.required_precision()[0] > precision:
        return ()
    positive, negative = prefix.positive, prefix.negative
    reach = max(abs(low-negative), abs(high+positive))
    last_cliff = max(0, reach.bit_length() - precision)
    breaks = set()
    least_toggle = None
    for bit in range(1, last_cliff + 1):
        threshold = 1 << (precision + bit - 1)
        left = negative - threshold
        right = threshold - positive
        breaks.update((left + 1, right))
        leaf = prefix.minima.get(bit - 1)
        if leaf is not None:
            least_toggle = leaf if least_toggle is None else min(least_toggle, leaf)
        if least_toggle is not None:
            low = max(low, left - least_toggle + 1)
            high = min(high, right + least_toggle - 1)
    if low > high:
        return ()

    result = []
    cuts = [low, *sorted(point for point in breaks if low < point <= high), high + 1]
    for begin, end in zip(cuts[:-1], cuts[1:], strict=True):
        pos_bit = max(0, max(0, positive + begin).bit_length() - precision)
        neg_bit = max(0, max(0, negative - begin).bit_length() - precision)
        constraints = ((pos_bit, -positive), (neg_bit, negative), (exponent, residue))
        bits, representative = max(constraints, key=lambda rule: rule[0])
        if any((representative - value) % (1 << width) for width, value in constraints):
            continue
        band = CongruenceInterval(begin, end - 1, bits, representative % (1 << bits))
        if band.first() is not None:
            result.append(band)
    return tuple(result)


def has_admissible_total(prefix, precision, low, high, exponent, residue):
    """Use a near-zero witness before describing all congruence intervals."""
    step = 1 << exponent
    positive_start = max(low, 0)
    positive = positive_start + (residue - positive_start) % step
    negative_stop = min(high, -1)
    negative = negative_stop - (negative_stop - residue) % step
    for candidate in (positive, negative):
        if low <= candidate <= high:
            combined = prefix.merge(ExtremalSubsets.observe((candidate,)))
            if combined.required_precision()[0] <= precision:
                return True
    return bool(admissible_totals(prefix, precision, low, high, exponent, residue))
