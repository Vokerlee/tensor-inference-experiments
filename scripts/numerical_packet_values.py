"""Finite residual optimal-VALUE machine under declared integer packet prices.

This does not emit irrevocable commands or model native chip time or energy.
Eligibility must be hereditary at the same mode price; source aliases are not
made independent by this module. A caller supplies the feasible input language.
"""

from dataclasses import dataclass
from functools import reduce

from floating_observations import Book, FixedObservation, covering, merge_fixed


@dataclass(frozen=True)
class Mode:
    book: Book
    capacity: int
    price: int

    def __post_init__(self):
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("a positive integer capacity is required")
        if type(self.price) is not int or self.price < 0:
            raise ValueError("a nonnegative integer mode price is required")


def eligible(labels: tuple[FixedObservation, ...], mode: Mode) -> bool:
    if not labels or len(labels) > mode.capacity:
        return False
    merged = reduce(merge_fixed, labels)
    return merged.safe(mode.book, covering(merged.maximum, mode.book))


def transition(labels, increments, new_label, modes, fallback=1):
    """Append one observed unit, returning bounded state and optimal increment."""
    if type(fallback) is not int or fallback < 1:
        raise ValueError("a positive integer fallback price is required")
    horizon = max((mode.capacity for mode in modes), default=1)
    window = labels + (new_label,)
    increment = fallback
    for mode in modes:
        for length in range(1, min(mode.capacity, len(window)) + 1):
            if eligible(window[-length:], mode):
                previous = sum(increments[-(length - 1):]) if length > 1 else 0
                increment = min(increment, mode.price - previous)
    if not 0 <= increment <= fallback:
        raise ValueError("the state or hereditary service contract is inconsistent")
    limit = horizon - 1
    return (window[-limit:] if limit else (),
            (increments + (increment,))[-limit:] if limit else (), increment)


def evaluate(labels, modes, fallback=1):
    """Retain finite-control transitions and prefix values for an evidence record."""
    window, increments, total = (), (), 0
    prefixes, outputs, eligibility = [0], [], []
    for label in labels:
        extended = window + (label,)
        eligibility.append([
            [eligible(extended[-length:], mode)
             for length in range(1, min(mode.capacity, len(extended)) + 1)]
            for mode in modes
        ])
        window, increments, increment = transition(
            window, increments, label, modes, fallback
        )
        total += increment
        prefixes.append(total)
        outputs.append(increment)
    return dict(prefixes=prefixes, increments=outputs, eligibility=eligibility)
