"""Exact partial continuation maps under a strict fixed-binade contract.

The integer map summarizes an already available product tape. Obtaining those
products and handling rejected contexts are separate, paid operations.
"""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Branch:
    displacement: int
    lower: int
    upper: int


@dataclass(frozen=True)
class Summary:
    precision: int
    branches: tuple[Branch | None, Branch | None]

    def apply(self, code: int) -> int:
        if type(code) is not int:
            raise TypeError("the incoming accumulator code must be an integer")
        branch = self.branches[code & 1]
        if branch is None or not branch.lower <= code <= branch.upper:
            raise ValueError("the context leaves the certified strict binade")
        return code + branch.displacement

    def record(self) -> list[list[int] | None]:
        return [None if branch is None else
                [branch.displacement, branch.lower, branch.upper]
                for branch in self.branches]


def canonical(parity: int, displacement: int, lower: int, upper: int) -> Branch | None:
    lower += (parity - lower) & 1
    upper -= (upper - parity) & 1
    return None if lower > upper else Branch(displacement, lower, upper)


def limits(precision: int) -> tuple[int, int]:
    if type(precision) is not int or precision < 2:
        raise ValueError("at least two significand bits are required")
    return (1 << (precision - 1)) + 1, (1 << precision) - 1


def identity(precision: int) -> Summary:
    lower, upper = limits(precision)
    return Summary(precision, tuple(canonical(q, 0, lower, upper) for q in (0, 1)))


def leaf(term: Fraction, precision: int) -> Summary:
    lower, upper = limits(precision)
    if not isinstance(term, (Fraction, int)):
        raise TypeError("a term must have an exact rational representation")
    value = Fraction(term)
    whole, remainder = divmod(value.numerator, value.denominator)
    branches = []
    for parity in (0, 1):
        comparison = 2 * remainder - value.denominator
        increment = whole + (int(comparison > 0) if comparison else
                             ((parity + whole) & 1))
        branches.append(canonical(parity, increment, max(lower, lower - increment),
                                  min(upper, upper - increment)))
    return Summary(precision, tuple(branches))


def concatenate(first: Summary, second: Summary) -> Summary:
    """Compose in execution order; both blocks use the same normalized binade."""
    if first.precision != second.precision:
        raise ValueError("summaries from different grids cannot be combined")
    branches = []
    for parity, left in enumerate(first.branches):
        right = None if left is None else second.branches[(parity + left.displacement) & 1]
        if left is None or right is None:
            branches.append(None)
            continue
        branches.append(canonical(
            parity, left.displacement + right.displacement,
            max(left.lower, right.lower - left.displacement),
            min(left.upper, right.upper - left.displacement),
        ))
    return Summary(first.precision, tuple(branches))


def prepare(terms: tuple[Fraction, ...], precision: int) -> Summary:
    """Balanced reduction; no actual initial accumulator is used in preparation."""
    level = [leaf(term, precision) for term in terms]
    if not level:
        return identity(precision)
    while len(level) > 1:
        level = [concatenate(level[i], level[i + 1]) if i + 1 < len(level) else level[i]
                 for i in range(0, len(level), 2)]
    return level[0]
