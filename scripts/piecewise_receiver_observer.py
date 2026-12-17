"""Transport a signed observer's bounded residual through vector operations."""

from dataclasses import dataclass
from itertools import product

from dyadic_signed_observer import power_ceiling, power_two_radius, square_norm


GAIN_UNIT = 4
GAIN_SQUARED = GAIN_UNIT**2


@dataclass(frozen=True)
class ReceiverPlan:
    ceiling: int
    diagonal: tuple[int, ...]
    absolute_rows: tuple[int, ...]
    pairs: tuple[tuple[int, int, int], ...]

    @classmethod
    def prepare(cls, gram, pairs=(), ceiling=None):
        size = len(gram)
        used = [i for pair in pairs for i in pair]
        if pairs and sorted(used) != list(range(size)):
            raise ValueError("Difference pairs must partition receiving coordinates")
        return cls(
            power_ceiling(gram) if ceiling is None else ceiling,
            tuple(int(gram[i, i]) for i in range(size)),
            tuple(sum(abs(int(value)) for value in row) for row in gram),
            tuple((i, j, int(gram[i, j])) for i, j in pairs),
        )

    def readout(self, values):
        activated = tuple(max(0, int(x)) for x in values)
        if self.pairs:
            return tuple(activated[j] - activated[i] for i, j, _ in self.pairs)
        return activated


def gain_range(center, radius):
    """Return quarter-grid bounds on the ReLU secant from center to reference."""
    if center + radius <= 0:
        return 0, 0
    if center - radius >= 0:
        return GAIN_UNIT, GAIN_UNIT
    if (center << 2) <= -(radius + (radius << 1)):
        return 0, 1
    if (center << 1) <= -radius:
        return 0, 2
    return 0, GAIN_UNIT


def projected_caps(plan, gain):
    upper = [hi**2 for _, hi in gain]
    row_bound = [level * coefficient for level, coefficient in zip(upper, plan.absolute_rows, strict=True)]
    if plan.pairs:
        spectral = plan.ceiling * max(upper[i] + upper[j] for i, j, _ in plan.pairs)
        diagonal = max(row_bound[i] + row_bound[j] for i, j, _ in plan.pairs)
        trace = sum(max(
            x*x*plan.diagonal[i] + y*y*plan.diagonal[j] - 2*cross*x*y
            for x, y in product(gain[i], gain[j])
        ) for i, j, cross in plan.pairs)
    else:
        spectral = plan.ceiling * max(upper)
        diagonal = max(row_bound)
        trace = sum(level * q for level, q in zip(upper, plan.diagonal, strict=True))
    return min(spectral, diagonal, trace)


def transport(plan, observed, lift, tail, scale):
    """Return independent squared terms for the centered triangle bound.

    Observed and lift use the same scaled output lattice. The remaining
    ellipsoid has Gram entries multiplied by tail * scale**2. The returned
    squared energies use a further factor of GAIN_SQUARED.
    """
    centers = tuple(int(y) - int(a) for y, a in zip(observed, lift, strict=True))
    radii = tuple(power_two_radius(diagonal * tail) * scale for diagonal in plan.diagonal)
    y = plan.readout(observed)
    c = plan.readout(centers)
    shift_energy = GAIN_SQUARED * square_norm(a - b for a, b in zip(y, c, strict=True))
    gain = tuple(gain_range(center, radius) for center, radius in zip(centers, radii, strict=True))
    active = tuple((0, GAIN_UNIT if upper else 0) for _, upper in gain)
    hidden_scale = tail * scale**2
    return shift_energy, {
        "centered_global": plan.ceiling * GAIN_SQUARED * (2 if plan.pairs else 1) * hidden_scale,
        "active_mask": projected_caps(plan, active) * hidden_scale,
        "dyadic_secants": projected_caps(plan, gain) * hidden_scale,
    }, y, centers, radii


def sum_of_roots_fits(first, second, target):
    """Decide sqrt(first) + sqrt(second) <= sqrt(target) with integers."""
    remaining = target - first - second
    return remaining >= 0 and remaining**2 >= 4 * first * second


def guard_terms(known, hidden, candidate_energy, divisor):
    factor = (divisor + 1)**2
    return known * factor, hidden * factor, candidate_energy * GAIN_SQUARED


def admissible(known, hidden, candidate_energy, divisor):
    return sum_of_roots_fits(*guard_terms(known, hidden, candidate_energy, divisor))


def compact_guard(first, second, target, bits):
    """Round guard energies outward on one binary lattice, then compare."""
    shift = max(0, max(first, second, target).bit_length() - bits + 1)
    low = target >> shift
    up = (1 << shift) - 1
    high_first = (first + up) >> shift
    high_second = (second + up) >> shift
    assert max(high_first, high_second, low).bit_length() <= bits
    return sum_of_roots_fits(high_first, high_second, low)
