"""Sharp orientation bounds and charged source-side route coupling certificates."""

from dataclasses import dataclass
from math import isqrt
from random import Random


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def ceil_sqrt(value):
    root = isqrt(value)
    return root + (root * root < value)


def cheap_radius(a, b):
    """Bound sqrt(a*b) by the minimum of three dyadic AM–GM bounds."""
    if not a or not b:
        return 0
    shift = (a.bit_length() - b.bit_length()) // 2
    bounds = []
    for k in range(shift - 1, shift + 2):
        numerator = a + (b << (2 * k)) if k >= 0 else (a << (-2 * k)) + b
        denominator = 1 << (abs(k) + 1)
        bounds.append(-(-numerator // denominator))
    return min(bounds)


def sign_set(lo, hi):
    return tuple(v for v, possible in ((-1, lo < 0), (0, lo <= 0 <= hi), (1, hi > 0)) if possible)


def orientation_bounds(a, b, c, lower, upper, *, dyadic=False):
    """Return doubled outward bounds on x^T G y given their source Gram."""
    assert a >= 0 and b >= 0 and c * c <= a * b and 0 <= lower <= upper
    radius = cheap_radius(a, b) if dyadic else ceil_sqrt(a * b)
    midpoint = (upper + lower) * c
    half_width = (upper - lower) * radius
    return midpoint - half_width, midpoint + half_width


def row_gram(rows):
    gram = [[0] * len(rows) for _ in rows]
    for i, a in enumerate(rows):
        for j in range(i + 1):
            value = dot(a, rows[j])
            gram[i][j] = gram[j][i] = abs(value)
    return gram


def spectral_upper(gram, remaining):
    return max((sum(gram[i][j] for j in remaining) for i in remaining), default=0)


def choose_lanes(gram, count, policy):
    if policy == "norm":
        return tuple(sorted(range(len(gram)), key=lambda i: (-gram[i][i], i))[:count])
    assert policy == "deletion"
    active = set(range(len(gram)))
    row_sums = [sum(row) for row in gram]
    order = []
    for _ in range(count):
        def remainder(removed):
            return max((row_sums[i] - gram[i][removed] for i in active if i != removed), default=0)
        chosen = min(active, key=lambda i: (remainder(i), -gram[i][i], i))
        order.append(chosen)
        active.remove(chosen)
        for i in active:
            row_sums[i] -= gram[i][chosen]
    return tuple(order)


@dataclass(frozen=True)
class Bank:
    rows: tuple
    order: tuple
    upper: dict
    gain: int

    def sketch(self, source):
        return tuple(dot(self.rows[i], source) for i in self.order)


def compile_bank(rows, counts, policy, gain=1):
    return compile_with_gram(rows, row_gram(rows), counts, policy, gain)


def compile_with_gram(rows, gram, counts, policy, gain=1):
    order = choose_lanes(gram, max(counts), policy)
    upper = {n: spectral_upper(gram, set(range(len(gram))) - set(order[:n])) for n in counts}
    return Bank(tuple(rows), order, upper, gain)


def certificate(bank, pa, pb, source_moments, count, *, dyadic=False):
    """Bound twice the interaction numerator in units scaled by gain squared."""
    assert len(pa) >= count and len(pb) >= count
    exact = 2 * dot(pa[:count], pb[:count])
    lo, hi = orientation_bounds(*source_moments, 0, bank.upper[count], dyadic=dyadic)
    return exact + lo, exact + hi


def controls():
    random = Random(20261217)
    checked = 0
    for _ in range(192):
        rows = [tuple(random.randrange(-4, 5) for _ in range(5)) for _ in range(4)]
        x = tuple(random.randrange(-6, 7) for _ in range(5))
        y = tuple(random.randrange(-6, 7) for _ in range(5))
        full = 2 * dot([dot(r, x) for r in rows], [dot(r, y) for r in rows])
        moments = dot(x, x), dot(y, y), dot(x, y)
        gram = row_gram(rows)
        for policy in ("norm", "deletion"):
            bank = compile_with_gram(rows, gram, (0, 1, 2, 4), policy)
            left, right = bank.sketch(x), bank.sketch(y)
            for count in bank.upper:
                lo, hi = certificate(bank, left, right, moments, count)
                wide_lo, wide_hi = certificate(bank, left, right, moments, count, dyadic=True)
                assert wide_lo <= lo <= full <= hi <= wide_hi
                if count == len(rows):
                    assert lo == hi == full
                checked += 1
    # Identical Euclidean Gram data, and opposite receiver interactions.
    assert orientation_bounds(25, 25, 7, 0, 9) == (-162, 288)
    assert dot((4, 3), (4, -3)) == dot((3, 4), (-3, 4)) == 7
    assert 18 * 4 * 4 == 288 and 18 * 3 * -3 == -162
    return checked
