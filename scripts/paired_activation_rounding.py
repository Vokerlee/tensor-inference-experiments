"""Dyadic two-lane encoder using a prepared block-diagonal error metric."""

from functools import cache
from itertools import product

from contrast_operand_lowering import rnd_div


def pair_energy(left, right, signed_quarter):
    """Four times the squared metric norm for rho = signed_quarter/4."""
    return 4*(left**2+right**2) + 2*signed_quarter*left*right


def nearest_pair(x, y, step, cap, signed_quarter):
    """Return decoded values on the original quantizer grid."""
    assert step > 0 and 0 < abs(signed_quarter) < 4
    first, second = rnd_div(x, step), rnd_div(y, step)
    assert abs(first) <= cap and abs(second) <= cap
    ex, ey = first*step-x, second*step-y
    if signed_quarter*ex*ey <= 0:
        return first*step, second*step
    other_first = first - (1 if ex > 0 else -1)
    other_second = second - (1 if ey > 0 else -1)
    allow_first = abs(other_first) <= cap
    allow_second = abs(other_second) <= cap
    if allow_first and (not allow_second or abs(ex) >= abs(ey)):
        if 4*(step-2*abs(ex)) < 2*abs(signed_quarter)*abs(ey):
            first = other_first
    elif allow_second:
        if 4*(step-2*abs(ey)) < 2*abs(signed_quarter)*abs(ex):
            second = other_second
    return first*step, second*step


def neighbors(value, step, cap):
    """At most the two representable codes adjacent to the source value."""
    first = value//step
    last = -(-value//step)
    return tuple(sorted({max(-cap, min(cap, k))*step for k in (first, last)}))


def nearest_brackets(x, y, signed_quarter, first, second, base):
    """Joint rounding over two bracket pairs, including nonuniform grids."""
    ex, ey = base[0]-x, base[1]-y
    best, cost = base, pair_energy(ex, ey, signed_quarter)
    for a, b in product(first, second):
        candidate = pair_energy(a-x, b-y, signed_quarter)
        if candidate < cost:
            best, cost = (a, b), candidate
    return best


def nearest_dyadic_pair(x, y, signed_quarter, first, second, base):
    """Select the bracket optimum without squares or general products."""
    a, b = base
    ex, ey = a-x, b-y
    dx = sum(first)-2*a if len(first) == 2 else 0
    dy = sum(second)-2*b if len(second) == 2 else 0
    if not ex or not ey:
        return base

    def times_step(value, step):
        magnitude = abs(step)
        assert not magnitude or magnitude & (magnitude-1) == 0
        if not magnitude:
            return 0
        shifted = value << (magnitude.bit_length()-1)
        return shifted if step > 0 else -shifted

    change_x = times_step(4*(2*ex+dx)+2*signed_quarter*ey, dx)
    change_y = times_step(4*(2*ey+dy)+2*signed_quarter*ex, dy)
    opposite = (ex < 0) ^ (ey < 0) ^ (signed_quarter < 0)
    if opposite:
        if dx and dy:
            change_both = change_x+change_y+times_step(times_step(2*signed_quarter, dx), dy)
            if change_both < 0:
                return a+dx, b+dy
        return base
    best, left, right = min((change_x, a+dx, b), (change_y, a, b+dy))
    return (left, right) if best < 0 else base


@cache
def cover_coefficient(gap_shift, quarter):
    """Covering energy in units of the larger paired dyadic gap squared."""
    shorter = 2.**-gap_shift
    rho = quarter/4
    diagonal = 1+shorter**2-2*rho*shorter
    if shorter >= rho:
        return diagonal/(4*(1-rho**2))
    return max(shorter/(2*rho), diagonal/(2*(1-rho*shorter)))**2


def bracket_cover(larger, smaller, signed_quarter):
    """Two endpoint gaps, in the same integer lattice as the operands."""
    if not smaller:
        return larger**2/4
    assert larger >= smaller and signed_quarter
    assert larger & (larger-1) == smaller & (smaller-1) == 0
    return larger**2*cover_coefficient(larger.bit_length()-smaller.bit_length(), abs(signed_quarter))
