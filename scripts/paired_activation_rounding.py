"""Dyadic two-lane encoder using a prepared block-diagonal error metric."""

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
