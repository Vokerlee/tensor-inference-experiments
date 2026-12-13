"""Finite-lattice controller controls and an offline resource potential.

No device implementation or physical cost is implied. Stochastic updates use
one ideal fresh fair bit; paired analysis supplies the same bit to both runs.
The rational potentials are analysis functions, not per-MAC hardware work.
"""

from fractions import Fraction

RULES = ("nearest-even", "floor", "ceiling", "alternating", "stochastic")


def nonnegative_integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def half_update(state, observation, rule, *, coin=0, step=0):
    state = nonnegative_integer(state, "state")
    observation = nonnegative_integer(observation, "observation")
    nonnegative_integer(step, "step")
    if rule not in RULES:
        raise ValueError("unsupported rounding rule")
    if type(coin) is not int or coin not in (0, 1):
        raise ValueError("coin must be the integer zero or one")
    lower, odd = divmod(state + observation, 2)
    if rule == "nearest-even":
        return lower + odd * (lower & 1)
    if rule == "floor":
        return lower
    if rule == "ceiling":
        return lower + odd
    if rule == "alternating":
        return lower + odd * (step & 1)
    return lower + odd * coin


def coupling_potential(distance):
    """Sharp expected common-input coupling updates for stochastic halving."""
    distance = nonnegative_integer(distance, "distance")
    if distance == 0:
        return Fraction(0)
    exponent = distance.bit_length() - 1
    return exponent + 1 + Fraction(distance, 1 << exponent)


def input_potential(distance):
    distance = nonnegative_integer(distance, "distance")
    return coupling_potential(distance) - int(distance > 0)


def hysteretic_mode(state, previous, lower, upper):
    """Strict crossings switch mode; both endpoints retain the previous bit."""
    nonnegative_integer(state, "state")
    nonnegative_integer(lower, "lower threshold")
    nonnegative_integer(upper, "upper threshold")
    if lower >= upper or type(previous) is not int or previous not in (0, 1):
        raise ValueError("ordered thresholds and one retained mode bit are required")
    if state > upper:
        return 1
    if state < lower:
        return 0
    return previous
