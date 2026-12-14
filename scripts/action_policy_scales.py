"""Finite witness scales for a fixed-tolerance, format-priority policy query."""

from action_observations import FORMATS, _tolerance
from floating_observations import ceil_log, power


def policy_scales(epsilon, name, allowed):
    """A finite witness domain; preserves existence, not all specified scales."""
    _tolerance(epsilon)
    if name not in FORMATS:
        raise ValueError("unsupported format")
    allowed = tuple(allowed)
    if any(type(scale) is not int for scale in allowed):
        raise ValueError("integer actual scale support is required")
    shift = 7 if name == "e5m2" else 0
    normalized = sorted({scale + shift for scale in allowed})
    log = ceil_log(epsilon)
    floor = log - (epsilon < power(log))
    minimum_failure = max(-132, floor + 2)
    minimum_upper = minimum_failure + (22 if shift else 8)
    low, high = sorted((minimum_upper, 120))
    central = [scale for scale in normalized if low <= scale <= high]
    if minimum_upper > 120:
        central = central[:1]
    below = [scale for scale in normalized if scale < low]
    above = [scale for scale in normalized if scale > high]
    kept = central + below[-1:] + above[:1]
    return tuple(sorted(scale - shift for scale in kept))


def select(state, allowed, *, priority=FORMATS):
    if len(priority) != 2 or set(priority) != set(FORMATS):
        raise ValueError("priority must order the two declared formats")
    for name in priority:
        for scale in policy_scales(state.epsilon, name, allowed[name]):
            if state.safe(name, scale):
                return name, scale
    return None
