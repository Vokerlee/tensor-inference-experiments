"""Exact covered-FP8 action observations with modeled conditional acquisition.

Fixed positive absolute tolerance; finite BF16 values; ideal POT scaling.
This reference models numerical decisions and enabled work, not native casts,
hardware registers, matrix arithmetic, energy or physical throughput.
"""

from dataclasses import dataclass
from fractions import Fraction

from floating_observations import E4, covering, require_source


FORMATS = ("e4m3fn", "e5m2")


def _tolerance(epsilon):
    if not isinstance(epsilon, Fraction) or epsilon <= 0:
        raise ValueError("a positive exact fixed tolerance is required")


@dataclass(frozen=True)
class ActionState:
    """Canonical logical state; source/tolerance binding is not a free header.

    Reachability from numerical source values is established by acquisition,
    not by accepting every syntactically valid constructor argument.
    """

    epsilon: Fraction
    c: int
    shape: int

    def __post_init__(self):
        _tolerance(self.epsilon)
        if type(self.c) is not int or type(self.shape) is not int:
            raise ValueError("integer canonical fields are required")
        if self.shape in (62, 63):
            if self.c != 0:
                raise ValueError("sentinels use the canonical placeholder c=0")
        elif not (-141 <= self.c <= 120 and 0 <= self.shape <= 48):
            raise ValueError("invalid finite BF16 action state")

    @property
    def kind(self):
        if self.shape == 62:
            return "zero"
        if self.shape == 63:
            return "refuse"
        if self.shape <= 18:
            return "both"
        if self.shape <= 33:
            return "e4_only"
        if self.shape <= 47:
            return "e5_only"
        return "ray"

    def intervals(self):
        """Return normalized scale intervals; None means an empty format."""
        if self.shape == 62:
            return ((None, None), (None, None))
        if self.shape == 63:
            return (None, None)
        if self.shape <= 18:
            upper = self.c + self.shape
            return ((self.c, upper), (self.c, upper + 14))
        if self.shape <= 33:
            return ((self.c, self.c + self.shape - 19), None)
        if self.shape <= 47:
            return (None, (self.c, self.c + self.shape - 34))
        return ((self.c, None), (self.c, None))

    def safe(self, name, scale):
        if name not in FORMATS or type(scale) is not int:
            raise ValueError("a declared format and integer actual scale are required")
        index = FORMATS.index(name)
        interval = self.intervals()[index]
        coordinate = scale + (7 if index else 0)
        return (interval is not None
                and (interval[0] is None or interval[0] <= coordinate)
                and (interval[1] is None or coordinate <= interval[1]))


def _state(epsilon, c, failure, bad3, bad4):
    if c is None:
        return ActionState(epsilon, 0, 62)
    if bad4:
        return ActionState(epsilon, 0, 63)
    if failure is None:
        if bad3:
            raise ValueError("a ray cannot have a failed precision test")
        return ActionState(epsilon, c, 48)
    width = failure + 8 - c
    if width >= 0:
        return ActionState(epsilon, c, 19 + width if bad3 else width)
    if not bad3 and width + 14 >= 0:
        return ActionState(epsilon, c, 34 + width + 14)
    return ActionState(epsilon, 0, 63)


def from_verified_fields(maximum, failure, required_precision, epsilon):
    """Adapt already verified whole-source M/b/p fields; do not certify them."""
    _tolerance(epsilon)
    require_source(maximum)
    if maximum < 0 or type(required_precision) is not int or not 1 <= required_precision <= 8:
        raise ValueError("invalid source magnitude or required precision")
    if failure is not None and (type(failure) is not int or not -132 <= failure <= 129):
        raise ValueError("invalid native first-failure index")
    if (failure is None) != (maximum <= epsilon):
        raise ValueError("inconsistent range and missing first failure")
    c = covering(maximum, E4) if maximum else None
    return _state(epsilon, c, failure, required_precision > 3, required_precision > 4)


def _intersection(left, right):
    if left is None or right is None:
        return None
    lows = [v for v in (left[0], right[0]) if v is not None]
    highs = [v for v in (left[1], right[1]) if v is not None]
    low, high = max(lows, default=None), min(highs, default=None)
    return None if low is not None and high is not None and low > high else (low, high)


def merge(left, right):
    if left.epsilon != right.epsilon:
        raise ValueError("different tolerance contracts cannot be merged")
    e4, e5 = [_intersection(a, b) for a, b in zip(left.intervals(), right.intervals())]
    if e4 is None and e5 is None:
        return ActionState(left.epsilon, 0, 63)
    if e4 == e5 == (None, None):
        return ActionState(left.epsilon, 0, 62)
    c = (e4 if e4 is not None else e5)[0]
    if e4 is not None and e5 is not None:
        shape = 48 if e4[1] is None else e4[1] - c
    elif e4 is not None:
        shape = 19 + e4[1] - c
    else:
        shape = 34 + e5[1] - c
    return ActionState(left.epsilon, c, shape)
