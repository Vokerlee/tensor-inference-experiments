"""Scalar interval controls for coherent affine INT8 component rows.

Six live extrema constrain both components and their signed combination.
This is a numerical/control experiment, not an RTL implementation or a claim
that generic centering, affine correction or interval feasibility is novel.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class RangeSummary:
    r_min: float
    r_max: float
    v_min: float
    v_max: float
    z_min: float
    z_max: float

    def __post_init__(self):
        pairs = (
            (self.r_min, self.r_max),
            (self.v_min, self.v_max),
            (self.z_min, self.z_max),
        )
        if any(
            not math.isfinite(low) or not math.isfinite(high) or low > high
            for low, high in pairs
        ):
            raise ValueError("finite ordered extrema required")

    @property
    def maximum(self):
        return max(abs(v) for v in vars(self).values())

    @property
    def component_maximum(self):
        return max(abs(v) for v in (self.r_min, self.r_max, self.v_min, self.v_max))

    def continuous_radius(self):
        """Unbounded real centers only; integer/bounded admission is separate."""
        return max(
            (self.r_max - self.r_min) / 2,
            (self.v_max - self.v_min) / 2,
            (self.z_max - self.z_min) / 2,
            (self.r_max + self.v_max - self.z_min) / 3,
            (self.z_max - self.r_min - self.v_min) / 3,
        )


def observe(values, sign=-1):
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.complex64
        or values.ndim != 2
        or not len(values)
        or not 1 <= values.shape[1] <= 256
        or type(sign) is not int
        or sign not in (-1, 1)
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite complex64 K256 rows and explicit sign required")
    real, imag = values.real, values.imag
    with np.errstate(over="ignore"):
        combined = real + imag if sign == 1 else real - imag
    if not np.isfinite(combined).all():
        raise ValueError("finite FP32 signed-combination range required")
    summaries = []
    for r, i, z in zip(real, imag, combined, strict=True):
        lo, hi = float(i.min()), float(i.max())
        summaries.append(
            RangeSummary(
                float(r.min()),
                float(r.max()),
                lo if sign == 1 else -hi,
                hi if sign == 1 else -lo,
                float(z.min()),
                float(z.max()),
            )
        )
    return summaries


def intervals(summary, step, *, guard=126, bound=127):
    if (
        not isinstance(summary, RangeSummary)
        or not math.isfinite(step)
        or step <= 0
        or type(guard) is not int
        or guard < 1
        or type(bound) is not int
        or bound < 0
    ):
        raise ValueError("finite extrema, positive scale and integer limits required")
    # Python/FP64 is a scalar reference for exponent/rounding/address logic;
    # no physical FP64 unit or timing is inferred from this implementation.
    return (
        max(-bound, math.ceil(summary.r_max / step - guard)),
        min(bound, math.floor(summary.r_min / step + guard)),
        max(-bound, math.ceil(summary.v_max / step - guard)),
        min(bound, math.floor(summary.v_min / step + guard)),
        math.ceil(summary.z_max / step - guard),
        math.floor(summary.z_min / step + guard),
    )


def _clamp(value, low, high):
    return min(max(value, low), high)


def centers(summary, step, *, guard=126, bound=127, method="joint", means=None):
    """None means infeasible. A joint tie first minimizes nonzero corrections."""
    lr, ur, li, ui, lz, uz = intervals(summary, step, guard=guard, bound=bound)
    if method not in ("joint", "zero", "midpoint", "mean"):
        raise ValueError("a declared center control required")
    if lr > ur or li > ui or lz > uz or max(lr + li, lz) > min(ur + ui, uz):
        return None
    if method != "joint":
        if method == "zero":
            real = imag = 0
        elif method == "midpoint":
            real = round((summary.r_min + summary.r_max) / (2 * step))
            imag = round((summary.v_min + summary.v_max) / (2 * step))
        else:
            if means is None or len(means) != 2 or not all(map(math.isfinite, means)):
                raise ValueError("two finite current means required")
            real, imag = (round(value / step) for value in means)
        real, imag = _clamp(real, -bound, bound), _clamp(imag, -bound, bound)
        return (
            (real, imag)
            if lr <= real <= ur and li <= imag <= ui and lz <= real + imag <= uz
            else None
        )
    if lr <= 0 <= ur and li <= 0 <= ui and lz <= 0 <= uz:
        return 0, 0
    one = []
    if lr <= 0 <= ur and max(li, lz) <= min(ui, uz):
        one.append((0, _clamp(0, max(li, lz), min(ui, uz))))
    if li <= 0 <= ui and max(lr, lz) <= min(ur, uz):
        one.append((_clamp(0, max(lr, lz), min(ur, uz)), 0))
    if one:
        return min(one, key=lambda pair: (abs(pair[0]) + abs(pair[1]), pair))
    total = _clamp(0, max(lr + li, lz), min(ur + ui, uz))
    real = _clamp(0, max(lr, total - ui), min(ur, total - li))
    return real, total - real


def ceil_exponent(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("positive finite scale bound required")
    mantissa, exponent = math.frexp(value)
    return exponent - 1 if mantissa == 0.5 else exponent


def plan(summary, *, method="joint", guard=126, bound=127, means=None):
    if not isinstance(summary, RangeSummary):
        raise ValueError("range summary required")
    if method not in ("joint", "zero", "midpoint", "mean"):
        raise ValueError("a declared center control required")
    if type(guard) is not int or guard < 1 or type(bound) is not int or bound < 0:
        raise ValueError("positive guard and bounded integer centers required")
    if method == "mean" and (
        means is None or len(means) != 2 or not all(map(math.isfinite, means))
    ):
        raise ValueError("two finite current means required")
    if summary.maximum == 0:
        return dict(step=1.0, exponent=0, centers=(0, 0), scalar_candidate_checks=1)
    if method == "zero":
        exponent = max(
            -126,
            ceil_exponent(max(summary.maximum / guard, np.finfo(np.float32).tiny)),
        )
        if exponent > 127:
            raise ValueError("no finite normal FP32 power-of-two step admitted")
        return dict(
            step=math.ldexp(1.0, exponent),
            exponent=exponent,
            centers=(0, 0),
            scalar_candidate_checks=1,
        )
    lower = max(summary.component_maximum / (guard + bound), np.finfo(np.float32).tiny)
    first = max(-126, ceil_exponent(lower))
    for exponent in range(first, 128):
        step = math.ldexp(1.0, exponent)
        pair = centers(
            summary, step, guard=guard, bound=bound, method=method, means=means
        )
        if pair is not None:
            return dict(
                step=step,
                exponent=exponent,
                centers=pair,
                scalar_candidate_checks=exponent - first + 1,
            )
    raise ValueError("no finite normal FP32 power-of-two step admitted")
