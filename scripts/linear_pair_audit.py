"""Independent rational interval certificate and integer-byte pair decoding.

No candidate codec, Torch, or candidate scale producer is imported. The
certificate assumes correctly rounded ordinary FP32 division and upward
containing scales whose rounded values are finite and normal.
"""

from fractions import Fraction
from functools import lru_cache

import numpy as np

from audit_ltx_source_storage import step_for


def nearest_even(value):
    floor = value.numerator // value.denominator
    tail = value - floor
    return floor + (tail > Fraction(1, 2) or (tail == Fraction(1, 2) and floor % 2))


@lru_cache(maxsize=6)
def certificate(width):
    if not isinstance(width, int) or isinstance(width, bool) or not 2 <= width <= 7:
        raise ValueError("a declared coarse width from two to seven is required")
    ratio = Fraction(2 ** (width - 1) - 1, 127)
    # 2^-22 also covers an exact subnormal scale whose upward representation
    # is the smallest normal FP32. Relative overshoot is still below 2^-22.
    scale_relative = Fraction(1, 1 << 22)
    fine_division = Fraction(1, 1 << 18)
    coarse_division = Fraction(1, 1 << 19)
    perturbation = (
        ratio * fine_division + 127 * ratio * scale_relative + coarse_division
    )
    eta, delta = Fraction(1, 1 << 15), Fraction(1, 1 << 12)
    if not perturbation < eta <= delta or not ratio + eta + delta < 1:
        raise ValueError("the declared interval errors do not fit one carry bit")
    table = []
    for fine in range(-127, 128):
        lower = ratio * (Fraction(fine) - Fraction(1, 2)) - delta
        upper = ratio * (Fraction(fine) + Fraction(1, 2)) + eta
        base = nearest_even(lower)
        if not 0 <= nearest_even(upper) - base <= 1:
            raise ValueError("interval reaches more than two adjacent coarse codes")
        table.append(base)
    return {
        "width": width,
        "ratio": str(ratio),
        "absolute_perturbation_bound": str(perturbation),
        "eta": str(eta),
        "delta": str(delta),
        "fine_codes_checked": len(table),
        "base_table": table,
        "assumptions": [
            "Same current maximum for fine and chosen coarse containing scales",
            "Scale ceilings are exact upward FP32 conversions and remain normal finite",
            "Source values are finite and within that maximum",
            "Ordinary correctly rounded FP32 divisions followed by nearest-even integer rounding",
            "Only the fine and declared coarse query, no raw source reconstruction",
        ],
    }


def reference_codes(saved, shape, group, coarse_width):
    payload, maximum = saved["payload"], saved["maxima"]
    if (
        payload.dtype != np.uint8
        or payload.ndim != 3
        or group not in (32, 64, 128, 256)
        or payload.shape[-1] != group * 9 // 8
        or maximum.shape != payload.shape[:-1]
        or tuple(shape) != (payload.shape[0], payload.shape[1] * group)
    ):
        raise ValueError("packed group and header geometry differs")
    if maximum.dtype == np.uint16:
        if np.any(maximum >= 0x7F80):
            raise ValueError("nonfinite or signed BF16 maximum")
        value = (maximum.astype(np.uint32) << 16).view(np.float32)
    elif maximum.dtype == np.float32:
        value = maximum
    else:
        raise ValueError("unsupported maximum type")
    if np.any(~np.isfinite(value) | (value < 0)):
        raise ValueError("invalid source maximum")
    octets = payload.reshape(*maximum.shape, -1, 9).astype(np.uint16)
    fields = []
    for lane in range(8):
        fields.append(
            (octets[..., lane] >> lane)
            | ((octets[..., lane + 1] & ((1 << (lane + 1)) - 1)) << (8 - lane))
        )
    words = np.stack(fields, axis=-1).reshape(*maximum.shape, group)
    fine = (words & 255).astype(np.uint8).view(np.int8)
    if np.any(fine == -128):
        raise ValueError("forbidden symmetric fine code")
    carry = (words >> 8).astype(np.int16)
    rom = np.asarray(certificate(coarse_width)["base_table"], dtype=np.int16)
    coarse = rom[fine.astype(np.int16) + 127] + carry
    limit = 2 ** (coarse_width - 1) - 1
    if np.any(np.abs(coarse) > limit) or np.any(
        (value == 0)[..., None] & ((fine != 0) | (carry != 0))
    ):
        raise ValueError("packed query exceeds its declared range")
    results = {}
    for width, code in ((8, fine), (coarse_width, coarse.astype(np.int8))):
        steps = np.asarray(
            [step_for(float(v), "linear", width) for v in value.ravel()],
            dtype=np.float32,
        ).reshape(value.shape)
        results[width] = (code.reshape(shape), steps)
    return results
