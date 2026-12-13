"""Sufficient complete data/control certificates at one declared boundary.

These gates match the specified reference's finite output, not a real GEMM.
They assume a valid candidate-centred error enclosure and matching entry
state. No statistical error estimate or hidden future raw-value consumer is
made sound by this module. Integer modes are proposed encodings only.
"""

import numpy as np

from bf16_observation_contract import outward32


ZERO_HEADER = -32768


def bf16(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("finite BF16 conversion input required")
    words = np.ascontiguousarray(values).view(np.uint32)
    result = ((words + np.uint32(0x7FFF) + ((words >> 16) & 1))
              & np.uint32(0xFFFF0000)).view(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("BF16 conversion overflow outside declared boundary")
    # This boundary has numeric zero semantics; consumers inspecting zero
    # signs are explicitly outside its contract.
    return np.where(result == 0, np.float32(0), result).reshape(values.shape)


def pot_headers(maximum, bits):
    maximum = np.asarray(maximum, dtype=np.float32)
    if bits not in (4, 8) or not np.isfinite(maximum).all() or (maximum < 0).any():
        raise ValueError("finite nonnegative maximum and INT4/8 menu required")
    _, exponent = np.frexp(maximum)
    exponent = exponent.astype(np.int16) - (bits - 1)
    limit = (1 << (bits - 1)) - 1
    threshold = np.ldexp(np.full(maximum.shape, float(limit)), exponent)
    exponent += (maximum.astype(np.float64) > threshold).astype(np.int16)
    return np.where(maximum == 0, np.int16(ZERO_HEADER), exponent)


def codes_at(values, exponents, bits):
    if bits not in (4, 8):
        raise ValueError("INT4/8 menu required")
    values = np.asarray(values, dtype=np.float32)
    exponents = np.asarray(exponents, dtype=np.int16)
    if (values.ndim != 2 or exponents.shape != values.shape[:1]
            or not np.isfinite(values).all()):
        raise ValueError("finite rows and one step header per row required")
    if np.any((exponents == ZERO_HEADER) & np.any(values != 0, axis=1)):
        raise ValueError("zero header requires an entirely zero row")
    effective = np.where(exponents == ZERO_HEADER, np.int16(0), exponents)
    scaled = np.ldexp(values.astype(np.float64), -effective[:, None])
    limit = (1 << (bits - 1)) - 1
    return np.clip(np.rint(scaled), -limit, limit).astype(np.int16)


def encode(values, bits):
    values = np.asarray(values)
    if (values.dtype != np.float32 or values.ndim != 2 or min(values.shape) < 1
            or not np.isfinite(values).all() or np.any(values.view(np.uint32) & 0xFFFF)):
        raise ValueError("finite nonempty BF16 rows required")
    exponents = pot_headers(np.abs(values).max(axis=1), bits)
    codes = codes_at(values, exponents, bits)
    effective = np.where(exponents == ZERO_HEADER, np.int16(0), exponents)
    with np.errstate(over="ignore"):
        reconstructed = np.ldexp(codes.astype(np.float64), effective[:, None]).astype(np.float32)
    if (not np.isfinite(reconstructed).all()
            or np.any(reconstructed.view(np.uint32) & 0xFFFF)):
        raise ValueError("reconstruction outside finite BF16 contract")
    return codes, exponents, reconstructed


def observer_update(maximum, *, state=1.0, mode=0, lower=0.5, upper=2.0):
    """One fixed native EMA/hysteresis update, including complete stored state."""
    maximum = np.asarray(maximum, dtype=np.float32)
    state = np.float32(state)
    if (not np.isfinite(maximum).all() or (maximum < 0).any()
            or not np.isfinite(state) or state < 0 or mode not in (0, 1)
            or bf16(state) != state or not np.isfinite([lower, upper]).all()
            or not lower < upper):
        raise ValueError("finite nonnegative BF16 state and valid hysteresis required")
    previous_half = np.multiply(state, np.float32(0.5), dtype=np.float32)
    observed_half = np.multiply(maximum, np.float32(0.5), dtype=np.float32)
    updated = bf16(np.add(previous_half, observed_half, dtype=np.float32))
    next_mode = np.where(updated >= upper, 1, np.where(updated <= lower, 0, mode)).astype(np.uint8)
    return updated, next_mode


def encoding_enclosure(candidate, error, bits):
    """Return data/max enclosures without evaluating a controller fixture."""
    if (candidate.dtype != np.float32 or error.dtype != np.float32
            or candidate.ndim != 2 or candidate.shape[1] != 128
            or candidate.shape[0] < 1 or error.shape != candidate.shape
            or not np.isfinite(candidate).all() or not np.isfinite(error).all()
            or (error < 0).any()):
        raise ValueError("finite FP32 N128 candidate and nonnegative same-shape error required")
    centre, radius = candidate.astype(np.float64), error.astype(np.float64)
    low = outward32(np.nextafter(centre - radius, -np.inf), upper=False)
    high = outward32(np.nextafter(centre + radius, np.inf), upper=True)
    low_bf16, high_bf16 = bf16(low), bf16(high)
    minimum_abs = np.where((low_bf16 <= 0) & (high_bf16 >= 0), 0,
                           np.minimum(np.abs(low_bf16), np.abs(high_bf16)))
    maximum_abs = np.maximum(np.abs(low_bf16), np.abs(high_bf16))
    a_low, a_high = minimum_abs.max(axis=1), maximum_abs.max(axis=1)
    header_low, header_high = pot_headers(a_low, bits), pot_headers(a_high, bits)
    # Upper-header coding is retained even on rejected rows for inspection.
    # The zero upper-header implies both endpoint rows are entirely zero.
    code_low = codes_at(low_bf16, header_high, bits)
    code_high = codes_at(high_bf16, header_high, bits)
    header_ok = header_low == header_high
    data_ok = header_ok & np.all(code_low == code_high, axis=1)
    return dict(lower=low, upper=high, bf16_lower=low_bf16, bf16_upper=high_bf16,
                amax_lower=a_low, amax_upper=a_high, header_lower=header_low,
                header_upper=header_high, code_lower=code_low, code_upper=code_high,
                raw_box=np.all(low_bf16 == high_bf16, axis=1),
                exact_max=a_low == a_high, header=header_ok, data=data_ok)


def certify(candidate, error, bits):
    """Keep the original complete-data/fixed-controller interface."""
    data = encoding_enclosure(candidate, error, bits)
    state_low, mode_low = observer_update(data["amax_lower"])
    state_high, mode_high = observer_update(data["amax_upper"])
    update_ok = (state_low == state_high) & (mode_low == mode_high)
    return dict(lower=data["lower"], upper=data["upper"],
                bf16_lower=data["bf16_lower"], bf16_upper=data["bf16_upper"],
                amax_lower=data["amax_lower"], amax_upper=data["amax_upper"],
                header_lower=data["header_lower"], header_upper=data["header_upper"],
                code_lower=data["code_lower"], code_upper=data["code_upper"],
                state_lower=state_low, state_upper=state_high,
                mode_lower=mode_low, mode_upper=mode_high,
                raw_box=data["raw_box"], exact_max=data["exact_max"], complete_update=update_ok,
                mode_only=mode_low == mode_high, header=data["header"],
                data=data["data"], joint=data["data"] & update_ok)
