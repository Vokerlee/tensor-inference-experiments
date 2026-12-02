"""Independent NumPy checks for saved paired-error observer arithmetic.

No candidate preparation, codec or prediction implementation is imported.
Reduction comparisons allow different summation orders through the standard
gamma_n forward-error bound, rather than a fixed relative tolerance. These
checks validate a surrogate's evaluation, not its accuracy as an error model.
"""

import numpy as np


def finite(values, shape, dtype, name):
    values = np.asarray(values)
    if values.shape != shape or values.dtype != np.dtype(dtype):
        raise ValueError(f"{name}: array geometry or dtype changed")
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: nonfinite evidence")
    return values


def identical(actual, expected, name):
    if (
        actual.shape != expected.shape
        or actual.dtype != expected.dtype
        or actual.tobytes() != expected.tobytes()
    ):
        raise ValueError(f"{name}: exact representation differs")


def gamma(count, dtype):
    unit = np.finfo(dtype).eps / 2
    if count * unit >= 1:
        raise ValueError("reduction exceeds the forward-error bound's domain")
    return count * unit / (1 - count * unit)


def bounded(actual, expected, magnitude, count, dtype, name):
    """Allow rounding in both recorded and independent reductions.

    magnitude bounds the absolute term sum; count includes the elementwise
    operations and reduction path. An additive subnormal allowance covers
    gradual underflow. Overflow and nonfinite comparisons are rejected.
    """
    actual, expected, magnitude = (
        np.asarray(value, dtype=np.float64) for value in (actual, expected, magnitude)
    )
    if actual.shape != expected.shape or magnitude.shape != expected.shape:
        raise ValueError(f"{name}: comparison geometry differs")
    if any(not np.isfinite(v).all() for v in (actual, expected, magnitude)):
        raise ValueError(f"{name}: nonfinite reduction")
    if (magnitude < 0).any():
        raise ValueError(f"{name}: negative absolute-term bound")
    allowance = 2 * gamma(count, dtype) * magnitude
    allowance += 2 * count * float(np.nextafter(dtype(0), dtype(1)))
    difference = np.abs(actual - expected)
    if (difference > allowance).any():
        index = tuple(np.argwhere(difference > allowance)[0])
        raise ValueError(
            f"{name}: reduction differs at {index}: "
            f"error={difference[index]}, allowance={allowance[index]}"
        )
    return float(
        np.max(
            np.divide(
                difference,
                allowance,
                out=np.zeros_like(difference),
                where=allowance > 0,
            ),
            initial=0,
        )
    )


def encode_source(source):
    """Independently apply upward-rounded linear FP32 scales and INT8 codes."""
    planes, rows, channels = source.shape
    padded = np.pad(source, ((0, 0), (0, 0), (0, (-channels) % 256)))
    groups = padded.reshape(planes, rows, -1, 256)
    maximum = np.max(np.abs(groups), axis=-1).astype(np.float64)
    ideal = np.where(maximum > 0, maximum / 127, 1)
    scale = ideal.astype(np.float32)
    scale = np.where(
        scale.astype(np.float64) < ideal,
        np.nextafter(scale, np.float32(np.inf)),
        scale,
    )
    if (
        not np.isfinite(scale).all()
        or (scale < np.finfo(np.float32).tiny).any()
        or (scale.astype(np.float64) * 127 < maximum).any()
    ):
        raise ValueError("source scale violates normal containment")
    codes = np.clip(np.rint(groups / scale[..., None]), -127, 127).astype(np.int8)
    return codes, scale


def encode_factors(fields, format):
    """Independent integer containers for the documented compact formats."""
    if format not in ("pot", "dyadic3") or not np.isfinite(fields).all():
        raise ValueError("finite factors and known compact format required")
    values = fields.astype(np.float64)
    maximum = np.max(np.abs(values), axis=1)
    fraction, exponent = np.frexp(maximum)
    header = np.where(maximum > 0, exponent - (fraction == 0.5), 0).astype(np.int16)
    normalized = np.ldexp(values, -header.astype(np.int32)[:, None])
    fraction, exponent = np.frexp(np.abs(normalized))
    active = np.abs(normalized) >= 2.0**-126
    if format == "pot":
        power = np.clip(exponent - (fraction <= 0.75), -126, 0)
        codes = np.where(active, np.sign(normalized) * (1 - power), 0).astype(np.int8)
    else:
        mantissa = np.rint(fraction * 16).astype(np.int32)
        carry = mantissa == 16
        mantissa = np.where(carry, 8, mantissa)
        power = np.clip(exponent - 1 + carry, -126, 0)
        word = (
            ((normalized < 0).astype(np.int32) << 10)
            | ((1 - power) << 3)
            | (mantissa - 8)
        )
        codes = np.where(active, word, 0).astype(np.int16)
    return codes, header


def decode_factors(codes, header, format):
    if (
        codes.ndim != 3
        or min(codes.shape) < 1
        or header.shape != (codes.shape[0], codes.shape[-1])
        or header.dtype != np.int16
    ):
        raise ValueError("invalid packed metadata geometry")
    if format == "pot":
        if codes.dtype != np.int8 or (codes == -128).any():
            raise ValueError("invalid POT code")
        word = codes.astype(np.int32)
        tag = np.abs(word)
        mantissa = np.ones_like(word, dtype=np.float64)
        sign = np.where(word < 0, -1, 1)
    elif format == "dyadic3":
        if codes.dtype != np.int16 or (codes < 0).any() or (codes > 2047).any():
            raise ValueError("invalid dyadic word")
        word = codes.astype(np.int32)
        tag = (word >> 3) & 127
        if ((tag == 0) & (word != 0)).any():
            raise ValueError("noncanonical zero dyadic word")
        mantissa = 1 + (word & 7) / 8
        sign = np.where(word & 1024, -1, 1)
    else:
        raise ValueError("unknown compact format")
    exponent = header.astype(np.int32)[:, None] + 1 - tag
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.where(tag != 0, sign * np.ldexp(mantissa, exponent), 0).astype(
            np.float32
        )
    if not np.isfinite(result).all():
        raise ValueError("packed metadata overflows FP32")
    return result






def audit_prediction(
    source, codes, scales, arrays, rank, format, inverse, regions, subtiles
):
    """Check every stored state and count from recorded, separately bound factors."""
    dtype = np.float64 if format == "fp64" else np.float32
    planes, rows, channels = source.shape
    shapes = {
        "factor_delta": (planes, channels, rank),
        "factor_source": (planes, channels, rank),
        "residual_factor": (planes, channels, 3),
        "projection_states": (planes, rows, rank),
        "residual_energy": (planes, rows),
        "plane_energy": (planes, rows),
        "region_estimate": (regions,),
    }
    for key, shape in shapes.items():
        finite(arrays[key], shape, dtype, key)
    reconstructed = (codes.astype(dtype) * scales.astype(dtype)[..., None]).reshape(
        planes, rows, -1
    )[..., :channels]
    x = source.astype(dtype)
    delta = reconstructed - x
    coefficients = arrays["residual_factor"]
    first = delta * coefficients[:, None, :, 0] + x * coefficients[:, None, :, 1]
    second = x * coefficients[:, None, :, 2]
    terms = first * first + second * second
    residual = np.sum(terms.astype(np.float64), axis=-1)
    checks = {
        "residual": bounded(
            arrays["residual_energy"],
            residual,
            residual,
            channels + 1,
            dtype,
            "residual energy",
        )
    }
    for column in range(rank):
        left = delta.astype(np.float64) * arrays["factor_delta"][:, None, :, column]
        right = x.astype(np.float64) * arrays["factor_source"][:, None, :, column]
        estimate = np.sum(left + right, axis=-1)
        magnitude = np.sum(np.abs(left) + np.abs(right), axis=-1)
        checks[f"projection{column}"] = bounded(
            arrays["projection_states"][..., column],
            estimate,
            magnitude,
            channels + 3,
            dtype,
            "projected state",
        )
    states = arrays["projection_states"].astype(np.float64)
    energy = arrays["residual_energy"].astype(np.float64) + np.sum(
        states * states, axis=-1
    )
    checks["plane"] = bounded(
        arrays["plane_energy"], energy, energy, rank + 3, dtype, "plane energy"
    )
    if any(
        (arrays[key] < 0).any()
        for key in ("residual_energy", "plane_energy", "region_estimate")
    ):
        raise ValueError("negative sum-of-squares estimate")
    weighted = (
        arrays["plane_energy"].astype(np.float64) * inverse.astype(dtype)[:, None]
    )
    common = np.sum(weighted, axis=0).reshape(subtiles, regions).sum(axis=0)
    checks["region"] = bounded(
        arrays["region_estimate"],
        common,
        common,
        planes + subtiles + 3,
        dtype,
        "region estimate",
    )
    cells = planes * rows * channels
    runtime_bytes = planes * channels * (2 * rank + 3) * np.dtype(dtype).itemsize
    work = {
        "scalar_multiplications": (5 + 2 * rank) * cells + rank * planes * rows,
        "scalar_additions": (3 + 2 * rank) * cells - planes * rows,
        "runtime_metadata_unique_bytes": runtime_bytes,
        "runtime_metadata_logical_coefficient_uses": (3 + 2 * rank) * cells,
        "projected_state_values": planes * rows * rank,
        "prepared_basis_runtime_uses": 0,
    }
    return work, checks
