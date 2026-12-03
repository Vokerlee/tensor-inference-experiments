"""Independent NumPy checks of recorded FP32 RMS producer lower budgets.

The full-generator auditor inherits the actual mean/domain observation and its
source binding. This module checks the reported arithmetic and decisions; it
cannot certify those inherited observations without the original source rows.
"""

from fractions import Fraction

import numpy as np


FORWARD_SHA256 = "fa91ca74b4badaaf916ec4892e2b6ad90b4b904c7b570dba8ed99fd0ec69439b"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_squared_norm(row):
    """Exact rational norm of a finite BF16 row widened to FP32.

    This independent audit reference preserves subnormals and both zero signs.
    It is intentionally not a deployed producer or an FP64 sum approximation.
    """
    row = np.asarray(row)
    require(
        row.dtype == np.float32 and row.ndim == 1 and len(row) > 0,
        "nonempty FP32 row required for the exact BF16 reference",
    )
    bits = row.view(np.uint32)
    require(np.all((bits & 0xFFFF) == 0), "row is not widened BF16")
    exponent = ((bits >> 23) & 255).astype(np.int64)
    require(np.all(exponent < 255), "finite BF16 row required")
    mantissa = ((bits >> 16) & 127).astype(np.int64)
    terms = []
    for e, m in zip(exponent, mantissa, strict=True):
        if e:
            m += 128
            e = int(e) - 134
        else:
            e = -133
        if m:
            terms.append((int(m) ** 2, 2 * e))
    if not terms:
        return Fraction(0)
    minimum = min(e for _, e in terms)
    numerator = sum(m << (e - minimum) for m, e in terms)
    return (
        Fraction(numerator, 1 << (-minimum))
        if minimum < 0
        else Fraction(numerator << minimum)
    )


def coefficient(width):
    require(
        isinstance(width, int)
        and not isinstance(width, bool)
        and width > 0
        and width & (width - 1) == 0
        and width + 2 < 2**24,
        "supported power-of-two RMS width required",
    )
    rational = Fraction(width * ((1 << 24) - width - 2), 1 << 24)
    value = np.nextafter(np.float32(float(rational)), np.float32(0))
    require(
        0 < Fraction(float(value)) < rational, "RMS coefficient not strictly downward"
    )
    return value


def lower_from_mean(mean, valid, width):
    mean = np.asarray(mean)
    valid = np.asarray(valid)
    require(
        mean.dtype == np.float32
        and valid.dtype == np.bool_
        and mean.shape == valid.shape,
        "FP32 RMS means and boolean row flags required",
    )
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.multiply(mean, coefficient(width), dtype=np.float32)
        downward = np.nextafter(scaled, np.float32(0))
    require(
        np.all(~valid | (np.isfinite(mean) & (mean >= 0) & np.isfinite(scaled))),
        "invalid RMS mean/domain reported as valid",
    )
    return np.where(valid, downward, np.float32(0))


def recorded_budget(entry, tensors, rows, width):
    require(
        all(name in tensors for name in ("rms_mean", "rms_lower", "rms_valid")),
        "missing RMS producer arrays",
    )
    mean, lower, valid = (
        tensors[name] for name in ("rms_mean", "rms_lower", "rms_valid")
    )
    require(
        mean.shape == lower.shape == valid.shape == (rows,),
        "RMS producer row mapping differs",
    )
    require(
        lower.dtype == np.float32 and np.isfinite(lower).all() and (lower >= 0).all(),
        "invalid producer lower budget",
    )
    expected = lower_from_mean(mean, valid, width)
    require(expected.tobytes() == lower.tobytes(), "RMS lower arithmetic differs")
    require(
        entry.get("producer_forward_sha256") == FORWARD_SHA256,
        "unknown RMS producer fingerprint",
    )
    require(
        entry.get("producer_source_version_checked") is True,
        "producer source version not checked",
    )
    require(
        entry.get("producer_source_shape") == entry["output_shape"],
        "RMS source shape differs from receiving residual",
    )
    return lower, valid


def verify_native_row_domain(source, mean, valid, width):
    """Stronger local audit when the original BF16-representable rows are saved."""
    source = np.asarray(source)
    require(
        source.dtype == np.float32 and source.shape == (len(mean), width),
        "native FP32-widened BF16 row shape differs",
    )
    require(
        np.all((source.view(np.uint32) & 0xFFFF) == 0),
        "native source is not exact widened BF16",
    )
    squares = source.astype(np.float64) ** 2
    threshold = width * np.finfo(np.float32).tiny
    domain = np.all(
        np.isfinite(squares)
        & ((source == 0) | (squares >= threshold))
        & (squares <= np.finfo(np.float32).max),
        axis=1,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.multiply(mean, coefficient(width), dtype=np.float32)
    expected = domain & np.isfinite(mean) & (mean >= 0) & np.isfinite(scaled)
    require(
        np.array_equal(expected, valid),
        "saved RMS domain flags differ from native rows",
    )
    exact = squares.sum(axis=1)
    gamma = (width + 2) / ((1 << 24) - width - 2)
    require(
        np.all(
            np.abs(mean[valid].astype(np.float64) * width - exact[valid])
            <= gamma * exact[valid]
        ),
        "observed mean outside stated normal-reduction error model",
    )
    lower = lower_from_mean(mean, valid, width)
    require(
        np.all(lower[valid].astype(np.float64) <= exact[valid]),
        "RMS lower exceeds the native squared norm",
    )
    return exact
