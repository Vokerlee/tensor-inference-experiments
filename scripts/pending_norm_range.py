"""Outward binary32 reference for a pending positive normalization multiplier.

This is a scalar mathematical prototype, not a hardware implementation. Inputs
are the actual rounded centered values, gains and shifts. Statistics generation,
FMA, FTZ, NaNs, infinities and operations outside the finite range are excluded.
"""

from dataclasses import dataclass
from fractions import Fraction


UNIT_ROUNDOFF = Fraction(1, 2**24)
MIN_SUBNORMAL = Fraction(1, 2**149)
MAX_FINITE = (2 - Fraction(1, 2**23)) * 2**127


def power_two(exponent: int) -> Fraction:
    return Fraction(2) ** exponent


def floor_log_two(value: Fraction) -> int:
    if value <= 0:
        raise ValueError("a positive rational is required")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    return exponent - int(value < power_two(exponent))


def binary32(value: Fraction, mode: str = "nearest") -> Fraction:
    """Round an exact rational; reject any exact operation exceeding max finite.

    This conservative overflow domain deliberately rejects some exact values
    whose nearest result would still be finite. Signed zero is range-equivalent.
    """
    if mode not in ("nearest", "down", "up"):
        raise ValueError("unsupported rounding mode")
    value = Fraction(value)
    if abs(value) > MAX_FINITE:
        raise OverflowError("outside the declared finite-operation domain")
    if not value:
        return Fraction(0)
    spacing = power_two(max(-149, floor_log_two(abs(value)) - 23))
    quotient = value / spacing
    low, residual = divmod(quotient.numerator, quotient.denominator)
    if mode == "up":
        increment = residual != 0
    elif mode == "down":
        increment = False
    else:
        twice = 2 * residual
        increment = twice > quotient.denominator or (
            twice == quotient.denominator and low % 2 != 0
        )
    return (low + increment) * spacing


def upward_add(left: Fraction, right: Fraction) -> Fraction:
    return binary32(left + right, "up")


def upward_multiply(left: Fraction, right: Fraction) -> Fraction:
    return binary32(left * right, "up")


def output_value(centered: Fraction, gain: Fraction, shift: Fraction,
                 reciprocal: Fraction) -> Fraction:
    first = binary32(centered * reciprocal)
    second = binary32(first * gain)
    return binary32(second + shift)


def scale_exponent(maximum: Fraction) -> int | None:
    """Containing symmetric INT8 POT step; None denotes the all-zero row.

    Exact exponent-query model. It does not impose a deployed scale-storage
    range; in particular, very small containing POT steps can be below FP32.
    """
    if maximum < 0:
        raise ValueError("a nonnegative maximum is required")
    if maximum == 0:
        return None
    scaled = maximum / 127
    exponent = floor_log_two(scaled)
    return exponent + int(scaled > power_two(exponent))


@dataclass(frozen=True)
class Bin:
    lower: Fraction
    upper: Fraction
    lower_index: int
    upper_index: int
    shift_lower: Fraction
    shift_upper: Fraction


@dataclass(frozen=True)
class Summary:
    groups: dict[int, Bin]
    centered_maximum: Fraction = Fraction(0)
    gain_maximum: Fraction = Fraction(0)
    shift_maximum: Fraction = Fraction(0)


def summarize(centered: tuple[Fraction, ...], gains: tuple[Fraction, ...],
              shifts: tuple[Fraction, ...], bins: int,
              indices: tuple[int, ...] | None = None) -> Summary:
    """Equal-width current-beta groups, without reordering original channels.

    The coefficient scan, mapping and arithmetic are not claimed free. Only
    specified indices are reduced, permitting deterministic summary merges.
    """
    if not centered or not (len(centered) == len(gains) == len(shifts)):
        raise ValueError("nonempty equal-length vectors are required")
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("a positive bin count is required")
    if any(binary32(value) != value for row in (centered, gains, shifts) for value in row):
        raise ValueError("inputs must be representable finite binary32 values")
    low, high = min(shifts), max(shifts)
    result = Summary({})
    for index in range(len(centered)) if indices is None else indices:
        shift = shifts[index]
        group = 0 if low == high else min(bins - 1, int((shift - low) * bins / (high - low)))
        q = centered[index] * gains[index]
        q_low, q_high = binary32(q, "down"), binary32(q, "up")
        item = Bin(q_low, q_high, index, index, shift, shift)
        result = merge(result, Summary({group: item}, abs(centered[index]),
                                       abs(gains[index]), abs(shift)))
    return result


def merge(left: Summary, right: Summary) -> Summary:
    """Merge partitions using the same full-coefficient bin mapping."""
    result = dict(left.groups)
    for key, item in right.groups.items():
        if key not in result:
            result[key] = item
            continue
        previous = result[key]
        lower = min((previous.lower, previous.lower_index), (item.lower, item.lower_index))
        upper = max((previous.upper, -previous.upper_index), (item.upper, -item.upper_index))
        result[key] = Bin(lower[0], upper[0], lower[1], -upper[1],
                          min(previous.shift_lower, item.shift_lower),
                          max(previous.shift_upper, item.shift_upper))
    return Summary(result, max(left.centered_maximum, right.centered_maximum),
                   max(left.gain_maximum, right.gain_maximum),
                   max(left.shift_maximum, right.shift_maximum))


def enclosure(summary: Summary, centered: tuple[Fraction, ...],
              gains: tuple[Fraction, ...], shifts: tuple[Fraction, ...],
              reciprocal: Fraction) -> dict:
    """Enclose the original three-rounded-operation maximum, after r arrives.

    All computed upper endpoints and the rounding-error budget use outward
    binary32 operations. Exact Fraction storage denotes their bit-exact value.
    """
    if not summary.groups or reciprocal <= 0 or binary32(reciprocal) != reciprocal:
        raise ValueError("nonempty summary and positive binary32 r required")
    q_maximum = max(max(abs(item.lower), abs(item.upper)) for item in summary.groups.values())
    gain_maximum = summary.gain_maximum
    shift_maximum = summary.shift_maximum
    # Check every intermediate's domain without computing a second full output.
    upward_multiply(summary.centered_maximum, reciprocal)
    product = upward_multiply(q_maximum, reciprocal)
    first_error = upward_add(upward_multiply(UNIT_ROUNDOFF, product),
                             upward_multiply(gain_maximum, MIN_SUBNORMAL))
    second_error = upward_add(
        upward_add(first_error, upward_multiply(UNIT_ROUNDOFF,
                                               upward_add(product, first_error))),
        MIN_SUBNORMAL,
    )
    addition_size = upward_add(upward_add(product, shift_maximum), second_error)
    error = upward_add(upward_add(second_error, upward_multiply(UNIT_ROUNDOFF, addition_size)),
                       MIN_SUBNORMAL)
    lower = upper_real = Fraction(0)
    witnesses = set()
    for item in summary.groups.values():
        low = binary32(binary32(reciprocal * item.lower, "down") + item.shift_lower, "down")
        high = upward_add(upward_multiply(reciprocal, item.upper), item.shift_upper)
        upper_real = max(upper_real, abs(low), abs(high))
        witnesses.update((item.lower_index, item.upper_index))
    for index in witnesses:
        lower = max(lower, abs(output_value(centered[index], gains[index], shifts[index], reciprocal)))
    upper = upward_add(upper_real, error)
    return dict(lower=lower, upper=upper, error=error,
                lower_scale=scale_exponent(lower), upper_scale=scale_exponent(upper),
                admitted=scale_exponent(lower) == scale_exponent(upper),
                witnesses=len(witnesses), nonempty_bins=len(summary.groups))


def logical_costs(width: int, bins: int) -> dict:
    """Conditional ledger, no cycle/energy model or synthesized storage layout.

    Row data are FP32 centered values for this operator. Shared gains, shifts,
    coefficient extrema and mapping require additional state, not included in
    the per-row 16H endpoint/index bytes. Raw-BF16 replay is a separate schedule.
    """
    if width < 1 or bins < 1 or bins > width:
        raise ValueError("1 <= bins <= width is required")
    return dict(
        width=width, bins=bins,
        per_row_endpoint_index_bytes=16 * bins,
        per_row_centered_maximum_bytes=4,
        shared_gain_shift_maximum_bytes=8,
        coefficient_extrema_bytes=8 * bins,
        centered_row_retention_bytes=4 * width,
        per_value_directed_products=2 * width,
        per_value_minmax_index_updates=2 * width,
        witness_values_upper=min(width, 2 * bins),
        witness_original_fp32_operations_upper=3 * min(width, 2 * bins),
        baseline_local_y_write_read_bytes=8 * width,
        baseline_recompute_extra_centered_read_bytes=4 * width,
        baseline_recompute_extra_fp32_operations=3 * width,
        register_retained_control_avoidable_replay_bytes=0,
        guaranteed_hbm_bytes_saved=0,
        baseline_extra_peak_full_rows_required=0,
        unpriced=("routing, bin setup and map, coefficient traffic, directed-rounding implementation, "
                  "O(H) bound arithmetic, witness traffic, fallback and scheduling"),
    )
