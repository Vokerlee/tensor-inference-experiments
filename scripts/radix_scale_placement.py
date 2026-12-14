"""Exact power-of-two placement for the declared segmented FP8 return model.

Intervals describe nonzero integer-code domains, not arbitrary real tensors.
Static weight preparation and current-input encoding remain separate costs.
"""

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

from segmented_radix_returns import (
    NATIVE_K, NATIVE_N, PreparedFrame, encode_values, exact_codebook,
    prepare_weights, subnormals_present,
)


@dataclass(frozen=True)
class ShiftInterval:
    lower: int
    upper: int

    def contains(self, shift: int) -> bool:
        return self.lower <= shift <= self.upper


@dataclass(frozen=True)
class ScalePlacement:
    format_name: str
    ftz: bool
    base_bits: int
    source_intervals: tuple[ShiftInterval | None, ...]
    weight_intervals: tuple[ShiftInterval | None, ...]
    offset_interval: ShiftInterval | None
    common_shift: int | None
    lhs_shifts: tuple[int, ...]
    rhs_shifts: tuple[int, ...]
    refusal: str | None

    @property
    def feasible(self) -> bool:
        return self.refusal is None


@dataclass(frozen=True)
class ShiftedPreparedFrame(PreparedFrame):
    common_shift: int = 0

    @property
    def total_shift(self) -> int:
        return (len(self.lengths) - 1) * self.base_bits + self.common_shift


def exact_shift_interval(values: Iterable[int], format_name: str, *, ftz: bool) -> ShiftInterval | None:
    """All integer shifts u for which every value times 2**(-u) stays exact."""
    significant_bits, minimum_grid, minimum_normal, maximum = {
        "e4m3fn": (4, -9, -6, 448),
        "e5m2": (3, -16, -14, 57344),
    }[format_name]
    magnitudes = set()
    for value in values:
        if type(value) is not int:
            raise ValueError("An integer-code domain is required")
        if value:
            magnitudes.add(abs(value))
    if not magnitudes:
        raise ValueError("All-zero domains need no scaling; remove that known-zero job")
    least_trailing = None
    for value in magnitudes:
        trailing = (value & -value).bit_length() - 1
        if (value >> trailing).bit_length() > significant_bits:
            return None
        least_trailing = trailing if least_trailing is None else min(least_trailing, trailing)
    largest, smallest = max(magnitudes), min(magnitudes)
    lower = largest.bit_length() - maximum.bit_length()
    fits = largest <= maximum << lower if lower >= 0 else largest << -lower <= maximum
    if not fits:
        lower += 1
    upper = least_trailing - minimum_grid
    if ftz:
        upper = min(upper, smallest.bit_length() - 1 - minimum_normal)
    return ShiftInterval(lower, upper) if lower <= upper else None


def place_scales(source_domains: Sequence[Iterable[int]], weight_domains: Sequence[Iterable[int]], *,
                 format_name: str, base_bits: int, ftz: bool,
                 cached_rhs_shifts: Sequence[int] | None = None) -> ScalePlacement:
    """Solve the exact common-offset interval, optionally preserving a cached RHS."""
    if len(source_domains) != len(weight_domains) or len(source_domains) < 2 or base_bits < 2:
        raise ValueError("Mismatched jobs or invalid radix")
    sources = tuple(exact_shift_interval(values, format_name, ftz=ftz) for values in source_domains)
    weights = tuple(exact_shift_interval(values, format_name, ftz=ftz) for values in weight_domains)
    prefix = dict(format_name=format_name, ftz=ftz, base_bits=base_bits,
                  source_intervals=sources, weight_intervals=weights)
    def refused(reason, interval=None):
        return ScalePlacement(**prefix, offset_interval=interval, common_shift=None,
                              lhs_shifts=(), rhs_shifts=(), refusal=reason)
    if any(interval is None for interval in sources):
        return refused("source_domain_has_no_exact_shift")
    if any(interval is None for interval in weights):
        return refused("weight_domain_has_no_exact_shift")
    if cached_rhs_shifts is not None and len(cached_rhs_shifts) != len(sources):
        raise ValueError("Cached RHS metadata must cover every job")
    total = (len(sources) - 1) * base_bits
    lower_bounds, upper_bounds = [], []
    for index, (source, weight) in enumerate(zip(sources, weights)):
        position = total - index * base_bits
        if cached_rhs_shifts is None:
            lower_bounds.append(source.lower + weight.lower - position)
            upper_bounds.append(source.upper + weight.upper - position)
        else:
            shift = cached_rhs_shifts[index]
            if not weight.contains(shift):
                return refused("cached_rhs_shift_is_not_legal")
            lower_bounds.append(source.lower + shift - position)
            upper_bounds.append(source.upper + shift - position)
    lower, upper = max(lower_bounds), min(upper_bounds)
    if lower > upper:
        return refused("empty_common_offset")
    interval = ShiftInterval(lower, upper)
    common = min(max(0, lower), upper)
    left, right = [], []
    for index, (source, weight) in enumerate(zip(sources, weights)):
        position = total - index * base_bits + common
        shift = max(source.lower, position - weight.upper) if cached_rhs_shifts is None else position - cached_rhs_shifts[index]
        left.append(shift)
        right.append(position - shift)
    return ScalePlacement(**prefix, offset_interval=interval, common_shift=common,
                          lhs_shifts=tuple(left), rhs_shifts=tuple(right), refusal=None)


def normal_int4_placement(jobs: int, base_bits: int, format_name: str) -> ScalePlacement:
    """A fixed all-normal placement for numerical codes [-7,7] and span <=24."""
    if jobs < 2 or base_bits < 2 or (jobs - 1) * base_bits > 24:
        raise ValueError("The stated normal-INT4 construction does not cover this layout")
    domain = range(-7, 8)
    interval = exact_shift_interval(domain, format_name, ftz=True)
    positions = [(jobs - 1 - index) * base_bits - 12 for index in range(jobs)]
    left = tuple(position // 2 for position in positions)
    right = tuple(position - shift for position, shift in zip(positions, left))
    return ScalePlacement(format_name, True, base_bits, (interval,) * jobs, (interval,) * jobs,
                          ShiftInterval(-12, -12), -12, left, right, None)


def prepare_shifted_weights(weights, placement: ScalePlacement) -> ShiftedPreparedFrame:
    """Compile a chosen layout; reference metadata collection is static O(K*N)."""
    if not placement.feasible or len(weights) != len(placement.lhs_shifts):
        raise ValueError("A feasible complete placement is required")
    # Reuse the legacy validator/norm descriptors. Its temporary anchored words
    # are not issued. This reference compiler pays a second static encoding pass.
    legacy = prepare_weights(weights, format_name=placement.format_name,
                             base_bits=placement.base_bits, ftz=placement.ftz)
    total = (len(weights) - 1) * placement.base_bits + placement.common_shift
    if any(left + right != total - index * placement.base_bits for index, (left, right)
           in enumerate(zip(placement.lhs_shifts, placement.rhs_shifts))):
        raise ValueError("Placement does not encode the declared result digits")
    segments, refusals = [], []
    book = exact_codebook(placement.format_name)
    for index, matrix in enumerate(weights):
        segment = encode_values((value for row in matrix for value in row), placement.rhs_shifts[index], book)
        if segment is None:
            refusals.append(f"rhs_unrepresentable:{index}")
        else:
            segments.append(segment)
            if placement.ftz and subnormals_present(segment, placement.format_name):
                refusals.append(f"rhs_flushed:{index}")
    frame = b"".join(segments) + bytes((NATIVE_K - sum(legacy.lengths)) * NATIVE_N) if len(segments) == len(weights) else None
    fields = asdict(legacy)
    fields.update(lhs_shifts=placement.lhs_shifts, rhs_shifts=placement.rhs_shifts,
                  rhs_words=frame, static_refusals=tuple(refusals))
    return ShiftedPreparedFrame(**fields, common_shift=placement.common_shift)
