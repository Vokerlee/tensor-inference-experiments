"""Exact reference summaries for covered FP8 source-error admission queries.

This rational prototype describes decoded values, not target accumulator or
scale-generation arithmetic. It retains no source payload. A REFINE verdict
requires an explicit, paid provider of the source or additional metadata.
"""

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction


class Verdict(str, Enum):
    ACCEPT = "accept"
    REFUSE = "refuse"
    REFINE = "refine"
    UNCOVERED = "uncovered"


@dataclass(frozen=True)
class _Format:
    precision: int
    minimum_subnormal_exponent: int
    maximum: int


_FORMATS = {
    "E4M3FN": _Format(4, -9, 448),
    "E5M2": _Format(3, -16, 57344),
}


@dataclass(frozen=True)
class Work:
    decoded_source_words: int
    intrinsic_projections: int
    precision_roundings: int
    source_squares: int
    residual_squares: int
    scaled_codebook_casts: int = 0


@dataclass(frozen=True)
class Record:
    precision: int
    count: int
    maximum: Fraction
    source_energy: Fraction
    intrinsic_error: Fraction
    work: Work


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    scale_exponent: int
    tolerance: Fraction
    lower_error: Fraction
    upper_error: Fraction | None
    budget: Fraction


def _power_of_two(exponent: int) -> Fraction:
    if exponent >= 0:
        return Fraction(1 << exponent)
    return Fraction(1, 1 << -exponent)


def _decode_bf16(word: int) -> tuple[Fraction, int, int]:
    """Return magnitude, integer significand and its binary exponent."""
    if type(word) is not int or not 0 <= word <= 0xFFFF:
        raise ValueError("a BF16 word must be an integer in [0, 65535]")
    exponent = (word >> 7) & 0xFF
    significand = word & 0x7F
    if exponent == 0xFF:
        raise ValueError("nonfinite BF16 words are outside the source contract")
    if exponent:
        significand += 128
        binary_exponent = exponent - 134
    else:
        binary_exponent = -133
    magnitude = significand * _power_of_two(binary_exponent)
    return magnitude, significand, binary_exponent


def _intrinsic_loss(significand: int, exponent: int, precision: int) -> tuple[Fraction, bool]:
    discarded = significand.bit_length() - precision
    if discarded <= 0:
        return Fraction(0), False
    quotient, remainder = divmod(significand, 1 << discarded)
    half = 1 << (discarded - 1)
    if remainder > half or (remainder == half and quotient & 1):
        quotient += 1
    reconstructed = quotient << discarded
    error = abs(significand - reconstructed) * _power_of_two(exponent)
    return error, True


def _ceiling_log_two(value: Fraction) -> int:
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value > _power_of_two(exponent):
        exponent += 1
    return exponent


class SourceSummary:
    """Four exact quantities and a separate ledger of performed source work.

    Observe validates one word before changing state. Merge returns a new
    summary. Exact Fraction widths grow with source range and multiplicity;
    no constant-width or cheap hardware-register implementation is implied.
    """

    def __init__(self, precision: int) -> None:
        if type(precision) is not int or precision not in (3, 4):
            raise ValueError("the prototype supports precision three or four")
        self._precision = precision
        self._count = 0
        self._maximum = Fraction(0)
        self._energy = Fraction(0)
        self._intrinsic_error = Fraction(0)
        self._nonzero = 0
        self._roundings = 0

    def observe(self, word: int) -> None:
        magnitude, significand, exponent = _decode_bf16(word)
        if significand:
            loss, rounded = _intrinsic_loss(significand, exponent, self._precision)
            energy = self._energy + magnitude * magnitude
            intrinsic_error = self._intrinsic_error + loss * loss
        else:
            rounded = False
            energy = self._energy
            intrinsic_error = self._intrinsic_error
        self._count += 1
        self._maximum = max(self._maximum, magnitude)
        self._energy = energy
        self._intrinsic_error = intrinsic_error
        self._nonzero += bool(significand)
        self._roundings += rounded

    def record(self) -> Record:
        return Record(
            self._precision,
            self._count,
            self._maximum,
            self._energy,
            self._intrinsic_error,
            Work(self._count, self._nonzero, self._roundings, self._nonzero, self._nonzero),
        )

    def merge(self, other: "SourceSummary") -> "SourceSummary":
        if not isinstance(other, SourceSummary) or self._precision != other._precision:
            raise ValueError("merge requires summaries of the same precision")
        result = SourceSummary(self._precision)
        result._count = self._count + other._count
        result._maximum = max(self._maximum, other._maximum)
        result._energy = self._energy + other._energy
        result._intrinsic_error = self._intrinsic_error + other._intrinsic_error
        result._nonzero = self._nonzero + other._nonzero
        result._roundings = self._roundings + other._roundings
        return result

    def _format(self, name: str) -> _Format:
        if type(name) is not str or name not in _FORMATS:
            raise ValueError("unsupported FP8 format")
        result = _FORMATS[name]
        if self._precision != result.precision:
            raise ValueError("summary precision does not match the requested format")
        return result

    def least_covering_exponent(self, name: str) -> int:
        """Return zero for an empty/zero source as an explicit API convention."""
        descriptor = self._format(name)
        if not self._maximum:
            return 0
        return _ceiling_log_two(self._maximum / descriptor.maximum)

    def decide(self, name: str, tolerance: Fraction | int, scale_exponent: int) -> Decision:
        descriptor = self._format(name)
        if type(tolerance) not in (int, Fraction) or tolerance < 0:
            raise ValueError("tolerance must be a nonnegative exact integer or Fraction")
        if type(scale_exponent) is not int or not -160 <= scale_exponent <= 160:
            raise ValueError("prototype scale exponent must be an integer in [-160, 160]")
        rho = Fraction(tolerance)
        budget = rho * rho * self._energy
        capacity = descriptor.maximum * _power_of_two(scale_exponent)
        if self._maximum > capacity:
            return Decision(Verdict.UNCOVERED, scale_exponent, rho, self._intrinsic_error, None, budget)
        step = _power_of_two(scale_exponent + descriptor.minimum_subnormal_exponent)
        upper = min(self._energy, self._intrinsic_error + self._count * step * step / 4)
        if upper <= budget:
            verdict = Verdict.ACCEPT
        elif self._intrinsic_error > budget:
            verdict = Verdict.REFUSE
        else:
            verdict = Verdict.REFINE
        return Decision(verdict, scale_exponent, rho, self._intrinsic_error, upper, budget)
