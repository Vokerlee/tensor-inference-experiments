"""Bounded integer reference model for power-of-two FP8 source-error guards.

No source payload is retained. Python integers model explicitly checked
counter widths; this is not a hardware implementation or timing model.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Configuration:
    precision: int
    span: int
    maximum_count: int
    accumulator_bits: int

    def __post_init__(self):
        if type(self.precision) is not int or self.precision not in (3, 4):
            raise ValueError("precision must be three or four")
        if type(self.span) is not int or not 0 <= self.span <= 28:
            raise ValueError("span must be an integer in [0, 28]")
        if type(self.maximum_count) is not int or not 1 <= self.maximum_count <= 256:
            raise ValueError("maximum_count must be an integer in [1, 256]")
        if type(self.accumulator_bits) is not int or self.accumulator_bits not in (32, 64, 128):
            raise ValueError("accumulator_bits must be 32, 64 or 128")
        if max(self.energy_bits, self.error_bits) > self.accumulator_bits:
            raise ValueError("declared accumulator cannot hold the proven source class")

    @property
    def energy_bits(self):
        return (self.maximum_count - 1).bit_length() + 2 * self.span + 16

    @property
    def error_bits(self):
        return max(1, (self.maximum_count - 1).bit_length() + 2 * self.span + 15 - 2 * self.precision)


@dataclass(frozen=True)
class State:
    configuration: Configuration
    count: int
    maximum_word: int
    minimum_exponent: int | None
    energy: int | None
    intrinsic_error: int | None
    fallback: tuple[str, ...]
    work: dict[str, int]


@dataclass(frozen=True)
class Answer:
    verdict: str
    reason: str
    scale_exponent: int
    budget_shift: int | None


def _parts(word):
    if type(word) is not int or not 0 <= word < 65536:
        raise ValueError("source must be an integer BF16 word")
    magnitude = word & 0x7FFF
    field, tail = magnitude >> 7, magnitude & 127
    if field == 255:
        raise ValueError("nonfinite BF16 is outside the source contract")
    if field:
        return magnitude, 128 + tail, field - 127
    if tail == 0:
        return magnitude, 0, None
    shift = 8 - tail.bit_length()
    return magnitude, tail << shift, -126 - shift


def _residual(significand, precision):
    shift = 8 - precision
    odd = (significand >> shift) & 1
    rounded = (significand + (1 << (shift - 1)) - 1 + odd) >> shift
    return significand - (rounded << shift)


def _minimum(left, right):
    if left is None:
        return right
    if right is None:
        return left
    return min(left, right)


class SpanErrorObserver:
    """Append-only guarded statistics, with explicit saturated fallback state."""

    def __init__(self, configuration: Configuration):
        if not isinstance(configuration, Configuration):
            raise ValueError("a validated Configuration is required")
        self.configuration = configuration
        self._count = 0
        self._maximum = 0
        self._minimum = None
        self._energy = 0
        self._error = 0
        self._fallback = ()
        self._work = {name: 0 for name in (
            "decoded_words", "normalized_nonzero", "source_squares", "residual_squares",
            "intrinsic_roundings", "source_alignment_shifts", "anchor_realign_shifts",
            "source_counter_additions", "merges", "merge_alignment_shifts", "merge_counter_additions",
        )}

    def _reasons(self, count, maximum, minimum):
        result = []
        if count > self.configuration.maximum_count:
            result.append("count")
        if minimum is not None and _parts(maximum)[2] - minimum > self.configuration.span:
            result.append("span")
        return tuple(result)

    def _check(self, energy, error):
        if not 0 <= energy < (1 << self.configuration.energy_bits):
            raise OverflowError("source-energy width proof violated")
        if not 0 <= error < (1 << self.configuration.error_bits):
            raise OverflowError("intrinsic-error width proof violated")
        if error > energy:
            raise ArithmeticError("intrinsic error cannot exceed source energy")

    def observe(self, word):
        magnitude, significand, exponent = _parts(word)
        count = min(self._count + 1, self.configuration.maximum_count + 1)
        maximum = max(self._maximum, magnitude)
        minimum = _minimum(self._minimum, exponent)
        reasons = self._reasons(count, maximum, minimum)
        energy, error = self._energy, self._error
        work = dict(self._work)
        work["decoded_words"] += 1
        work["normalized_nonzero"] += bool(significand)
        if reasons:
            energy = error = None
        elif significand:
            if self._minimum is not None and minimum < self._minimum:
                shift = 2 * (self._minimum - minimum)
                energy <<= shift
                error <<= shift
                work["anchor_realign_shifts"] += 2
            residual = _residual(significand, self.configuration.precision)
            shift = 2 * (exponent - minimum)
            energy += (significand * significand) << shift
            error += (residual * residual) << shift
            work["source_squares"] += 1
            work["residual_squares"] += 1
            work["intrinsic_roundings"] += 1
            work["source_alignment_shifts"] += 2
            work["source_counter_additions"] += 2
            self._check(energy, error)
        self._count, self._maximum, self._minimum = count, maximum, minimum
        self._energy, self._error, self._fallback, self._work = energy, error, reasons, work

    def state(self):
        return State(self.configuration, self._count, self._maximum, self._minimum,
                     self._energy, self._error, self._fallback, dict(self._work))

    def merge(self, other):
        if not isinstance(other, SpanErrorObserver) or self.configuration != other.configuration:
            raise ValueError("merge requires identical source-class configurations")
        result = SpanErrorObserver(self.configuration)
        result._count = min(self._count + other._count, self.configuration.maximum_count + 1)
        result._maximum = max(self._maximum, other._maximum)
        result._minimum = _minimum(self._minimum, other._minimum)
        result._fallback = result._reasons(result._count, result._maximum, result._minimum)
        result._work = {key: self._work[key] + other._work[key] for key in self._work}
        result._work["merges"] += 1
        if result._fallback:
            result._energy = result._error = None
            return result
        energy = error = 0
        for source in (self, other):
            if source._minimum is None:
                continue
            shift = 2 * (source._minimum - result._minimum)
            energy += source._energy << shift
            error += source._error << shift
            result._work["merge_alignment_shifts"] += 2
            result._work["merge_counter_additions"] += 2
        result._check(energy, error)
        result._energy, result._error = energy, error
        return result

    def least_covering_exponent(self, name):
        _, maximum_exponent = self._format(name)
        if not self._maximum:
            return 0
        _, significand, exponent = _parts(self._maximum)
        return exponent - maximum_exponent + (significand > 224)

    def _format(self, name):
        if name == "E4M3FN" and type(name) is str and self.configuration.precision == 4:
            return -9, 8
        if name == "E5M2" and type(name) is str and self.configuration.precision == 3:
            return -16, 15
        raise ValueError("unsupported format or incompatible precision")

    def query(self, name, scale_exponent, budget_shift):
        minimum_subnormal, maximum_exponent = self._format(name)
        if type(scale_exponent) is not int or not -160 <= scale_exponent <= 160:
            raise ValueError("prototype scale must be an integer in [-160, 160]")
        if budget_shift is not None and (type(budget_shift) is not int or not 0 <= budget_shift <= 32):
            raise ValueError("budget_shift must be None or an integer in [0, 32]")
        _, significand, exponent = _parts(self._maximum)
        capacity_exponent = maximum_exponent + scale_exponent
        covered = not significand or exponent < capacity_exponent or (exponent == capacity_exponent and significand <= 224)
        if not covered:
            return Answer("uncovered", "range", scale_exponent, budget_shift)
        if self._fallback:
            return Answer("fallback", "+".join(self._fallback), scale_exponent, budget_shift)
        if self._minimum is None:
            return Answer("accept", "zero", scale_exponent, budget_shift)
        threshold = 0 if budget_shift is None else self._energy >> budget_shift
        if self._minimum >= scale_exponent + minimum_subnormal + self.configuration.precision - 1:
            return Answer("accept" if self._error <= threshold else "refuse", "normal_exact", scale_exponent, budget_shift)
        if self._error > threshold:
            return Answer("refuse", "intrinsic_lower", scale_exponent, budget_shift)
        shift = 2 * (scale_exponent + minimum_subnormal - (self._minimum - 7)) - 2
        if shift < 0:
            raise ArithmeticError("nonnormal region must have an integral tail correction")
        room = self._energy - self._error
        capacity = 0 if shift >= self.configuration.energy_bits else room >> shift
        upper = self._energy if self._count > capacity else self._error + (self._count << shift)
        return Answer("accept" if upper <= threshold else "refine", "tail_bound", scale_exponent, budget_shift)
