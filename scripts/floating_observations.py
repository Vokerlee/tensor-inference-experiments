"""Exact query-specific observations of finite BF16 values.

This rational model specifies representation error, not native casting, GEMM
arithmetic, task quality, hardware timing or energy. No operand codes are kept.
"""

from dataclasses import dataclass
from fractions import Fraction


def power(exponent: int) -> Fraction:
    return Fraction(2) ** exponent


def ceil_log(value: Fraction) -> int:
    if value <= 0:
        raise ValueError("a positive logarithm argument is required")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    return exponent + (value > power(exponent))


def grid_error(value: Fraction, exponent: int) -> Fraction:
    quotient = abs(value) / power(exponent)
    remainder = quotient.numerator % quotient.denominator
    return power(exponent) * Fraction(
        min(remainder, quotient.denominator - remainder), quotient.denominator
    )


def precision_error(value: Fraction, precision: int) -> Fraction:
    if not 1 <= precision <= 8:
        raise ValueError("the declared precision menu is 1..8")
    if not value:
        return Fraction(0)
    magnitude = abs(value)
    leading = ceil_log(magnitude)
    leading -= magnitude < power(leading)
    return grid_error(magnitude, leading - precision + 1)


def require_source(value: Fraction) -> None:
    if not isinstance(value, Fraction):
        raise ValueError("use exact rational source values")
    if (abs(value) > 255 * power(120) or precision_error(value, 8)
            or (value / power(-133)).denominator != 1):
        raise ValueError("a finite BF16 source is required, including gradual subnormals")


@dataclass(frozen=True)
class Book:
    name: str
    precision: int
    quantum: int
    maximum: int
    uniform: bool = False

    @property
    def ratio(self) -> int:
        return int(self.maximum / power(self.quantum))


E4 = Book("e4m3fn", 4, -9, 448)
E5 = Book("e5m2", 3, -16, 57344)
I4 = Book("symmetric_int4", 3, 0, 7, True)
I8 = Book("symmetric_int8", 7, 0, 127, True)
BOOKS = (E4, E5, I4, I8)


def covering(maximum: Fraction, book: Book) -> int:
    return ceil_log(maximum / book.maximum) if maximum else 0


def representation_error(value: Fraction, book: Book, scale: int) -> Fraction:
    return max(
        Fraction(0) if book.uniform else precision_error(value, book.precision),
        grid_error(value, scale + book.quantum),
        abs(value) - book.maximum * power(scale),
    )


def _failure(value: Fraction, epsilon: Fraction) -> int | None:
    value = abs(value)
    if value <= epsilon:
        return None
    numerator, denominator = value.numerator, value.denominator
    trailing = (numerator & -numerator).bit_length() - 1
    mantissa = numerator >> trailing
    exponent = trailing - (denominator.bit_length() - 1)
    low, high = exponent + 1, exponent + mantissa.bit_length() + 1
    while low < high:
        middle = (low + high) // 2
        if grid_error(value, middle) > epsilon:
            high = middle
        else:
            low = middle + 1
    return low


@dataclass(frozen=True)
class FixedObservation:
    epsilon: Fraction
    maximum: Fraction
    failure: int | None
    required_precision: int

    def safe(self, book: Book, scale: int) -> bool:
        precision_ok = book.uniform or self.required_precision <= book.precision
        grid_ok = self.failure is None or scale + book.quantum < self.failure
        return (precision_ok and grid_ok
                and self.maximum <= book.maximum * power(scale) + self.epsilon)


def observe(values, epsilon: Fraction) -> FixedObservation:
    if not isinstance(epsilon, Fraction) or epsilon < 0:
        raise ValueError("an exact nonnegative fixed tolerance is required")
    maximum, failure, required = Fraction(0), None, 1
    for value in values:
        require_source(value)
        maximum = max(maximum, abs(value))
        current = _failure(value, epsilon)
        if current is not None:
            failure = current if failure is None else min(failure, current)
        low, high = 1, 8
        while low < high:
            middle = (low + high) // 2
            if precision_error(value, middle) <= epsilon:
                high = middle
            else:
                low = middle + 1
        required = max(required, low)
    return FixedObservation(epsilon, maximum, failure, required)


def merge_fixed(left: FixedObservation, right: FixedObservation) -> FixedObservation:
    if left.epsilon != right.epsilon:
        raise ValueError("different tolerance contracts cannot be merged")
    failures = [item for item in (left.failure, right.failure) if item is not None]
    return FixedObservation(left.epsilon, max(left.maximum, right.maximum),
                            min(failures) if failures else None,
                            max(left.required_precision, right.required_precision))


@dataclass(frozen=True)
class LateObservation:
    ratio: int
    maximum: Fraction
    lower: int
    errors: tuple[Fraction, ...]
    precision_losses: tuple[tuple[int, Fraction], ...]
    fine_guard: bool

    def grid(self, exponent: int) -> Fraction:
        if not self.maximum:
            return Fraction(0)
        if exponent < self.lower:
            raise ValueError("the finer grid response was not retained")
        index = exponent - self.lower
        return self.errors[index] if index < len(self.errors) else self.maximum

    def error(self, book: Book, scale: int) -> Fraction:
        if book.ratio > self.ratio:
            raise ValueError("the query book exceeds the retained horizon contract")
        loss = Fraction(0) if book.uniform else dict(self.precision_losses)[book.precision]
        exponent = scale + book.quantum
        clipping = max(Fraction(0), self.maximum - book.maximum * power(scale))
        if self.maximum and exponent < self.lower:
            if clipping < power(exponent - 1):
                raise ValueError("the missing fine response can affect this query")
            return max(loss, clipping)
        return max(loss, clipping, self.grid(exponent))


def observe_late(values, books=BOOKS, *, fine_guard=False) -> LateObservation:
    values = tuple(values)
    for value in values:
        require_source(value)
    ratio = max(book.ratio for book in books)
    maximum = max(map(abs, values), default=Fraction(0))
    lower = ceil_log(maximum / ratio) - fine_guard if maximum else 0
    upper = ceil_log(2 * maximum) if maximum else 0
    precisions = sorted({book.precision for book in books if not book.uniform})
    return LateObservation(ratio, maximum, lower,
        tuple(max((grid_error(x, k) for x in values), default=Fraction(0))
              for k in range(lower, upper)),
        tuple((p, max((precision_error(x, p) for x in values), default=Fraction(0)))
              for p in precisions), fine_guard)


def merge_late(left: LateObservation, right: LateObservation) -> LateObservation:
    if (left.ratio, left.fine_guard, tuple(p for p, _ in left.precision_losses)) != (
            right.ratio, right.fine_guard, tuple(p for p, _ in right.precision_losses)):
        raise ValueError("late-query contracts must agree")
    maximum = max(left.maximum, right.maximum)
    lower = ceil_log(maximum / left.ratio) - left.fine_guard if maximum else 0
    upper = ceil_log(2 * maximum) if maximum else 0
    return LateObservation(left.ratio, maximum, lower,
        tuple(max(left.grid(k), right.grid(k)) for k in range(lower, upper)),
        tuple((p, max(a, b)) for (p, a), (_, b) in
              zip(left.precision_losses, right.precision_losses, strict=True)),
        left.fine_guard)
