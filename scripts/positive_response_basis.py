"""Compile nonnegative response features for late dyadic quantization queries.

This is a research representation, not a native FP8 multiplier format. Exact
fractions describe preparation and factorization; they are not a runtime cost
model. Native accumulation and its certificate are specified separately.
"""

from bisect import bisect_right
from fractions import Fraction

from directed_packing import from_bf16
from future_rescale_carrier import representative, state_count
from prepared_probability import Codebook


QUANTUM = Fraction(1, 2**17)
REQUESTS = 18
POSITIVE_FEATURES = 35


def power_of_two(exponent: int) -> Fraction:
    if exponent >= 0:
        return Fraction(2**exponent)
    return Fraction(1, 2**-exponent)


def make_book(mode: str) -> Codebook:
    """Use explicit finite saturation, including the zero midpoint's owner."""
    if mode not in ("cap1", "finite-sat"):
        raise ValueError("An explicit declared quantizer is required")
    count = 121 if mode == "cap1" else 127
    values = []
    for bits in range(count):
        exponent, fraction = divmod(bits, 8)
        raw = (Fraction(fraction, 512) if exponent == 0 else
               Fraction(8 + fraction, 8) * power_of_two(exponent - 7))
        values.append(raw / 256)
    return Codebook(values, [(i + 1) % 2 == 0 for i in range(count - 1)])


def downward(book: Codebook, source: Fraction) -> Fraction:
    index = bisect_right(book.values, source) - 1
    if index < 0:
        raise ValueError("A nonnegative source is required")
    return book.values[index]


def floor_log_two(value: Fraction) -> int:
    if value <= 0:
        raise ValueError("A positive logarithm argument is required")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    return exponent - (value < power_of_two(exponent))


def positive_coefficients(source: Fraction, book: Codebook) -> tuple[list[int], dict]:
    """Encode a source in [0,1] with bits, one normal carry and low-range flags."""
    source = Fraction(source)
    if not 0 <= source <= 1:
        raise ValueError("The positive feature source must be in [0,1]")
    spacing_exponent = 0 if source < QUANTUM else max(0, floor_log_two(source) + 14)
    low = downward(book, source)
    units = low / QUANTUM
    if units.denominator != 1:
        raise ValueError("The downward source is not on the declared quantum")
    integer = int(units)
    coefficients = [0] * POSITIVE_FEATURES
    for bit in range(REQUESTS):
        if integer & (1 << bit):
            coefficients[bit] += 1
    normal_carry = book.quantize(source) > low
    if normal_carry:
        coefficients[spacing_exponent] += 1
    singleton_flags = []
    for request in range(spacing_exponent + 1, REQUESTS):
        truncated = QUANTUM * (integer >> request)
        delta = book.quantize(source * power_of_two(-request)) - truncated
        if delta not in (0, QUANTUM):
            raise AssertionError("A low-range rounding flag exceeds one quantum")
        if delta:
            coefficients[REQUESTS + request - 1] += 1
            singleton_flags.append(request)
    if sum(coefficients) > 9 or any(value not in (0, 1, 2) for value in coefficients):
        raise AssertionError("Positive preparation exceeds the frozen copy budget")
    description = dict(downward=low, units=integer, spacing_exponent=spacing_exponent,
                       normal_carry=normal_carry, singleton_flags=singleton_flags,
                       copies=sum(coefficients))
    return coefficients, description


def positive_decoder() -> list[list[Fraction]]:
    rows = []
    for request in range(REQUESTS):
        row = [QUANTUM * power_of_two(bit - request) if request <= bit else Fraction(0)
               for bit in range(REQUESTS)]
        row.extend(QUANTUM if request == singleton else Fraction(0)
                   for singleton in range(1, REQUESTS))
        rows.append(row)
    return rows


def compile_basis(ceiling: int, mode: str) -> dict:
    """Keep the first original product when headroom can cross the top cap."""
    if type(ceiling) is not int or ceiling not in (1, 2):
        raise ValueError("An integral source ceiling of one or two is required")
    count = state_count(ceiling)
    book = make_book(mode)
    decoder = positive_decoder()
    if ceiling == 2:
        decoder = [[Fraction(1)] + [Fraction(0)] * POSITIVE_FEATURES]
        decoder.extend([Fraction(0)] + row for row in positive_decoder())
    representatives, features, descriptions = [], [], []
    for code in range(count):
        word = representative(code, ceiling)
        source = Fraction(from_bf16(word))
        positive, description = positive_coefficients(source / ceiling, book)
        features.append(([book.quantize(source)] if ceiling == 2 else []) + positive)
        representatives.append(word)
        descriptions.append(description)
    return dict(ceiling=ceiling, mode=mode, identity=book.identity,
                requests=len(decoder), feature_count=len(decoder[0]),
                representatives=representatives, features=features,
                descriptions=descriptions, decoder=decoder)


def exact_response(compiled: dict, code: int, request: int) -> Fraction:
    """Evaluate a prepared factorization for verification, including its zero tail."""
    if type(code) is not int or not 0 <= code < len(compiled['features']):
        raise ValueError("An in-domain future class is required")
    if type(request) is not int or request < 0:
        raise ValueError("A nonnegative integral request is required")
    if request >= compiled['requests']:
        return Fraction(0)
    return sum((coefficient * weight for coefficient, weight in
                zip(compiled['features'][code], compiled['decoder'][request], strict=True)),
               Fraction(0))
