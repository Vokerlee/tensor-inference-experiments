"""Exact scalar model of the frozen LayerNorm/BF16/FP8 source family.

This is a numerical reference, not a native kernel or a timing model. All
arithmetic is explicit; nothing is evaluated when this module is imported.
"""

from fractions import Fraction

from balanced_fp8_residuals import fp8_value
from whole_receiver_bounds import encode, power_two


FORMAT = "normalized-fp8-v1"
LOGICAL_K = 192
PHYSICAL_K = 256
FRAME_COLUMNS = (5, 3)


def binary_value(word: int, precision: int = 24) -> Fraction:
    """Decode a finite binary32/BF16 word, identifying numerical zeros."""
    fraction_bits = precision - 1
    field = (word >> fraction_bits) & 255
    fraction = word & ((1 << fraction_bits) - 1)
    if field == 255:
        raise ValueError("finite word required")
    value = (fraction * power_two(-126 - fraction_bits) if field == 0 else
             ((1 << fraction_bits) + fraction)
             * power_two(field - 127 - fraction_bits))
    return -value if word >> (precision + 7) else value


def round_word(value: Fraction, precision: int = 24) -> int:
    """Round a rational to a normal binary32/BF16 value, or exact zero."""
    value = Fraction(value)
    if not value:
        return 0
    sign = int(value < 0)
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < power_two(exponent):
        exponent -= 1
    scaled = magnitude * power_two(precision - 1 - exponent)
    significand, remainder = divmod(scaled.numerator, scaled.denominator)
    if (2 * remainder > scaled.denominator or
            (2 * remainder == scaled.denominator and significand & 1)):
        significand += 1
    if significand == 1 << precision:
        significand >>= 1
        exponent += 1
    if not -126 <= exponent <= 127:
        raise ValueError("frozen arithmetic requires normal finite results")
    return ((sign << (precision + 7)) | ((exponent + 127) << (precision - 1))
            | (significand - (1 << (precision - 1))))


def sqrt_near_one(word: int) -> int:
    """Correctly rounded binary32 sqrt via exact positive midpoint squares."""
    value = binary_value(word)
    if not 1 <= value < 2:
        raise ValueError("sqrt argument outside the frozen near-one domain")
    lower, upper = 0x3F800000, 0x40000000
    while lower + 1 < upper:
        middle = (lower + upper) // 2
        if binary_value(middle) ** 2 <= value:
            lower = middle
        else:
            upper = middle
    midpoint = (binary_value(lower) + binary_value(upper)) / 2
    if value > midpoint ** 2 or (value == midpoint ** 2 and lower & 1):
        return upper
    return lower


def prefix_words(words: list[int]) -> list[int]:
    result = []
    total = 0
    for word in words:
        total = round_word(binary_value(total) + binary_value(word))
        result.append(total)
    return result


def layer_norm_trace(source_words: list[int]) -> dict:
    """Execute the declared logical-width producer and retain every word."""
    if len(source_words) != LOGICAL_K:
        raise ValueError("normalize the logical 192 values before padding")
    inputs = [word << 16 for word in source_words]
    source_prefix = prefix_words(inputs)
    mean = round_word(binary_value(source_prefix[-1]) / LOGICAL_K)
    centered = [round_word(binary_value(word) - binary_value(mean)) for word in inputs]
    squares = [round_word(binary_value(word) ** 2) for word in centered]
    square_prefix = prefix_words(squares)
    variance = round_word(binary_value(square_prefix[-1]) / LOGICAL_K)
    epsilon = round_word(power_two(-16))
    denominator = round_word(binary_value(variance) + binary_value(epsilon))
    root = sqrt_near_one(denominator)
    quotients = [round_word(binary_value(word) / binary_value(root)) for word in centered]
    stored = [round_word(binary_value(word), 8) for word in quotients]
    return {
        "input_bf16_words": source_words,
        "source_prefix_f32_words": source_prefix,
        "mean_f32_word": mean,
        "centered_f32_words": centered,
        "square_f32_words": squares,
        "square_prefix_f32_words": square_prefix,
        "variance_f32_word": variance,
        "epsilon_f32_word": epsilon,
        "denominator_f32_word": denominator,
        "sqrt_f32_word": root,
        "quotient_f32_words": quotients,
        "stored_bf16_words": stored,
        "fixes_source_words": stored == source_words,
    }


def source_record(signs: list[int]) -> dict:
    if len(signs) != LOGICAL_K or any(value not in (-1, 1) for value in signs):
        raise ValueError("192 binary signs required")
    half = LOGICAL_K // 2
    if sum(signs[:half]) or sum(signs[half:]):
        raise ValueError("each half must have balanced signs")
    base = [1] * half + [-1] * half
    units = [128 * b - v for b, v in zip(base, signs, strict=True)]
    words = [round_word(Fraction(value, 128), 8) for value in units]
    trace = layer_norm_trace(words)
    padding = PHYSICAL_K - LOGICAL_K
    source_words = trace["stored_bf16_words"] + [0] * padding
    values = [binary_value(word, 8) for word in source_words]
    maximum = max(map(abs, values))
    exponent = next(e for e in range(-149, 128) if 448 * power_two(e) >= maximum)
    step = power_two(exponent)
    book = [(word, fp8_value(word)) for word in range(256)
            if fp8_value(word) is not None]
    converted = {}
    for value in set(values):
        word, decoded = min(book, key=lambda item: (
            abs(step * item[1] - value), item[0] & 1, item[0]))
        converted[value] = (word, decoded * step)
    codes = [converted[value][0] for value in values]
    residual = [converted[value][1] - value for value in values]
    return {
        "signs": signs,
        "base_signs": base,
        "source_units_1_over_128": units + [0] * padding,
        "bf16_words": source_words,
        "fp8_codes": codes,
        "scale_exponent": exponent,
        "producer": trace,
        "statistics": {
            "histogram_bf16": {str(word): source_words.count(word)
                               for word in sorted(set(source_words))},
            "source_max_abs": encode(maximum),
            "source_sum": encode(sum(values)),
            "source_energy": encode(sum(value * value for value in values)),
            "residual_sum": encode(sum(residual)),
            "residual_half_sums": [encode(sum(residual[:half])),
                                   encode(sum(residual[half:LOGICAL_K]))],
            "source_sse": encode(sum(value * value for value in residual)),
            "residual_square_units_1_over_16384": [int(value * value * 16384)
                                                   for value in residual],
        },
    }
