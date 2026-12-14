"""A bounded normal-BF16 grouped-dot model, not an accelerator timing model.

Exact dyadic group sums are rounded using binary64-to-binary32 packing only
after checking a 25-significant-bit domain. Binary64 conversion is exact there.
Signed-zero distinctions and arbitrary floating-point programs are out of scope.
"""

from fractions import Fraction
import struct


DELTA = Fraction(1, 1 << 23)
ETA = DELTA / 2
CENTER = 1 + DELTA
CENTER_WORD = 0x3F800001


def binary(exponent: int) -> Fraction:
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def value(word: int) -> Fraction:
    if type(word) is not int or not 0 <= word < 1 << 32:
        raise ValueError("a binary32 word is required")
    magnitude = word & 0x7FFFFFFF
    if not magnitude:
        return Fraction(0)
    exponent, fraction = magnitude >> 23, magnitude & 0x7FFFFF
    if not 1 <= exponent <= 254:
        raise ValueError("only normal binary32 values and zeros are admitted")
    sign = -1 if word >> 31 else 1
    return sign * ((1 << 23) + fraction) * binary(exponent - 150)


def bf16(word: int) -> Fraction:
    if type(word) is not int or not 0 <= word < 1 << 16 or word == 0x8000:
        raise ValueError("a normal BF16 word or positive zero is required")
    return value(word << 16)


def round_word(number: Fraction) -> int:
    number = Fraction(number)
    if not number:
        return 0
    numerator = abs(number.numerator)
    trailing = (numerator & -numerator).bit_length() - 1
    if (number.denominator & (number.denominator - 1)
            or (numerator >> trailing).bit_length() > 25
            or not binary(-126) <= abs(number) < binary(127)):
        raise ValueError("the exact normal, at-most-25-bit dyadic domain was violated")
    return struct.unpack(">I", struct.pack(">f", float(number)))[0]


def fixture(level: int) -> dict:
    if type(level) is not int or not 1 <= level <= 7:
        raise ValueError("the frozen levels are 1 through 7")
    half = 1 << level
    length = 2 * half
    columns = [[0] * length for _ in range(128)]
    for r in range(1, level + 1):
        columns[r - 1][0] = 0x3F80
        columns[r - 1][1] = 0x3400
        columns[r - 1][half] = 0x3380
        columns[r - 1][half + (1 << (r - 1))] = 0xB380
    return dict(level=level, m=1, n=128, k=length,
                lhs=[0x3F80] * length, rhs_columns=columns, initial=[0] * 128)


def execute(source: dict, model: int) -> dict:
    level, length = source["level"], source["k"]
    if (type(model) is not int or not 0 <= model <= level
            or source["m"] != 1 or source["n"] != 128
            or length != 2 << level or len(source["lhs"]) != length
            or len(source["rhs_columns"]) != 128 or source["initial"] != [0] * 128
            or any(len(column) != length for column in source["rhs_columns"])):
        raise ValueError("the frozen source geometry or model was violated")
    left = [bf16(word) for word in source["lhs"]]
    width = 1 << model
    outputs, traces = [], []
    for column, words in enumerate(source["rhs_columns"]):
        right = [bf16(word) for word in words]
        if column >= level:
            if any(right):
                raise ValueError("padded columns must be zero")
            outputs.append(0)
            continue
        accumulator, groups = 0, []
        for start in range(0, length, width):
            stop = start + width
            exact = sum((left[k] * right[k] for k in range(start, stop)), Fraction(0))
            partial = round_word(exact)
            before = accumulator
            accumulator = round_word(value(accumulator) + value(partial))
            groups.append(dict(start=start, stop=stop,
                               exact=[exact.numerator, exact.denominator],
                               partial_word=partial, before_word=before,
                               after_word=accumulator))
        traces.append(dict(column=column, groups=groups))
        outputs.append(accumulator)
    return dict(level=level, model=model, group_width=width, columns=traces, outputs=outputs)


def readout(trajectory: dict, signs: list[int]) -> dict:
    level = trajectory["level"]
    if len(signs) != level + 1 or any(type(s) is not int or s not in (-1, 1) for s in signs):
        raise ValueError("one binary sign per admitted model is required")
    coefficients = [signs[r] - signs[r + 1] for r in range(level)]
    accumulator = round_word(DELTA * signs[-1])
    stages = []
    for r, coefficient in enumerate(coefficients):
        difference = round_word(value(trajectory["outputs"][r]) - CENTER)
        term = round_word(coefficient * value(difference))
        accumulator = round_word(value(accumulator) + value(term))
        stages.append([difference, term, accumulator])
    return dict(model=trajectory["model"], stages=stages, word=accumulator,
                positive=value(accumulator) > 0)


def accounting(level: int, signs: list[int]) -> dict:
    length = 2 << level
    panels = (length + 127) // 128
    constant = len(set(signs)) == 1
    return dict(claim_calls=int(not constant), identification_calls=1,
                robust_label=signs[0] if constant else None,
                endpoint_agreement=signs[0] == signs[-1],
                endpoint_interior_conflict=signs[0] == signs[-1] and not constant,
                k_panels_per_probe=panels, padded_k=128 * panels,
                dense_lhs_bytes=length * 2, dense_rhs_bytes=length * 128 * 2,
                padded_lhs_bytes=panels * 256, padded_rhs_bytes=panels * 128 * 256,
                final_output_bytes=512, bytes_per_exported_partial=512,
                exported_partial_count=None, native_cycles=None, native_energy=None)
