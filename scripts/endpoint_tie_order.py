"""Finite source/operand contracts for endpoint quantizers and receiver order.

All scalar values use exact integer units of 2**-133. Receiver matrices use
integer numerators and one positive denominator. This is a mathematical
reference model, not an accelerator timing or accumulation implementation.
"""

from dataclasses import dataclass


FORMAT = "endpoint-tie-order-v1"
MAXIMUM_WORD = 0x3FC0
MAXIMUM = 3 << 132
UNIT_EXPONENT = -133
POLICIES = ("RNE", "COHERENT")
CONTEXTS = ("ACTUAL", "BOUND")


def source_words(precision: int) -> range:
    if type(precision) is not int or not 3 <= precision <= 8:
        raise ValueError("source precision must be between three and eight")
    return range(0, MAXIMUM_WORD + 1, 1 << (8 - precision))


def source_value(word: int) -> int:
    if type(word) is not int or not 0 <= word <= MAXIMUM_WORD:
        raise ValueError("a nonnegative BF16 word at most 1.5 is required")
    exponent, fraction = word >> 7, word & 127
    return fraction if exponent == 0 else (128 + fraction) << (exponent - 1)


def nearest_integer(numerator: int, denominator: int) -> int:
    if numerator < 0 or denominator <= 0:
        raise ValueError("nonnegative numerator and positive denominator required")
    quotient, remainder = divmod(numerator, denominator)
    twice = 2 * remainder
    return quotient + int(twice > denominator or
                          (twice == denominator and quotient % 2 == 1))


def scalar_codes(word: int, policy: str) -> tuple[int, int]:
    if policy not in POLICIES:
        raise ValueError("unknown endpoint tie policy")
    value = source_value(word)
    coarse = nearest_integer(value, MAXIMUM)
    fine = nearest_integer(3 * value, MAXIMUM)
    if policy == "COHERENT" and 4 * value == 5 * (1 << 133):
        fine = 3
    return coarse, fine


def reconstructions(coarse: int, fine: int) -> tuple[int, int]:
    if coarse not in (0, 1) or not 0 <= fine <= 3:
        raise ValueError("invalid endpoint code")
    return MAXIMUM * coarse, (MAXIMUM // 3) * fine


@dataclass(frozen=True)
class Receiver:
    name: str
    numerator: tuple[tuple[int, ...], ...]
    denominator: int = 1

    def __post_init__(self) -> None:
        if not self.numerator or not self.numerator[0] or self.denominator <= 0:
            raise ValueError("a nonempty matrix and positive denominator required")
        if any(len(row) != self.width for row in self.numerator):
            raise ValueError("receiver rows must have equal lengths")

    @property
    def width(self) -> int:
        return len(self.numerator[0])

    def gram_numerator(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(sum(row[i] * row[j] for row in self.numerator)
                           for j in range(self.width))
                     for i in range(self.width))


def receivers(precision: int) -> tuple[Receiver, ...]:
    source_words(precision)
    alpha = 1 << (precision - 1)
    fixed = (
        Receiver("identity3", ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
        Receiver("zero3", ((0, 0, 0),)),
        Receiver("one_zero3", ((1, 0, 1), (0, 0, 1))),
        Receiver("epsilon3", ((1024, 1, 0), (0, 1024, 0),
                              (0, 0, 1024)), 1024),
        Receiver("ones3", ((1, 1, 1),)),
        Receiver("sign3", ((1, 1, 1), (1, -1, 1))),
    )
    thresholds = tuple(
        Receiver(name, ((value, 1, 0), (0, value, 0), (0, 0, 1)))
        for name, value in (("threshold_minus3", alpha - 1),
                            ("threshold_equal3", alpha),
                            ("threshold_plus3", alpha + 1))
    )
    return fixed + thresholds + (
        Receiver("ones2", ((1, 1),)),
        Receiver("identity2", ((1, 0), (0, 1))),
        Receiver("identity1", ((1,),)),
    )


def predicted_order(receiver: Receiver, precision: int, policy: str,
                    context: str) -> tuple[bool, list[dict]]:
    source_words(precision)
    if policy not in POLICIES or context not in CONTEXTS:
        raise ValueError("unknown policy or maximum context")
    if policy == "RNE" and precision == 3:
        raise ValueError("the RNE source-precision-three class is not claimed")
    gram = receiver.gram_numerator()
    width = receiver.width
    if context == "ACTUAL" and (width == 1 or
                                (policy == "RNE" and width == 2)):
        return True, []
    rows = []
    if policy == "RNE":
        for i in range(width):
            off_diagonal = sum(abs(gram[i][j]) for j in range(width) if i != j)
            rows.append({"anchor": None, "row": i,
                         "diagonal": gram[i][i], "off_diagonal": off_diagonal,
                         "margin": -off_diagonal})
    else:
        anchors = range(width) if context == "ACTUAL" else (None,)
        alpha = 1 << (precision - 1)
        for anchor in anchors:
            for i in range(width):
                if i == anchor:
                    continue
                off_diagonal = sum(abs(gram[i][j]) for j in range(width)
                                   if j != i and j != anchor)
                rows.append({"anchor": anchor, "row": i,
                             "diagonal": gram[i][i],
                             "off_diagonal": off_diagonal,
                             "margin": gram[i][i] - alpha * off_diagonal})
    return all(row["margin"] >= 0 for row in rows), rows
