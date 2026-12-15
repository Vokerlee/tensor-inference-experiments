"""Source-free native queries for a trusted canonical FP8 parent.

This reference carries no original maximum, precision, failure field or tensor.
Trust in the encoder is essential: an arbitrary nearby FP8 cast is insufficient.
Integer body widths exclude exponent decode, exact re-encoding and all service
costs. Python execution time is not a target-device performance measurement.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from floating_observations import power
from safe_retargeting import Refused, _exact_words, decode


PARAMETERS = {"e4m3fn": (3, 7), "e5m2": (2, 15)}


@dataclass(frozen=True)
class QueryParent:
    source_id: str
    epoch: int
    epsilon: Fraction
    format: str
    scale: int
    payload: bytes


def canonical(value: Fraction, epsilon: Fraction) -> Fraction:
    """Two-grid reference for phi; not a new scalar selection algorithm."""
    if not isinstance(epsilon, Fraction) or epsilon <= 0:
        raise ValueError("a positive exact tolerance is required")
    if abs(value) <= epsilon:
        return Fraction(0)
    exponent = epsilon.numerator.bit_length() - epsilon.denominator.bit_length()
    if power(exponent) > epsilon:
        exponent -= 1
    q = power(exponent + 1)
    lower = -(-(value - epsilon) // q)
    upper = (value + epsilon) // q
    even = lower if lower % 2 == 0 else lower + 1
    coefficient = even if even <= upper else lower
    return coefficient * q


def residual_word(word: int, name: str, scale: int, period: int):
    """Absolute distance to 2**period Z, in the same native parent frame.

    Returns the native word and a complete integer-body trace. Oversized shifts
    are avoided before constructing a modulus. The table is a reference exact
    re-encoder, whose implementation cost is not claimed to be free.
    """
    if name not in PARAMETERS or type(scale) is not int or type(period) is not int:
        raise Refused("a supported frame and integer period exponent are required")
    value = decode(word, name)
    fraction_bits, bias = PARAMETERS[name]
    field = (word & 127) >> fraction_bits
    mantissa = word & ((1 << fraction_bits) - 1)
    exponent = 1 - bias - fraction_bits if not field else field - bias - fraction_bits
    if field:
        mantissa += 1 << fraction_bits
    precision = fraction_bits + 1
    shift = period - scale - exponent
    if not mantissa or shift <= 0:
        branch, coefficient, body_bits = "zero", 0, 0
    elif shift >= precision + 1:
        branch, coefficient, body_bits = "identity", mantissa, 0
    else:
        modulus = 1 << shift
        remainder = mantissa & (modulus - 1)
        complement = modulus - remainder
        coefficient = min(remainder, complement)
        body_bits = max(remainder.bit_length(), complement.bit_length())
        branch = "fold"
    normalized = coefficient * power(exponent)
    output = _exact_words(name).get(normalized)
    if output is None:
        raise Refused("the residual escaped the native codebook")
    assert body_bits <= precision + 1
    assert normalized <= abs(value)
    return output, (branch, shift, coefficient, body_bits)


def _ordered_key(word):
    # Finite FP8 encodings are magnitude ordered; the two zero signs coincide.
    magnitude = word & 127
    return -magnitude if word & 128 else magnitude


def evaluate(parent: QueryParent, program, *, epsilon: Fraction, source_id: str, epoch: int):
    """Evaluate an ordered DAG using only the explicitly allowed parent state.

    Every retained word is validated once and charged, including unselected
    coordinates. A native trusted transport could avoid that scan, but this
    reference makes no such interface assumption. Result slots include all
    nodes, so copies and duplicate aliases remain inspectable.
    """
    if not isinstance(parent, QueryParent):
        raise Refused("an explicit source-free parent is required")
    if (parent.source_id, parent.epoch) != (source_id, epoch):
        raise Refused("source/version binding mismatch")
    if (not source_id or type(epoch) is not int or epoch < 0 or
            not isinstance(epsilon, Fraction) or epsilon <= 0 or parent.epsilon != epsilon):
        raise Refused("the original positive tolerance and binding are required")
    if (parent.format not in PARAMETERS or type(parent.scale) is not int or
            type(parent.payload) is not bytes or not parent.payload):
        raise Refused("a finite nonempty native parent is required")
    try:
        for word in parent.payload:
            decode(word, parent.format)
    except ValueError as error:
        raise Refused("nonfinite parent payload") from error
    if not isinstance(program, (list, tuple)) or not program:
        raise Refused("a nonempty ordered query program is required")
    output, counts, body_max = [], Counter(), 0
    for node in program:
        if not isinstance(node, (list, tuple)) or not node or type(node[0]) is not str:
            raise Refused("malformed query node")
        op = node[0]
        if op == "input" and len(node) == 2:
            index = node[1]
            if type(index) is not int or not 0 <= index < len(parent.payload):
                raise Refused("invalid input coordinate")
            word = parent.payload[index]
            word = 0 if word & 127 == 0 else word
        elif op == "zero" and len(node) == 1:
            word = 0
        elif op in {"abs", "relu", "residual", "min", "max"}:
            arity = 3 if op in {"residual", "min", "max"} else 2
            if len(node) != arity:
                raise Refused("incorrect node arity")
            references = node[1:2] if op == "residual" else node[1:]
            if any(type(i) is not int or not 0 <= i < len(output) for i in references):
                raise Refused("dependencies must reference earlier slots")
            first = output[node[1]]
            if op == "abs":
                word = first & 127
            elif op == "relu":
                word = 0 if first & 128 else first
            elif op == "residual":
                word, trace = residual_word(first, parent.format, parent.scale, node[2])
                counts["residual_" + trace[0]] += 1
                body_max = max(body_max, trace[3])
            else:
                second = output[node[2]]
                select = min if op == "min" else max
                word = select((first, second), key=_ordered_key)
        else:
            raise Refused("unsupported operation or arity")
        output.append(word)
        counts[op] += 1
    return bytes(output), {
        "validation_payload_reads": len(parent.payload),
        "coordinate_payload_reads": counts["input"],
        "result_bytes": len(output),
        "body_bits_max": body_max,
        "operations": dict(sorted(counts.items())),
        "physical_transactions": None,
        "native_time_or_energy": None,
    }
