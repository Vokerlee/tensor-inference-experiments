"""Finite response-error metadata and an outward FP32 BF16 admission graph.

Preparation consumes paid counts, depths and source ranges. A query uses only
these bound words, the retained numerator and an integer-mass record. Exact
fractions prepare design constants; they do not evaluate the query predicate.
"""

from fractions import Fraction

from directed_packing import word32
from response_word_trace import (MIN_SUBNORMAL, ONE, UNIT_ROUNDOFF, WordTrace,
                                 finite, gamma_constant, scalar, upward_constant)


QUANTUM_WORD = 0x37000000
MAX_UNSIGNED = 2**32 - 1


def prepare_mass(weights: list[Fraction], book: str, epoch: str) -> dict:
    """Accumulate exact qmin units with checked unsigned 32-bit additions."""
    total, units = 0, []
    for weight in weights:
        value = Fraction(weight) * 2**17
        if value.denominator != 1 or not 0 <= value <= MAX_UNSIGNED:
            raise ValueError("Every mass contribution must be an unsigned qmin multiple")
        integer = int(value)
        if total > MAX_UNSIGNED - integer:
            raise ValueError("The declared mass accumulator would overflow")
        units.append(integer)
        total += integer
    trace = WordTrace()
    converted = word32(float(total))
    denominator = trace.binary("mul", QUANTUM_WORD, converted)
    rounded_integer = int(scalar(converted))
    residual = abs(total - rounded_integer)
    delta = (trace.up("div", upward_constant(Fraction(residual)), converted)
             if total else 0)
    upper = trace.up("mul", QUANTUM_WORD, upward_constant(Fraction(total)))
    return dict(units=units, integer=total, converted=converted, rounded_integer=rounded_integer,
                residual_integer=residual, denominator=denominator, upper=upper, delta=delta,
                book=book, epoch=epoch, operations=trace.operations)


def _bound_context(mass: dict, trace: WordTrace, **values) -> dict:
    return dict(book=mass["book"], epoch=mass["epoch"], mass_integer=mass["integer"],
                operations=trace.operations, **values)


def feature_metadata(mass: dict, features: list[tuple[int, int, int]],
                     decode_depth: int, *, general_products: bool = False) -> dict:
    """Prepare A,B so |Pnative-Preal| <= A*M+B for positive feature sums.

    Each tuple is (positive decoder FP32 word, copy count, addition depth).
    Power-of-two decoder products need only absolute underflow allowance.
    Occupied-class dictionary products additionally pay relative roundoff.
    """
    trace = WordTrace()
    active, weighted = [], 0
    one_plus_u = trace.up("add", ONE, UNIT_ROUNDOFF) if general_products else ONE
    for coefficient, count, depth in features:
        if type(count) is not int or count < 0 or type(depth) is not int or depth < 0:
            raise ValueError("Nonnegative feature counts and actual tree depths are required")
        if not finite(coefficient) or scalar(coefficient) < 0:
            raise ValueError("A finite nonnegative decoder coefficient is required")
        if not count or not (coefficient & 0x7fffffff):
            continue
        if depth != (count - 1).bit_length():
            raise ValueError("Feature depth must match its padded balanced copy tree")
        value = scalar(coefficient)
        if not general_products and (value.numerator & (value.numerator - 1)):
            raise ValueError("This metadata path requires power-of-two decoder coefficients")
        gamma = gamma_constant(depth)
        if general_products:
            gamma = trace.up("add", trace.up("mul", one_plus_u, gamma), UNIT_ROUNDOFF)
        count_word = upward_constant(Fraction(count))
        term = trace.up("mul", coefficient, trace.up("mul", gamma, count_word))
        weighted = trace.up("add", weighted, term)
        active.append([coefficient, count, depth])
    expected_depth = (len(active) - 1).bit_length() if active else 0
    if decode_depth != expected_depth:
        raise ValueError("Decode depth must match the active feature product tree")
    gamma_decode = gamma_constant(decode_depth)
    one_plus_gamma = trace.up("add", ONE, gamma_decode)
    a = trace.up("add", trace.up("mul", one_plus_gamma, weighted),
                 trace.up("mul", gamma_decode, mass["upper"]))
    b = trace.up("mul", one_plus_gamma,
                 trace.up("mul", upward_constant(Fraction(len(active))), MIN_SUBNORMAL))
    return _bound_context(mass, trace, a=a, b=b, kind="positive-features",
                          general_products=general_products, features=active,
                          decode_depth=decode_depth, gamma_decode=gamma_decode)


def direct_metadata(mass: dict, count: int, depth: int) -> dict:
    """BF16 times E4M3 products are exact when normal; pay eta for each leaf."""
    if type(count) is not int or count < 0 or depth != ((count - 1).bit_length() if count else 0):
        raise ValueError("The complete source-product tree count and depth are required")
    trace = WordTrace()
    gamma = gamma_constant(depth)
    a = trace.up("mul", gamma, mass["upper"])
    b = trace.up("mul", trace.up("add", ONE, gamma),
                 trace.up("mul", upward_constant(Fraction(count)), MIN_SUBNORMAL))
    return _bound_context(mass, trace, a=a, b=b, kind="direct-bf16-e4m3",
                          count=count, depth=depth, gamma=gamma)


def bf16_code(word: int) -> int:
    if not finite(word):
        raise ValueError("Only finite FP32 values have a finite BF16 admission cell")
    output = (word + 0x7fff + ((word >> 16) & 1)) >> 16
    if output & 0x7f80 == 0x7f80:
        raise ValueError("The rounded BF16 endpoint is not finite")
    return output


def certify(numerator: int, range_word: int, mass: dict, metadata: dict,
            *, book: str, epoch: str, range_epoch: str) -> dict:
    """Evaluate a sufficient rounded guard, retaining refusals and all operations."""
    trace = WordTrace()
    refusal = lambda reason: dict(accepted=False, reason=reason, operations=trace.operations)
    if any(record.get("book") != book for record in (mass, metadata)):
        return refusal("book-mismatch")
    if any(record.get("epoch") != epoch for record in (mass, metadata)) or range_epoch != epoch:
        return refusal("source-or-range-epoch-mismatch")
    if metadata.get("mass_integer") != mass.get("integer"):
        return refusal("mass-mismatch")
    if type(mass.get("integer")) is not int or not 0 <= mass["integer"] <= MAX_UNSIGNED:
        return refusal("mass-overflow")
    if not mass["integer"] or not (mass.get("denominator", 0) & 0x7fffffff):
        return refusal("zero-mass")
    if not finite(numerator) or not finite(range_word) or scalar(range_word) < 0:
        return refusal("invalid-numerator-or-range")
    for key in ("a", "b"):
        if not finite(metadata.get(key)) or scalar(metadata[key]) < 0:
            return refusal("invalid-bound-metadata")
    if not finite(mass.get("delta")) or scalar(mass["delta"]) < 0:
        return refusal("invalid-denominator-residual")
    if not finite(mass.get("denominator")) or scalar(mass["denominator"]) <= 0:
        return refusal("invalid-denominator")
    try:
        center = trace.binary("div", numerator, mass["denominator"])
        if not (range_word & 0x7fffffff):
            if numerator & 0x7fffffff:
                return refusal("zero-range-nonzero-numerator")
            return dict(accepted=True, reason="source-zero-range", center=center,
                        code=0, low=0, high=0, radius=0, numerator_error=0,
                        operations=trace.operations)
        error = trace.up("add", trace.up("mul", metadata["a"], range_word), metadata["b"])
        quotient_error = trace.up("div", trace.up("add", error,
                                  trace.up("mul", UNIT_ROUNDOFF, numerator & 0x7fffffff)),
                                  mass["denominator"])
        radius = trace.up("add", trace.up("add", quotient_error,
                           trace.up("mul", mass["delta"], range_word)), MIN_SUBNORMAL)
        low = trace.endpoint(center, radius, -1)
        high = trace.endpoint(center, radius, 1)
        lower_code, upper_code = bf16_code(low), bf16_code(high)
    except ValueError:
        return refusal("finite-graph-overflow")
    accepted = lower_code == upper_code
    return dict(accepted=accepted, reason="one-bf16-cell" if accepted else "cell-crossing",
                center=center, code=lower_code if accepted else None,
                low=low, high=high, radius=radius, numerator_error=error,
                operations=trace.operations)
