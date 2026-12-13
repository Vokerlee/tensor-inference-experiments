"""Paid scalar circuits for the frozen positive-response construction and controls.

All source bindings are ordered, and every arithmetic leaf/level is retained by
TreeArchive. Eight value types are verification aliases for 128 physical columns.
No operation count here is a target-device cycle or an energy measurement.
"""

from fractions import Fraction

from directed_packing import from_bf16, word32
from positive_response_basis import power_of_two
from positive_response_native import direct_metadata, feature_metadata
from response_word_trace import (MIN_SUBNORMAL, ONE, UNIT_ROUNDOFF, TreeArchive,
                                 WordTrace, gamma_constant, upward_constant)


def index_spans(copies: list[int]) -> list[list[int]]:
    spans = []
    for index, count in enumerate(copies):
        if not count:
            continue
        if spans and spans[-1][1] == index and spans[-1][2] == count:
            spans[-1][1] += 1
        else:
            spans.append([index, index + 1, count])
    return spans


def copy_sums(archive: TreeArchive, values: list[list[int]], copies: list[int]) -> dict:
    if len(copies) != len(values) or any(type(n) is not int or n < 0 for n in copies):
        raise ValueError("An ordered nonnegative copy count for every source is required")
    indices = [i for i, count in enumerate(copies) for _ in range(count)]
    columns = len(values[0])
    trees = [archive.tree([values[i][column] for i in indices]) for column in range(columns)]
    return dict(count=len(indices), depth=trees[0][2], bindings=index_spans(copies),
                roots=[item[0] for item in trees], trees=[item[1] for item in trees])


def weighted_sums(archive: TreeArchive, values: list[list[int]], weights: list[Fraction]) -> dict:
    if len(weights) != len(values):
        raise ValueError("Every source must have a bound scalar weight")
    weight_words = [word32(float(weight)) for weight in weights]
    records = []
    for column in range(len(values[0])):
        products, product_id = archive.multiply(weight_words, [row[column] for row in values])
        root, tree_id, depth = archive.tree(products)
        records.append(dict(product=product_id, tree=tree_id, root=root, depth=depth))
    return dict(count=len(values), depth=records[0]["depth"],
                weights=archive.array(weight_words), columns=records,
                roots=[record["root"] for record in records])


def prepare_positive(archive: TreeArchive, compiled: dict, codes: list[int],
                     values: list[list[int]], first_weights: list[Fraction]) -> list[dict]:
    features = []
    for feature in range(compiled["feature_count"]):
        if compiled["ceiling"] == 2 and feature == 0:
            features.append(weighted_sums(archive, values, first_weights))
        else:
            copies = [compiled["features"][code][feature] for code in codes]
            features.append(copy_sums(archive, values, copies))
    return features


def decode_positive(archive: TreeArchive, compiled: dict, prepared: list[dict],
                    request: int, mass: dict) -> dict:
    if compiled["ceiling"] == 2 and request == 0:
        initial = prepared[0]
        return dict(roots=initial["roots"], initial_feature=0,
                    metadata=direct_metadata(mass, initial["count"], initial["depth"]))
    decoder = compiled["decoder"][request]
    active = [f for f, coefficient in enumerate(decoder) if coefficient and prepared[f]["count"]]
    coefficient_words = [word32(float(decoder[f])) for f in active]
    columns, depth = [], 0
    for column in range(len(prepared[0]["roots"])):
        terms, product_id = archive.multiply(coefficient_words,
                                             [prepared[f]["roots"][column] for f in active])
        root, tree_id, depth = archive.tree(terms)
        columns.append(dict(product=product_id, tree=tree_id, root=root))
    metadata = feature_metadata(mass, [(word32(float(decoder[f])), prepared[f]["count"],
                                       prepared[f]["depth"]) for f in active], depth)
    return dict(active=active, columns=columns, roots=[item["root"] for item in columns],
                metadata=metadata)


def prepare_dictionary(archive: TreeArchive, codes: list[int], values: list[list[int]]) -> list[dict]:
    return [dict(code=code, **copy_sums(archive, values, [int(c == code) for c in codes]))
            for code in sorted(set(codes) - {0})]


def decode_dictionary(archive: TreeArchive, compiled: dict, prepared: list[dict],
                      request: int, mass: dict, book) -> dict:
    weights = [book.quantize(Fraction(from_bf16(compiled["representatives"][item["code"]])) *
                             power_of_two(-request)) for item in prepared]
    active = [i for i, weight in enumerate(weights) if weight and prepared[i]["count"]]
    coefficients = [word32(float(weights[i])) for i in active]
    columns, depth = [], 0
    for column in range(len(prepared[0]["roots"])):
        products, product_id = archive.multiply(coefficients, [prepared[i]["roots"][column] for i in active])
        root, tree_id, depth = archive.tree(products)
        columns.append(dict(product=product_id, tree=tree_id, root=root))
    metadata = feature_metadata(mass, [(word32(float(weights[i])), prepared[i]["count"],
                                       prepared[i]["depth"]) for i in active], depth,
                                general_products=True)
    return dict(active=active, columns=columns, roots=[item["root"] for item in columns],
                metadata=metadata)


def _context(mass: dict, trace: WordTrace, kind: str, a: int, b: int, **extra) -> dict:
    return dict(book=mass["book"], epoch=mass["epoch"], mass_integer=mass["integer"],
                kind=kind, a=a, b=b, operations=trace.operations, **extra)


def repair_metadata(previous: dict, previous_mass: dict, mass: dict,
                    corrections: list[int], depth: int) -> dict:
    """Evaluate the signed bound, paying for nonternary headroom products."""
    trace = WordTrace()
    gamma = gamma_constant(depth)
    absolute = sum(map(abs, corrections))
    ternary = all(abs(value) <= 1 for value in corrections)
    gamma_source = gamma
    source_b = 0
    one_plus_gamma = trace.up("add", ONE, gamma)
    if not ternary:
        gamma_source = trace.up("add", trace.up("mul", trace.up("add", ONE, UNIT_ROUNDOFF), gamma),
                                UNIT_ROUNDOFF)
        source_b = trace.up("mul", one_plus_gamma,
                            trace.up("mul", upward_constant(Fraction(len(corrections))), MIN_SUBNORMAL))
    source_a = trace.up("mul", gamma_source, upward_constant(Fraction(absolute)))
    half, half_quantum = word32(0.5), word32(2**-18)
    one_plus_u = trace.up("add", ONE, UNIT_ROUNDOFF)
    propagated_a = trace.up("add", trace.up("mul", half, previous["a"]),
                            trace.up("mul", half_quantum, source_a))
    old_magnitude = trace.up("add", trace.up("mul", half, previous_mass["upper"]),
                            trace.up("mul", half_quantum, upward_constant(Fraction(absolute))))
    a = trace.up("add", trace.up("mul", one_plus_u, propagated_a),
                 trace.up("mul", UNIT_ROUNDOFF, old_magnitude))
    b = trace.up("mul", one_plus_u,
                 trace.up("add", trace.up("add", trace.up("mul", half, previous["b"]),
                                           trace.up("mul", half_quantum, source_b)),
                          trace.up("mul", word32(2.0), MIN_SUBNORMAL)))
    return _context(mass, trace, "signed-repair", a, b, absolute_units=absolute,
                    correction_count=len(corrections), ternary=ternary, depth=depth)


def signed_repair(archive: TreeArchive, previous_roots: list[int], previous_metadata: dict,
                  previous_mass: dict, mass: dict, previous_weights: list[Fraction],
                  weights: list[Fraction], values: list[list[int]]) -> dict:
    corrections = [(new - old / 2) * 2**18
                   for old, new in zip(previous_weights, weights, strict=True)]
    if any(value.denominator != 1 for value in corrections):
        raise ValueError("A declared signed correction is not on its half-quantum lattice")
    indices = [i for i, value in enumerate(corrections) if value]
    units = [int(corrections[i]) for i in indices]
    selected = [values[i] for i in indices]
    if selected:
        sums = weighted_sums(archive, selected, list(map(Fraction, units)))
    else:
        trees = [archive.tree([]) for _ in range(len(values[0]))]
        sums = dict(count=0, depth=0, columns=[], roots=[item[0] for item in trees],
                    empty_trees=[item[1] for item in trees])
    trace, roots = WordTrace(), []
    for old, correction in zip(previous_roots, sums["roots"], strict=True):
        halved = trace.binary("mul", old, word32(0.5))
        changed = trace.binary("mul", word32(2**-18), correction)
        roots.append(trace.binary("add", halved, changed))
    metadata = repair_metadata(previous_metadata, previous_mass, mass, units, sums["depth"])
    return dict(indices=indices, units=units, sums=sums, roots=roots,
                operations=trace.operations, metadata=metadata)


def proportional(roots: list[int], initial_metadata: dict, initial_weights: list[Fraction],
                 weights: list[Fraction], request: int, mass: dict) -> dict:
    scale = power_of_two(-request)
    mismatch = sum((abs(new - old * scale)
                    for old, new in zip(initial_weights, weights, strict=True)), Fraction(0))
    trace = WordTrace()
    scale_word = word32(float(scale))
    outputs = [trace.binary("mul", root, scale_word) for root in roots]
    bound_trace = WordTrace()
    a = bound_trace.up("add", bound_trace.up("mul", scale_word, initial_metadata["a"]),
                       upward_constant(mismatch))
    b = bound_trace.up("add", bound_trace.up("mul", scale_word, initial_metadata["b"]), MIN_SUBNORMAL)
    metadata = _context(mass, bound_trace, "proportional-no-repair", a, b,
                        exact_coefficient_mismatch=str(mismatch), request=request)
    return dict(roots=outputs, operations=trace.operations, metadata=metadata)
