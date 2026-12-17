"""Equivalent horizontal lowerings on matched SANA learned fragments."""

from collections import defaultdict
from fractions import Fraction
from itertools import product
from zipfile import ZipFile

from contrast_operand_lowering import (
    INPUT, KERNEL_X2, MODES, RIGHT_MINUS_LEFT, Term, arithmetic, dot, exact, term_plan,
)
from contrast_operand_error_bound import bound, verify
from paired_convolution_lowering import OUTPUT, two_axes
from sana_preparation_cut import archive_path, lineages, load_protocol, read_array, spatial_kernel


def dyadic(values):
    fractions = tuple(map(Fraction, values))
    denominator = max(value.denominator for value in fractions)
    assert denominator & (denominator - 1) == 0
    return (tuple(int(value * denominator) for value in fractions), 1 - denominator.bit_length())


def patches_and_weights(item, positions):
    with ZipFile(archive_path(item["weights"])) as saved:
        _, channels = read_array(saved, "channel_indices", "<i8")
        _, output = read_array(saved, "output_indices", "<i8")
        _, codes = read_array(saved, "spatial8_codes", "<i2")
        _, steps = read_array(saved, "spatial8_steps", "<f4")
    with ZipFile(archive_path(item["capture"])) as captured:
        shape, activations = read_array(captured, "patches", "<f4")
    assert shape[-2:] == (6, 6)
    groups = defaultdict(list)
    for slot, out in enumerate(output):
        groups[out].append(slot)
    chosen = sorted(groups, key=lambda out: (-len(groups[out]), out))[:4]
    for out, position in product(chosen, positions):
        slots = groups[out]
        filters = tuple(Fraction(value) * Fraction(steps[slot])
                        for slot in slots for value in spatial_kernel(codes, slot)[0])
        kernel, weight_unit = dyadic(filters)
        X, activation_unit = dyadic(
            activations[(position * shape[1] + channels[slot]) * 36 + y * 6 + x]
            for slot in slots for y, x in product(range(4), repeat=2))
        yield out, position, len(slots), X, kernel, activation_unit, weight_unit


def matrix(values, size):
    return tuple(tuple(values[i:i + size]) for i in range(0, len(values), size))


def reference(patches, weights, row):
    results = []
    for side in range(2):
        results.append(sum(patch[row + y][side + x] * kernel[y][x]
                           for patch, kernel in zip(patches, weights, strict=True)
                           for y, x in product(range(3), repeat=2)))
    return 4 * (results[1] - results[0])


def spatial_terms(patches, weights, row, mode):
    if mode != "winograd":
        inputs = tuple(tuple(patch[row + dy][x] for patch in patches for dy in range(3)) for x in range(4))
        filters = tuple(tuple(kernel[dy][x] for kernel in weights for dy in range(3)) for x in range(3))
        return tuple(Term(item.source, item.filter, 2 * item.coefficient)
                     for item in term_plan(mode, inputs, filters))

    transforms = [two_axes(INPUT, patch) for patch in patches]
    prepared = [two_axes(KERNEL_X2, kernel) for kernel in weights]
    values = []
    for y, x in product(range(4), repeat=2):
        sign = OUTPUT[row][y] * RIGHT_MINUS_LEFT[x]
        if sign:
            values.append(Term(tuple(tile[y][x] for tile in transforms),
                               tuple(kernel[y][x] for kernel in prepared), sign))
    return tuple(values)


def evaluate(patch, filters, source_unit, weight_unit):
    patches = tuple(matrix(patch[i:i + 16], 4) for i in range(0, len(patch), 16))
    weights = tuple(matrix(filters[i:i + 9], 3) for i in range(0, len(filters), 9))
    truth = tuple(reference(patches, weights, row) for row in range(2))
    results = {}
    peak = max(map(abs, truth))
    for mode in MODES:
        terms = tuple(spatial_terms(patches, weights, row, mode) for row in range(2))
        assert tuple(exact(row) for row in terms) == truth
        outcomes = {}
        for label, inputs, dst, bf16 in (
                ("bf16-preparation", None, None, source_unit),
                ("int8-exact-filter", 8, None, None),
                ("int4-exact-filter", 4, None, None),
                ("int8-w8", 8, 8, None),
                ("int4-w8", 4, 8, None)):
            estimates = tuple(arithmetic(row, 256, inputs, dst, source_unit + weight_unit, bf16)
                              for row in terms)
            err = sum((x["exact"] - y)**2 for x, y in zip(estimates, truth, strict=True))
            fp = sum((x["fp32"] - y)**2 for x, y in zip(estimates, truth, strict=True))
            limits = tuple(bound(row, 256, inputs, dst, source_unit + weight_unit, bf16) for row in terms)
            for row, limit, computed in zip(terms, limits, estimates, strict=True):
                verify(row, limit, computed)
            signed = max(max(abs(item["lower"]), abs(item["upper"])) + item["roundoff"] for item in limits)
            symmetric = max(item["absolute"] + item["roundoff"] for item in limits)
            realized = max(abs(x["fp32"] - y) for x, y in zip(estimates, truth, strict=True))
            outcomes[label] = dict(sse=err, sse_fp32=fp, signed_radius=signed,
                                   symmetric_radius=symmetric, actual_peak_error=realized)
            assert all(realized <= bound for bound in (signed, symmetric))
            outcomes[label]["absolute_budget_pass"] = {
                str(divisor): dict(realized=divisor * realized <= peak,
                                   signed=divisor * signed <= peak,
                                   joint=divisor * min(signed, symmetric) <= peak)
                for divisor in (8, 16, 32, 64)
            }
        results[mode] = outcomes
    return dict(reference_energy=dot(truth, truth), reference_unit=source_unit + weight_unit - 2, results=results)


def study():
    protocol = load_protocol()
    sources = lineages(protocol)
    results = []
    for item in protocol["archives"]:
        index = item["operator"]
        for out, patch_index, channels, patch, kernel, source_unit, weight_unit in patches_and_weights(
                item, protocol["patches"]):
            result = evaluate(patch, kernel, source_unit, weight_unit)
            results.append(dict(operator=index, layer=sources[index], output=out, patch=patch_index,
                                matched_channels=channels, **result))
    assert len(results) == 48
    return results
