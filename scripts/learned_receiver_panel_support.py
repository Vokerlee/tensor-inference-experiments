"""Matched dense im2col and Winograd demands from frozen learned LTX tiles."""

from collections import Counter
from itertools import product
from math import fsum
from zipfile import ZipFile

from ltx_common_mode_gate import (
    AXIS, ARCHIVE, CAPTURE, INVERSE, NATIVE, NATIVE_CAPTURE, checked_file,
    forward_offsets, load_array, read_files,
)
from receiver_panel_compaction import readout_compaction
from receiver_panel_distance_bound import joint_lower_count
from receiver_panel_support import (
    COMMON, INVERSE as MODEL_AXIS, SUPPORT, bit_union,
    costs, demand, layout, lower_count, panels, winograd_bits,
)


WIDTH = 128
OPERATORS = (0, 1, 11, 12, 22, 23, 33, 34, 44)


def coefficients(row, left, right):
    q = tuple(left * AXIS[0][column] + right * AXIS[1][column] for column in range(4))
    return tuple((4 * i + j, AXIS[row][i] * q[j])
                 for i, j in product(range(4), repeat=2) if AXIS[row][i] * q[j])


RELU_COEFFICIENTS = {(row, left, right): coefficients(row, -int(left), int(right))
                     for row, left, right in product(range(2), (False, True), (False, True))}


def sibling_masks(lanes, mode):
    if mode == "none":
        return (0,) * lanes
    masks = []
    for start in range(0, lanes, WIDTH):
        size = min(WIDTH, lanes - start)
        count = -(-size // 16)
        for i in range(size):
            if mode == "packed":
                native = 1 if i < count else 0
            elif mode == "scattered":
                native = 1 if i % 16 == 0 else 0
            else:
                assert mode == "two-rows"
                native = (1 if i % 16 == 0 else 0) | (4 if i % 16 == 1 else 0)
            masks.append(native)
    return tuple(masks)


def row_common_support(row):
    return SUPPORT[row][0] & COMMON


def inexhaustive_interval(a, b, low, high, margin):
    """Can the common mode affect the output for any enclosed shift?"""
    return not (min(a, b) + low > margin or max(a, b) + high < -margin)


def masks_for_tile(planes, bias, positions, outputs):
    assert AXIS == MODEL_AXIS
    raw = []
    full = []
    sign_sets = []
    max_rounding_error = 0.0
    for channel, values in enumerate(planes):
        base = tuple(fsum([bias[channel], *(values[k] * value for k, value in linear if not (1 << k & COMMON))])
                     for linear in INVERSE)
        common = tuple(fsum(AXIS[row][i] * values[4 * i + 1] for i in range(4)) for row in range(2))
        source = tuple(fsum((value, common[i // 2])) for i, value in enumerate(base))
        array = tuple(outputs[position + 32 * channel] for position in positions)
        envelopes = [128 * 2.0**-24 * fsum((abs(bias[channel]), *(abs(values[k]) for k, _ in terms)))
                     + 128 * 2.0**-149 for terms in INVERSE]
        assert all(abs(a - b) <= limit for a, b, limit in zip(source, array, envelopes, strict=True))
        # A check of the linear forms that implement the selected ReLU
        # branch. Separately rounded archived values can differ.
        signs = tuple(x > 0 for x in source)
        for row in range(2):
            left, right = 2 * row, 2 * row + 1
            floor = max(0.0, source[right]) - max(0.0, source[left])
            l, r = signs[left], signs[right]
            compiled = fsum([bias[channel] * (int(r) - int(l)),
                             *(values[index] * weight for index, weight in RELU_COEFFICIENTS[row, l, r])])
            assert abs(floor - compiled) <= envelopes[left] + envelopes[right]
            actual = max(0.0, array[right]) - max(0.0, array[left])
            max_rounding_error = max(max_rounding_error, abs(compiled - actual))
        raw.append(base)
        full.append(envelopes)
        sign_sets.append(signs)
    return dict(raw=raw, envelope=full, signs=sign_sets, planes=planes, max_rounding_error=max_rounding_error)


def late_panel(tile, ids, siblings, width=WIDTH):
    """Issue only some common planes after the noncommon planes exist."""
    readouts = 0
    for panel in panels(ids, width):
        active = 0
        minima = [min(tile["planes"][lane][plane] for lane in panel) for plane in (1, 5, 9, 13)]
        maxima = [max(tile["planes"][lane][plane] for lane in panel) for plane in (1, 5, 9, 13)]
        for row in range(2):
            weights = AXIS[row]
            low = fsum(min(a * lo, a * hi) for a, lo, hi in zip(weights, minima, maxima, strict=True))
            high = fsum(max(a * lo, a * hi) for a, lo, hi in zip(weights, minima, maxima, strict=True))
            if any(siblings[lane] >> (2 * row) & 3 or inexhaustive_interval(
                    *tile["raw"][lane][2 * row:2 * row + 2], low, high,
                    sum(tile["envelope"][lane][2 * row:2 * row + 2]))
                   for lane in panel):
                active |= row_common_support(row)
        readouts += 12 + active.bit_count()
    return readouts


def summarize(tiles, channels, mode, nonlinear):
    lanes = len(tiles[0]["signs"])
    siblings = sibling_masks(lanes, mode)
    natural = tuple(range(lanes))
    readouts = [tuple(demand(signs if nonlinear else (True,) * 4, siblings[lane])
                      for lane, signs in enumerate(tile["signs"])) for tile in tiles]
    graph = layout((tuple(demand((True,) * 4, item) for item in siblings),))
    first = layout((readouts[0],))
    fixed = layout(readouts)
    policies = (("native", [natural] * len(tiles)), ("graph", [graph] * len(tiles)),
                ("first-tile", [first] * len(tiles)),
                ("cohort", [fixed] * len(tiles)), ("per-tile", [layout((group,)) for group in readouts]))
    cost = {}
    for key, orders in policies:
        accounting = Counter()
        for tile, demands, order in zip(tiles, readouts, orders, strict=True):
            accounting.update(costs(demands, order, WIDTH, channels, 256))
            if nonlinear:
                accounting["partial_interval_planes"] += late_panel(tile, order, siblings)
            accounting["remapped_lanes"] += sum(i != j for i, j in enumerate(order))
        cost[key] = dict(accounting)
    supports = [tuple(winograd_bits(mask) for mask in group) for group in readouts]
    bound = sum(lower_count(bits, WIDTH) for bits in supports)
    co_occurrence = sum(max(lower_count(bits, WIDTH), joint_lower_count(bits, WIDTH)) for bits in supports)
    assert co_occurrence >= bound
    assert all(co_occurrence <= row["winograd_planes"] for row in cost.values())
    assert all(bound <= row["winograd_planes"] for row in cost.values())
    if nonlinear:
        assert all(row["winograd_planes"] <= row["partial_interval_planes"] for row in cost.values())
    return dict(layouts=cost, floor_planes=bound, co_occurrence_floor=co_occurrence, sibling_lanes=sum(bool(x) for x in siblings),
                panels=-(-lanes // WIDTH), tiles=len(tiles), lanes=lanes,
                dense_planes=16 * len(tiles) * -(-lanes // WIDTH),
                compaction={name: readout_compaction(readouts, order, WIDTH, channels)
                            for name, order in (("native", natural), ("cohort", fixed))})


def load_case(operator, encodings, native):
    prefix = f"{CAPTURE}/operator{operator:03d}"
    with ZipFile(checked_file(ARCHIVE, prefix + "-spatial-f2-operands.npz", encodings)) as source:
        (planes, rows, lanes), values = load_array(source, "plane_products", "<f4")
        shape, axis = load_array(source, "inverse_axis", "<f4")
        assert planes == 16 and shape == (2, 4) and tuple(axis) == AXIS[0] + AXIS[1]
    with ZipFile(checked_file(NATIVE, f"{NATIVE_CAPTURE}/call{operator:03d}.npz", native)) as source:
        shape, bias = load_array(source, "bias", "<f4")
        assert shape == (lanes,)
        source_shape, _ = load_array(source, "patches", "<f4")
    with ZipFile(checked_file(ARCHIVE, prefix + "-outputs.npz", encodings)) as source:
        shape, outputs = load_array(source, "spatial-f2__output", "<f4")
        assert shape == (rows // 8, lanes, 2, 4, 4)
    channels = source_shape[1] * 3
    for region in range(min(2, rows // 8)):
        tiles = []
        for tile in range(8):
            row = tile * (rows // 8) + region
            saved = [tuple(values[(plane * rows + row) * lanes + i] for plane in range(16)) for i in range(lanes)]
            left = forward_offsets(lanes, region, tile)
            tiles.append(masks_for_tile(saved, bias, (left, left + 1, left + 4, left + 5), outputs))
        yield dict(operator=operator, region=region, channels=channels,
                   rounding_delta=max(tile["max_rounding_error"] for tile in tiles),
                   cases=[dict(mode=mode, nonlinearity=nonlinear, **summarize(tiles, channels, mode, nonlinear))
                          for mode, nonlinear in product(("none", "packed", "scattered", "two-rows"), (False, True))])


def study():
    checked = 0
    for a, b, low, high in product(range(-3, 4), repeat=4):
        if low > high:
            continue
        if not inexhaustive_interval(a, b, low, high, 0):
            truth = {max(0, b + c) - max(0, a + c) for c in range(low, high + 1)}
            assert len(truth) == 1
        checked += 1
    encoded, native = read_files(ARCHIVE), read_files(NATIVE)
    cases = [row for op in OPERATORS for row in load_case(op, encoded, native)]
    assert len(cases) == 15
    return dict(interval_controls=checked, records=cases)
