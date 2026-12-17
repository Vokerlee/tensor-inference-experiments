"""Price equivalent im2col and F(2,3) weight representations on frozen arrays."""

from collections import Counter, OrderedDict
from itertools import product
from math import ceil

from contrast_operand_lowering import KERNEL_X2
from learned_wan_receiver_admission import LANES, SOURCE_UNIT, read_npz, wan_weights
from shared_spatial_weight_basis import BASIS, direct, packed, signed_width, spatial, square, weight_codes
from struct import unpack


FRAMES = 3
OUTPUTS = 128
COEFFICIENTS = LANES * OUTPUTS
SCALE_BYTES = 4 * OUTPUTS
PLANE_BYTES = COEFFICIENTS + SCALE_BYTES
OPERAND_BYTES = 2 * 1024**2
LHS_AND_STAGING = 64 * 1024 + PLANE_BYTES
BACKING_BYTES_PER_TICK = 4096
CORNERS = {0: 0, 3: 2, 12: 6, 15: 8}


def layout(values, unit):
    widths = [signed_width(packed(row, unit)[0]) for row in values]
    return dict(widths=dict(sorted(Counter(widths).items())), plane_width=max(widths),
                uniform_bytes=COEFFICIENTS * max(widths) // 8 + SCALE_BYTES,
                lane_packed_lower_bytes=LANES * sum(widths) // 8 + SCALE_BYTES)


def learned_bank(blob):
    raw, unit = wan_weights(blob, OUTPUTS)
    _, encoded_exponents = read_npz(blob, "exponents")
    exponents = unpack("<2304i", encoded_exponents)
    exponent_span = [max(values) - min(values) for out in range(OUTPUTS)
                     for values in [exponents[out::256]]]
    entries = {}
    aliases = {}
    for frame in range(FRAMES):
        blocks = raw[frame * 9:(frame + 1) * 9]
        h_lanes, w_lanes = [[] for _ in range(9)], [[] for _ in range(16)]
        for filters in zip(*blocks, strict=True):
            basis_rows, winograd_rows = [], []
            for weights in zip(*filters, strict=True):
                basis = square(BASIS, weights)
                assert direct(basis) == weights
                transformed = spatial(basis)
                assert transformed == square(KERNEL_X2, weights)
                basis_rows.append(basis)
                winograd_rows.append(transformed)
            for column, aligned in zip(h_lanes, zip(*basis_rows, strict=True), strict=True):
                column.append(aligned)
            for column, aligned in zip(w_lanes, zip(*winograd_rows, strict=True), strict=True):
                column.append(aligned)
        for plane, rows in enumerate(h_lanes):
            entries[(frame, plane)] = layout(rows, unit)
        for corner, tap in CORNERS.items():
            raw_codes = tuple(tuple(value >> (SOURCE_UNIT + exponents[tap * 256 + out] - unit)
                                    for value in row) for out, row in enumerate(blocks[tap]))
            reencoded = tuple(weight_codes(row) for row in w_lanes[corner])
            same_codes = all(a == b for a, (b, _) in zip(raw_codes, reencoded, strict=True))
            same_values = all(all((c << step) == 4 * v for c, v in zip(codes, raw_row, strict=True))
                              for (codes, step), raw_row in zip(reencoded, blocks[tap], strict=True))
            aliases[(frame, corner)] = dict(same_codes=same_codes, same_values=same_values)
    return entries, aliases, dict(sorted(Counter(exponent_span).items()))


def axis(kind, index, line):
    if kind == "raw-to-winograd":
        if index in (0, 3):
            return ("shift", 1, line(0 if index == 0 else 2))
        return ("add" if index == 1 else "sub", ("add", line(0), line(2)), line(1))
    if kind == "basis-to-direct":
        if index == 1:
            return line(1)
        return ("shift", -1, ("add" if index == 0 else "sub", line(0), line(2)))
    assert kind == "basis-to-winograd"
    return ("add" if index < 2 else "sub", line(0), line((2, 1, 1, 2)[index]))


def evaluate_tree(code, values):
    kind, *args = code
    if kind == "load":
        return values[args[0]]
    if kind == "shift":
        return (evaluate_tree(args[1], values) * 2 ** args[0]
                if args[0] > 0 else evaluate_tree(args[1], values) // 2)
    a, b = map(lambda value: evaluate_tree(value, values), args)
    return a + b if kind == "add" else a - b


def expression(kind, plane, transpose=False):
    width = 3 if kind == "basis-to-direct" else 4
    y, x = divmod(plane, width)
    if transpose:
        return axis(kind, y, lambda k: axis(kind, x, lambda j: ("load", 3 * k + j)))
    return axis(kind, x, lambda k: axis(kind, y, lambda j: ("load", 3 * j + k)))


def resources(kind, planes, bytes_by_plane, transpose):
    seen = set()
    def visit(node):
        if node in seen:
            return
        seen.add(node)
        for value in node[1:]:
            if isinstance(value, tuple):
                visit(value)
    for plane in planes:
        visit(expression(kind, plane, transpose))
    return dict(adds=COEFFICIENTS * sum(node[0] in ("add", "sub") for node in seen),
                shifts=COEFFICIENTS * sum(node[0] == "shift" for node in seen),
                source_bytes=sum(bytes_by_plane[node[1]] for node in seen if node[0] == "load"),
                packed=COEFFICIENTS * len(planes))


def control_trees():
    raw = (-128, 105, -11, 6, 7, 8, 29, -7, 127)
    basis = square(BASIS, raw)
    wino = square(KERNEL_X2, raw)
    scenarios = (("raw-to-winograd", raw, wino), ("basis-to-winograd", basis, wino),
                 ("basis-to-direct", basis, raw))
    for (kind, source, expected), transpose in product(scenarios, (False, True)):
        assert tuple(evaluate_tree(expression(kind, i, transpose), source)
                     for i in range(len(expected))) == expected
    for (kind, _, output), (adds, shifts) in zip(scenarios, ((21, 14), (28, 0), (12, 12)), strict=True):
        usage = resources(kind, range(len(output)), [PLANE_BYTES] * 9, False)
        assert usage["adds"] == adds * COEFFICIENTS and usage["shifts"] == shifts * COEFFICIENTS


def trace(modes, strategy, capacity, basis, aliases):
    if strategy == "independent":
        backing = {}
    elif strategy == "raw":
        backing = dict.fromkeys(basis, PLANE_BYTES)
    else:
        backing = {key: value["uniform_bytes"] for key, value in basis.items()}
    resident = sum(backing.values())
    if resident > capacity:
        return None
    cache_planes = (capacity - resident) // PLANE_BYTES
    cache = OrderedDict()
    usage = Counter(dict(backing_bytes=resident, resident_bytes=resident,
                         cache_planes=cache_planes))
    for mode in modes:
        usage["array_issues"] += 108 if mode == "direct" else 48
        for frame in range(FRAMES):
            misses = []
            for i in range(9 if mode == "direct" else 16):
                if strategy == "raw" and mode == "direct":
                    usage["local_direct_bytes"] += PLANE_BYTES
                    continue
                if mode == "winograd" and (frame, i) in aliases and aliases[frame, i]["same_values"]:
                    if strategy == "raw":
                        usage["local_direct_bytes"] += PLANE_BYTES
                        continue
                    key = ("direct", frame, CORNERS[i]) if strategy == "independent" else (mode, frame, i)
                else:
                    key = (mode, frame, i)
                if key in cache:
                    cache.move_to_end(key)
                    continue
                misses.append(i)
                if cache_planes:
                    cache[key] = None
                    if len(cache) > cache_planes:
                        cache.popitem(last=False)
            if strategy == "independent":
                usage["backing_bytes"] += PLANE_BYTES * len(misses)
                continue
            if not misses:
                continue
            if strategy == "raw":
                kind = "raw-to-winograd"
            else:
                kind = "basis-to-winograd" if mode == "winograd" else "basis-to-direct"
            byte_sizes = [backing[frame, plane] for plane in range(9)]
            # Choose one shared separable axis order for the missing planes.
            candidates = [resources(kind, misses, byte_sizes, transpose) for transpose in (False, True)]
            choice = min(candidates, key=lambda x: (x["adds"], x["source_bytes"], x["shifts"]))
            usage.update(choice)
            usage["generated_planes"] += len(misses)
    return dict(usage)


def compare(basis, aliases):
    schedules = {
        "direct": ["direct"] * 8,
        "winograd": ["winograd"] * 8,
        "alternating": ["direct", "winograd"] * 4,
        "blocked": ["direct"] * 4 + ["winograd"] * 4,
    }
    strategies = ("independent", "raw", "basis")
    result = []
    for (name, modes), capacity in product(schedules.items(), (1024**2, 1536 * 1024, OPERAND_BYTES - LHS_AND_STAGING)):
        row = dict(schedule=name, bytes_available=capacity)
        for key in strategies:
            row[key] = trace(modes, key, capacity, basis, aliases)
        winners = {}
        for rate in (128, 1024, 4096):
            def estimate(value):
                # Optimistic disjoint resources. Costs are coordinates, not chip timing.
                return max(value["array_issues"], ceil(value["backing_bytes"] / BACKING_BYTES_PER_TICK),
                           ceil(sum(value.get(k, 0) for k in ("adds", "shifts", "packed")) / rate))
            winners[rate] = {key: estimate(row[key]) for key in strategies if row[key] is not None}
        row["optimistic_ticks"] = winners
        result.append(row)
    return result
