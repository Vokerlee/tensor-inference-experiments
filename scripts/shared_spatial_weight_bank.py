"""Price equivalent im2col and F(2,3) weight representations on frozen arrays."""

from collections import Counter, OrderedDict, defaultdict, deque
from itertools import product
from math import ceil
from struct import unpack

from contrast_operand_lowering import KERNEL_X2
from learned_wan_receiver_admission import LANES, SOURCE_UNIT, read_npz, wan_weights
from shared_spatial_weight_basis import BASIS, direct, packed, signed_width, spatial, square, weight_codes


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


def tile_requests(modes, strategy, aliases):
    for mode in modes:
        for frame in range(FRAMES):
            keys = []
            for plane in range(9 if mode == "direct" else 16):
                alias = aliases.get((frame, plane), {})
                if strategy == "raw" and (mode == "direct" or alias.get("same_values")):
                    key = None
                elif strategy in ("prebuilt-exact-alias", "prebuilt-code-alias") and mode == "winograd":
                    match = "same_values" if strategy == "prebuilt-exact-alias" else "same_codes"
                    key = ("direct", frame, CORNERS[plane]) if alias.get(match) else (mode, frame, plane)
                else:
                    key = (mode, frame, plane)
                keys.append(key)
            yield mode, frame, keys


def trace(modes, strategy, capacity, basis, aliases, policy):
    if strategy.startswith("prebuilt"):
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
    tiles = list(tile_requests(modes, strategy, aliases))
    future = defaultdict(deque)
    remaining = 0
    for _, _, keys in tiles:
        for key in keys:
            if key is not None:
                future[key].append(remaining)
                remaining += 1
    usage = Counter(dict(backing_bytes=resident, resident_bytes=resident,
                         cache_planes=cache_planes))
    usage["array_issues"] = sum(108 if mode == "direct" else 48 for mode in modes)
    for mode, frame, keys in tiles:
        misses = []
        for plane, key in enumerate(keys):
            if key is None:
                usage["local_direct_bytes"] += PLANE_BYTES
                continue
            future[key].popleft()
            if key in cache:
                cache.move_to_end(key)
                continue
            misses.append(plane)
            if cache_planes:
                cache[key] = None
                if len(cache) > cache_planes:
                    if policy == "lru":
                        cache.popitem(last=False)
                    else:
                        # Staging permits bypass when the missed block is the victim.
                        victim = max(cache, key=lambda x: future[x][0] if future[x] else remaining)
                        del cache[victim]
        if strategy.startswith("prebuilt"):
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
    strategies = ("prebuilt-unaliased", "prebuilt-code-alias", "prebuilt-exact-alias", "raw", "basis")
    capacities = (1024**2, 1536 * 1024, OPERAND_BYTES - LHS_AND_STAGING)
    result = []
    for (name, modes), capacity, policy in product(schedules.items(), capacities, ("lru", "farthest")):
        row = dict(schedule=name, bytes_available=capacity, policy=policy)
        for key in strategies:
            row[key] = trace(modes, key, capacity, basis, aliases, policy)
        row["optimistic_ticks"] = {
            rate: {key: projection(row[key], rate) for key in strategies if row[key] is not None}
            for rate in (128, 1024, 4096)
        }
        result.append(row)
    return result


def projection(counts, rate):
    """Combine declared resource bounds with ideal overlap and no release constraints."""
    preparation = sum(counts.get(k, 0) for k in ("adds", "shifts", "packed"))
    # Before normal array use, only generated operands read a separate source
    # and are written to the staging/cache interface.
    preparation_traffic = counts.get("source_bytes", 0) + PLANE_BYTES * counts.get("generated_planes", 0)
    return max(counts["array_issues"],
               ceil(counts["backing_bytes"] / BACKING_BYTES_PER_TICK),
               ceil(preparation_traffic / 16384),
               ceil(preparation / rate))
