"""Compile a declared lossless packing comparison from existing feeder identities.

Only source identities come from Geometry. Its memory words/header/service model
is NOT the proposed 16-byte-record ABI used here. Logical cells are independent
of the BF16K128/FP8K256 array geometry; integer MAC support is not assumed.
"""

from collections import defaultdict, deque

from finite_window_feeder import Geometry

HEADER = 16


def occurrences(height, width, channels, cell):
    if cell not in (128, 256) or channels % cell or min(height, width) < 3:
        raise ValueError("Full aligned128/256 logical cells in valid dense3x3 required")
    geometry = Geometry(height, width, channels, tile=1, packing=2, request_mode="reduction")
    windows = defaultdict(list)
    for item in geometry.work_items():
        native = tuple(dict.fromkeys(word // geometry.cell_words for word in item["words"]))
        if cell == 128:
            windows[item["window"]].append((native, native))
        else:
            if len(native) != 2 or native[0] % 2 or native[1] != native[0] + 1:
                raise ValueError("A256 base must contain two same-pixel native cells")
            windows[item["window"]].append(((native[0] // 2,), native))
    result = []
    for window, items in windows.items():
        groups = [items] if cell == 128 else [items[j:j + 2] for j in range(0, len(items), 2)]
        if cell == 128:
            groups = [[item] for item in items]
        for position, group in enumerate(groups):
            cells = tuple(x for logical, _ in group for x in logical)
            native = tuple(x for _, original in group for x in original)
            result.append(dict(window=window, position=position, cells=list(cells), native_cells=list(native)))
    return result


def choices(pattern, window, position):
    if pattern == "all-merge-a":
        return True, False
    if pattern == "window-swap":
        return window % 2 == 0, window % 2 == 1
    if pattern == "occurrence-cycle":
        eta = (window + 2 * position) % 3 - 1
        return (eta == 1, eta == -1) if eta else (position % 2 == 1,) * 2
    raise ValueError("Unknown frozen policy pair")


def record_id(cell, filler, phases):
    return f"{cell}/{filler}/" + "".join(map(str, phases))


def record_bytes(cell, filler, phases):
    if filler not in ("ones", "zeros") or len(phases) not in (1, 2) or any(u not in (0, 1) for u in phases):
        raise ValueError("One/two admitted phase cells required")
    failed = any(phases) if filler == "ones" else len(phases) == 2 and phases[0] != phases[1]
    return HEADER + cell * len(phases) * (2 if failed else 1)


def parity_witness(weights, count, maximize):
    adjacency = defaultdict(list)
    for a, b, weight in weights:
        if not weight:
            continue
        preferred = int(weight > 0) if maximize else int(weight < 0)
        adjacency[a].append((b, preferred))
        adjacency[b].append((a, preferred))
    result = [None] * count
    for root in range(count):
        if result[root] is not None:
            continue
        result[root] = 0
        queue = deque([root])
        while queue:
            a = queue.popleft()
            for b, preferred in adjacency[a]:
                value = result[a] ^ preferred
                if result[b] is None:
                    result[b] = value
                    queue.append(b)
                elif result[b] != value:
                    return None
    return result


def compile_comparison(items, cell, filler, pattern, count):
    if filler not in ("ones", "zeros"):
        raise ValueError("Unknown source filler contract")
    weights = defaultdict(int)
    support = defaultdict(set)
    kappa = 0
    for item in items:
        if len(item["cells"]) == 1:
            continue
        a, b = item["cells"]
        support[a].add(b)
        support[b].add(a)
        left, right = choices(pattern, item["window"], item["position"])
        eta = int(left) - int(right)
        weights[tuple(sorted((a, b)))] += eta
        kappa -= HEADER * eta
    weights = [[a, b, weight] for (a, b), weight in sorted(weights.items()) if weight]
    factor = cell * (2 if filler == "zeros" else 1)
    return dict(weights=weights, kappa=kappa, factor=factor,
                interval=[kappa + factor * sum(min(w, 0) for _, _, w in weights),
                          kappa + factor * sum(max(w, 0) for _, _, w in weights)],
                lower_witness=parity_witness(weights, count, False),
                upper_witness=parity_witness(weights, count, True),
                pair_quotient_disjoint=all(len(neighbours) <= 1 for neighbours in support.values()))


def point_profile(items, cell, filler, pattern, phases):
    totals = [0, 0]
    actions = []
    for item in items:
        values = tuple(phases[i] for i in item["cells"])
        selected = choices(pattern, item["window"], item["position"])
        pair = []
        for policy, merge in enumerate(selected):
            groups = (values,) if merge or len(values) == 1 else tuple((u,) for u in values)
            totals[policy] += sum(record_bytes(cell, filler, group) for group in groups)
            pair.append([record_id(cell, filler, group) for group in groups])
        actions.append(pair)
    return dict(bytes=totals, difference=totals[0] - totals[1], actions=actions)
