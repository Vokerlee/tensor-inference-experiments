"""Constrain combined activation and weight shifts on each inverse support."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from bf16_common_lattice import grouped
from conv_budgeted_issues import AT, LANES, blocks, weights
from conv_relative_sign_ranges import OPERAND_SHIFT, PROTOCOL, add_projection, peak_header, spatial_energies
from conv_scale_window import HEADER_BITS, TAG_BITS, encoded_window, project


WIDTHS = (1, 2, 3)
ACCUMULATOR_BITS = (22, 23, 24)
WEIGHT_SHIFTS = tuple(int(y in (0, 3)) + int(x in (0, 3)) for y, x in product(range(4), repeat=2))
FANS = tuple(tuple(i for i in range(16) if v[i // 4] * h[i % 4]) for v, h in product(AT, repeat=2))


def distances(n, fans, span):
    spans = [span] * len(fans) if isinstance(span, int) else span
    inf = max(spans) * n + 1
    steps = [[0 if i == j else inf for j in range(n)] for i in range(n)]
    for fan, cap in zip(fans, spans, strict=True):
        for i, j in product(fan, repeat=2):
            if i != j:
                steps[i][j] = min(steps[i][j], cap)
    for k in range(n):
        for i, j in product(range(n), repeat=2):
            steps[i][j] = min(steps[i][j], steps[i][k] + steps[k][j])
    return steps, inf


def graph_floor(lower, graph):
    steps, inf = graph
    return [max(x - d for x, d in zip(lower, row, strict=True) if d < inf) for row in steps]


def spread(headers, support):
    local = [headers[j] for j in support]
    return max(local) - min(local)


def weight_recode(packets):
    result = []
    for (row, filters, mask), shift in zip(packets, WEIGHT_SHIFTS, strict=True):
        assert all(w % (1 << shift) == 0 for filt in filters for w in filt)
        result.append((row, [[w >> shift for w in filt] for filt in filters], mask))
    return result


def codec_bytes(headers):
    _, escapes, _ = encoded_window(headers)
    raw = HEADER_BITS * len(headers)
    delta = HEADER_BITS * (1 + escapes) + TAG_BITS * len(headers)
    return (1 + min(raw, delta) + 7) // 8


def controls():
    count = 0
    fans = ((0, 1), (1, 2))
    for cap in (0, 1, 2):
        steps = distances(3, fans, cap)
        for lower in product(range(3), repeat=3):
            exact = graph_floor(lower, steps)
            legal = [vec for vec in product(range(3), repeat=3)
                     if all(x >= y for x, y in zip(vec, lower, strict=True))
                     and all(spread(vec, fan) <= cap for fan in fans)]
            assert exact == [min(vec[i] for vec in legal) for i in range(3)]
            count += 1
    steps, _ = distances(16, FANS, 2)
    assert steps[0][15] == 4 and steps[0][5] == 2
    return count


def profiles(lower, graph, span):
    physical = [x + w for x, w in zip(lower, WEIGHT_SHIFTS, strict=True)]
    activation = [max(h, max(lower) - span) for h in lower]
    whole_physical = [max(h, max(physical) - span) for h in physical]
    fan_physical = graph_floor(physical, graph)
    assert all(spread(fan_physical, fan) <= span for fan in FANS)
    assert all(h <= g <= t for h, g, t in zip(physical, fan_physical, whole_physical, strict=True))
    return {"activation_tile": activation,
            "physical_tile": [x - w for x, w in zip(whole_physical, WEIGHT_SHIFTS, strict=True)],
            "physical_fans": [x - w for x, w in zip(fan_physical, WEIGHT_SHIFTS, strict=True)]}


def compiled_spans(recoded, bits, signed_width):
    limit = (1 << (signed_width - 1)) - 1
    codes = (1 << (bits - 1)) - 1
    weight_norms = [[sum(map(abs, lane)) for lane in kernels] for _, kernels, _ in recoded]
    spans = []
    for fan in FANS:
        norm = codes * max(sum(weight_norms[index][lane] for index in fan) for lane in range(4))
        if norm > limit:
            return None
        spans.append((limit // norm).bit_length() - 1 if norm else 256)
    return spans


def minimal_fan_floor(lower, fan, weights_by_lane, limit):
    def worst(floor):
        return max(sum(bounds[i] << max(0, lower[i] - floor) for i in fan) for bounds in weights_by_lane)

    lo, hi = min(lower[i] for i in fan), max(lower[i] for i in fan)
    if worst(hi) > limit:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if worst(mid) <= limit:
            hi = mid
        else:
            lo = mid + 1
    return lo


def direct_width_floor(lower, fans, weights_by_lane, signed_width):
    """Find the least admissible physical exponents under shared fan lattices."""
    limit = (1 << (signed_width - 1)) - 1
    current = list(lower)
    rounds = 0
    while True:
        previous = current.copy()
        for fan in fans:
            floor = minimal_fan_floor(current, fan, weights_by_lane, limit)
            if floor is None:
                return None, rounds
            for i in fan:
                current[i] = max(current[i], floor)
        rounds += 1
        if current == previous:
            return current, rounds


def width_cases(recoded, lower, bits, wide):
    physical = [a + w for a, w in zip(lower, WEIGHT_SHIFTS, strict=True)]
    code = (1 << (bits - 1)) - 1
    weights_by_lane = [[code * sum(map(abs, lane)) for lane in kernels] for _, kernels, _ in recoded]
    weights_by_lane = list(zip(*weights_by_lane, strict=True))
    for width in ACCUMULATOR_BITS:
        spans = compiled_spans(recoded, bits, width)
        if spans is None:
            continue
        joint = graph_floor(physical, distances(16, FANS, spans))
        tile_floor = max(physical) - min(spans)
        tiled = [max(h, tile_floor) for h in physical]
        assert all(g <= t for g, t in zip(joint, tiled, strict=True))
        direct, rounds = direct_width_floor(physical, FANS, weights_by_lane, width)
        assert direct is not None and all(d <= g for d, g in zip(direct, joint, strict=True))
        for mode, chosen in (("physical_tile", tiled), ("physical_fans", joint), ("exact_width", direct)):
            if mode != "exact_width":
                assert all(spread(chosen, fan) <= cap for fan, cap in zip(FANS, spans, strict=True))
            exponents = [e - w for e, w in zip(chosen, WEIGHT_SHIFTS, strict=True)]
            result = project(recoded, exponents, bits, "winograd", WEIGHT_SHIFTS)
            assert result["widths"]["fan_floor"][-1] <= width
            error = [x - y for x, y in zip(result["local"], wide, strict=True)]
            yield dict(bits=bits, width=width, mode=mode, spans=spans, headers=exponents, lower=lower,
                       metadata=codec_bytes(exponents), bound=result["widths"]["fan_floor"][-1],
                       rounds=rounds if mode == "exact_width" else 0,
                       energies=spatial_energies(wide, error))


def run(protocol, graphs):
    for archive in protocol["archives"]:
        for key, raw in grouped(archive, protocol):
            assert all(v & 65535 == 0 for pair in raw for v in pair)
            pairs = [(a >> 16, b >> 16) for a, b in raw]
            filters = weights(LANES, 4, "signed")
            original = list(blocks(pairs, filters, 4, "winograd"))
            recoded = weight_recode(original)
            wide = [0] * 16
            for packet in original:
                add_projection(wide, *packet)
            peaks = [max(map(abs, row)) for row, _, _ in original]
            assert all(v % (1 << OPERAND_SHIFT) == 0 for v in peaks)
            assert all(peaks), "this replay expects no all-zero plane packets"
            records = []
            width_records = []
            for bits in protocol["widths"]:
                lower = [peak_header(p >> OPERAND_SHIFT, bits) for p in peaks]
                reference = project(original, lower, bits, "winograd")
                assert project(recoded, lower, bits, "winograd", WEIGHT_SHIFTS)["exact"] == reference["exact"]
                width_records.extend(width_cases(recoded, lower, bits, wide))
                for span in WIDTHS:
                    for mode, exponents in profiles(lower, graphs[span], span).items():
                        physical = [e + w for e, w in zip(exponents, WEIGHT_SHIFTS, strict=True)]
                        max_fan = max(spread(physical, support) for support in FANS)
                        result = project(recoded, exponents, bits, "winograd", WEIGHT_SHIFTS)
                        assert result["exact"] == project(original, exponents, bits, "winograd")["exact"]
                        error = [x - y for x, y in zip(result["local"], wide, strict=True)]
                        records.append(dict(bits=bits, span=span, mode=mode, max_fan=max_fan,
                                            global_span=max(physical) - min(physical),
                                            metadata=codec_bytes(exponents), headers=exponents, lower=lower,
                                            widths=result["widths"], energies=spatial_energies(wide, error)))
            yield dict(key=key, cases=records, width_cases=width_records)


def summarize(rows):
    result = {}
    for tile in rows:
        for row in tile["cases"]:
            key = "/".join(str(row[name]) for name in ("bits", "span", "mode"))
            entry = result.setdefault(key, dict(violations=0, width=0, wider=0, metadata=0, precise=0,
                                                energies=[[0, 0] for _ in range(3)]))
            entry["violations"] += row["max_fan"] > row["span"]
            entry["width"] = max(entry["width"], row["widths"]["fan_floor"][-1])
            entry["wider"] += row["global_span"] > row["span"]
            entry["metadata"] += row["metadata"]
            entry["precise"] += sum(a == b for a, b in zip(row["headers"], row["lower"], strict=True))
            for totals, (reference, error) in zip(entry["energies"], row["energies"], strict=True):
                totals[0] += reference
                totals[1] += error
    return result


def summarize_width(rows):
    result = {}
    for tile in rows:
        for row in tile["width_cases"]:
            key = "/".join(str(row[name]) for name in ("bits", "width", "mode"))
            entry = result.setdefault(key, dict(accepted=0, max_bound=0, metadata=0, precise=0, max_rounds=0,
                                                energies=[[0, 0] for _ in range(3)]))
            entry["accepted"] += 1
            entry["max_bound"] = max(entry["max_bound"], row["bound"])
            entry["max_rounds"] = max(entry["max_rounds"], row["rounds"])
            entry["metadata"] += row["metadata"]
            entry["precise"] += sum(a == b for a, b in zip(row["headers"], row["lower"], strict=True))
            for totals, (reference, error) in zip(entry["energies"], row["energies"], strict=True):
                totals[0] += reference
                totals[1] += error
    return result


def width_controls():
    checks = 0
    fans = ((0, 1), (1, 2))
    for lane_bounds in (((1, 3, 2),), ((3, 1, 2), (1, 2, 4))):
        for lower in product(range(3), repeat=3):
            for width in (2, 3, 4, 5):
                feasible = []
                for values in product(range(3), repeat=3):
                    if any(x < y for x, y in zip(values, lower, strict=True)):
                        continue
                    bound = max(sum(b[i] << (values[i] - min(values[j] for j in support)) for i in support)
                                for b in lane_bounds for support in fans)
                    if bound <= (1 << (width - 1)) - 1:
                        feasible.append(values)
                current, _ = direct_width_floor(lower, fans, lane_bounds, width)
                expected = [min(v[i] for v in feasible) for i in range(3)] if feasible else None
                assert current == expected
                checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    checked = controls()
    graphs = {span: distances(16, FANS, span) for span in WIDTHS}
    rows = list(run(json.loads(raw), graphs))
    data = dict(protocol_sha256=sha256(raw).hexdigest(), checked_graph_cases=checked,
                checked_width_cases=width_controls(), rows=rows,
                summary=summarize(rows), width_summary=summarize_width(rows))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "receiver-exponent-graph.json.gz").write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    print(checked, len(rows), flush=True)


if __name__ == "__main__":
    main()
