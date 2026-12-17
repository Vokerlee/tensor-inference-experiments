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
WEIGHT_SHIFTS = tuple(int(y in (0, 3)) + int(x in (0, 3)) for y, x in product(range(4), repeat=2))
FANS = tuple(tuple(i for i in range(16) if v[i // 4] * h[i % 4]) for v, h in product(AT, repeat=2))


def distances(n, fans, span):
    inf = span * n + 1
    steps = [[0 if i == j else inf for j in range(n)] for i in range(n)]
    for fan in fans:
        for i, j in product(fan, repeat=2):
            if i != j:
                steps[i][j] = span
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
            for bits in protocol["widths"]:
                lower = [peak_header(p >> OPERAND_SHIFT, bits) for p in peaks]
                reference = project(original, lower, bits, "winograd")
                assert project(recoded, lower, bits, "winograd", WEIGHT_SHIFTS)["exact"] == reference["exact"]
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
            yield dict(key=key, cases=records)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    checked = controls()
    graphs = {span: distances(16, FANS, span) for span in WIDTHS}
    rows = list(run(json.loads(raw), graphs))
    data = dict(protocol_sha256=sha256(raw).hexdigest(), checked_graph_cases=checked, rows=rows,
                summary=summarize(rows))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "receiver-exponent-graph.json.gz").write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    print(checked, len(rows), flush=True)


if __name__ == "__main__":
    main()
