"""Replay Winograd rounding in a shared spatial tile with original weight ranges."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from bf16_common_lattice import grouped
from conv_budgeted_issues import biases, blocks, round_group, weights
from conv_joint_relu import support
from conv_lattice_promotion import raw_integer, source_arrays
from conv_relu_box_limit import load_archives


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-shared-spatial-residual-20261216/protocol.json"
P = ((2, 1, 1, 0), (0, 1, -1, 0), (0, 1, 1, 0), (0, 1, -1, -2))
SITES = tuple(tuple(4 * (y + i) + x + j for i, j in product(range(3), repeat=2))
              for y, x in product(range(2), repeat=2))
SCOPES = ("relu", "threshold")


def archive(specification, name):
    payload = (ROOT / specification[name]).read_bytes()
    assert sha256(payload).hexdigest() == specification[f"{name}_sha256"]
    return payload


def load(spec):
    source, cases, saved = load_archives(json.loads(archive(spec, "box_protocol")))
    with zipfile.ZipFile(BytesIO(archive(spec, "box_evidence"))) as box:
        roots = json.loads(gzip.decompress(box.read("certificates.json.gz")))
    assert roots["protocol_sha256"] == spec["box_protocol_sha256"]
    return source, cases, saved, roots["certificates"]


def original_ranges(filters, channels, outputs, size):
    result = []
    for output in range(outputs):
        bounds = []
        for tap in range(9):
            groups = []
            for start in range(0, channels, size):
                slab = [filters[output * channels + lane][tap] for lane in range(start, start + size)]
                groups.append((min(slab), max(slab)))
            bounds.append(groups)
        result.append(bounds)
    return result


def prepared_admissions(case, prior, root, group):
    view = next(item for item in prior["views"] if item["group"] == group)
    continuous = {scope: selected["joint"] for scope, selected in view["selected"].items()}
    for record in root:
        if "bound" not in record:
            continue
        bound = Fraction(*record["bound"])
        for scope in continuous:
            receiver, denominator = scope.split("/")
            if receiver == record["receiver"] and bound * int(denominator) <= case["amplitude"]:
                continuous[scope] = max(continuous[scope], record["prefix"])
    return view, continuous


def reductions(row, residual, size, denominator):
    """Produce scaled absolute/signed sums in both ReLU direction families."""
    result = []
    for start in range(0, len(row), size):
        x = row[start:start + size]
        e = residual[start:start + size]
        sx, se = sum(x), sum(e)
        ae = sum(map(abs, e))
        ax = sum(map(abs, x))
        positive = [(denominator * se, denominator * ae)]
        negative = [(-denominator * se, denominator * ae)]
        for n in range(1, denominator + 1):
            values = [n * a + denominator * b for a, b in zip(x, e, strict=True)]
            positive.append((n * sx + denominator * se, sum(map(abs, values))))
        for n in range(1, denominator):
            values = [n * a - (denominator - n) * b for a, b in zip(x, e, strict=True)]
            negative.append((n * sx - (denominator - n) * se, sum(map(abs, values))))
        negative.append((denominator * sx, denominator * ax))
        result.append((positive, negative))
    return result


def support_grid(row, idx, preactivation_biases, ranges, denominator):
    bounds = {name: 0 for name in SCOPES}
    for output, weights_at_taps in enumerate(ranges):
        for site, pixels in enumerate(SITES):
            destination = output * 4 + site
            positive, negative = ([0] * (denominator + 1) for _ in range(2))
            for pixel, slabs in zip(pixels, weights_at_taps, strict=True):
                for (p, m), (low, high) in zip(row[pixel], slabs, strict=True):
                    for step in range(denominator + 1):
                        positive[step] += support(*p[step], low, high, 1)
                        negative[step] += support(*m[step], low, high, 1)
            for name in SCOPES:
                bias = preactivation_biases[name][destination]
                upper = max(0, min(value + n * bias for n, value in enumerate(positive)),
                            min(value + n * bias for n, value in enumerate(negative)))
                bounds[name] = max(bounds[name], upper)
    return [(name, idx, bounds[name]) for name in SCOPES]


def spatial_box(case, inputs, packets, ranges, size, denominator):
    residual = [[0] * len(inputs[0]) for _ in range(16)]
    row = [reductions(value, residual[site], size, denominator) for site, value in enumerate(inputs)]
    biases_for_case = biases(case["reference"])
    result = support_grid(row, 0, biases_for_case, ranges, denominator)
    for count, packet in enumerate(case["order"], 1):
        a, b = divmod(packet, 4)
        for pixel in range(16):
            y, x = divmod(pixel, 4)
            gain = P[y][a] * P[x][b]
            if gain:
                residual[pixel] = [r + gain * e
                                   for r, e in zip(residual[pixel], packets[packet], strict=True)]
                row[pixel] = reductions(inputs[pixel], residual[pixel], size, denominator)
        result.extend(support_grid(row, count, biases_for_case, ranges, denominator))
    return result


def direct_copy_counts(case, packets):
    # Each source pixel appears in one or more distinct tap/window blocks.
    groups = [[] for _ in range(16)]
    for site, pixels in enumerate(SITES):
        for tap, pixel in enumerate(pixels):
            groups[pixel].append(9 * site + tap)
    zero = [0] * len(packets[0])
    active = [zero for _ in packets]
    counts = [0]
    for packet in case["order"]:
        active[packet] = packets[packet]
        counts.append(sum(
            any(active[item] != active[copies[0]] for item in copies[1:])
            for copies in groups
        ))
    return counts


def evaluate(case, prior, box, raw, source, spec):
    fields = ("key", "path", "family", "bits")
    assert all(case[key] == prior[key] for key in fields)
    size = spec["range_lanes"]
    denominator = spec["direction_denominator"]
    view, prepared = prepared_admissions(case, prior, box, size)
    outputs = source["active_outputs"]
    channels = len(raw) // 8
    filters = weights(channels, outputs, case["family"])
    packets = [round_group(row, case["bits"])[1]
               for row, _, _ in blocks(raw, filters, outputs, case["path"])]
    if case["path"] == "im2col":
        native = [(row["receiver"], row["prefix"], row["bounds"][2]) for row in view["stats"]]
        inconsistent = direct_copy_counts(case, packets)
    else:
        tiles = [[4 * (raw_integer(value) << 15) for value in row] for row in source_arrays(raw)]
        inputs = list(zip(*tiles, strict=True))
        bounds = original_ranges(filters, channels, outputs, size)
        native = spatial_box(case, inputs, packets, bounds, size, denominator)
        inconsistent = []
    observed = {(row["receiver"], row["prefix"]): row["bounds"][3] for row in view["stats"]}
    assert all(value >= observed[name, prefix] for name, prefix, value in native)
    selected = {}
    for scope, counts in view["selected"].items():
        name, budget = scope.split("/")
        spatial = max(step for receiver, step, value in native
                      if receiver == name and value * int(budget) <= case["amplitude"] * denominator)
        selected[scope] = dict(grid=counts["joint"], prepared=prepared[scope], spatial=spatial,
                               either=max(spatial, prepared[scope]), realized=counts["realized"])
    return {**{key: case[key] for key in fields}, "bounds": native, "selected": selected,
            "inconsistent": inconsistent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    source, cases, prior, box = load(spec)
    raw = {key: [(a >> 16, b >> 16) for a, b in values]
           for capture in source["archives"] for key, values in grouped(capture, source)}
    results = [evaluate(case, saved, roots, raw[tuple(case["key"])], source, spec)
               for case, saved, roots in zip(cases, prior, box, strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=results)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(result, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Compared shared spatial residuals on {len(results)} paths", flush=True)


if __name__ == "__main__":
    main()
