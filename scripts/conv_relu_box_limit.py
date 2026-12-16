"""Prove which archived rounding prefixes fail even with all support directions."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from bf16_common_lattice import grouped
from conv_budgeted_issues import biases, blocks, round_group, weights
from conv_joint_relu import previous


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-relu-box-limit-20261216/protocol.json"


def frozen(spec, name):
    payload = (ROOT / spec[name]).read_bytes()
    assert sha256(payload).hexdigest() == spec[f"{name}_sha256"]
    return payload


def load_archives(spec):
    joint = json.loads(frozen(spec, "joint_protocol"))
    frozen(spec, "joint_evidence")
    with zipfile.ZipFile(ROOT / spec["joint_evidence"]) as archive:
        record = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert record["protocol_sha256"] == spec["joint_protocol_sha256"]
    source, cases = previous(joint)
    return source, cases, record["cases"]


def relevant(case, view, scale, budgets):
    targets = {}
    actual = {(row["receiver"], row["prefix"]): row["bounds"][-1]
              for row in view["stats"]}
    for (name, prefix), error in actual.items():
        criteria = [budget for budget in budgets
                    if prefix > view["selected"][f"{name}/{budget}"]["joint"]
                    and error * budget <= case["amplitude"] * scale]
        if criteria:
            targets[name, prefix] = min(criteria)
    return targets


def signed_branches(raw, case, count, size):
    """Emit branch terms in twice-output units, with the filter box held fixed."""
    filters = weights(256, count, case["family"])
    prepared = []
    for row, kernels, mask in blocks(raw, filters, count, case["path"]):
        _, error = round_group(row, case["bits"])
        coordinates = []
        for kernel in kernels:
            slabs = []
            for start in range(0, len(row), size):
                slab = kernel[start:start + size]
                low, span = min(slab), max(slab) - min(slab)
                slabs.extend((x, e, low, span)
                             for x, e in zip(row[start:start + size], error[start:start + size],
                                             strict=True))
            for gain in mask:
                coordinates.append([(2 * gain * x, 2 * gain * e, low, span)
                                    for x, e, low, span in slabs] if gain else [])
        prepared.append(coordinates)
    return prepared


def envelope(blocks, coord, selected, bias, negative):
    """Return one maximizing vertex per endpoint and Pareto edge increments."""
    x0, y0 = 0, bias
    x1, y1 = x0, y0
    trades = []
    for number, block in enumerate(blocks):
        narrow = number in selected
        for source, error, low, width in block[coord]:
            error = error if narrow else 0
            x, y = (-error, source) if negative else (error, source + error)
            if x > 0 or (x == 0 and y > 0):
                first = low + width
            else:
                first = low
            if y > 0 or (y == 0 and x > 0):
                second = low + width
            else:
                second = low
            x0 += x * first
            y0 += y * first
            x1 += x * second
            y1 += y * second
            if first != second:
                loss, gain = x * (first - second), y * (second - first)
                assert loss > 0 and gain > 0
                trades.append((loss, gain))
    return (x0, y0), (x1, y1), trades


def chord_max(first, second):
    x, y = first
    u, v = second
    if x <= y:
        return Fraction(x)
    if u >= v:
        return Fraction(v)
    # Exact value at the x=y intersection of the segment.
    return Fraction(y * (v - u) + v * (x - y), x - y + v - u)


def maximize(first, second, trades):
    x, y = first
    if x <= y:
        return Fraction(x), Fraction(0)
    if second[0] >= second[1]:
        return Fraction(second[1]), Fraction(1)
    trades.sort(key=lambda edge: Fraction(edge[1], edge[0]), reverse=True)
    for loss, gain in trades:
        if x - y <= loss + gain:
            direction = Fraction(loss, loss + gain)
            return x + (y - x) * direction, direction
        x -= loss
        y += gain
    raise AssertionError("Pareto boundary should cross the diagonal")


def analyze_prefix(prepared, selected, bias, tolerance):
    highest, tight = Fraction(0), None
    directions = []
    for coord, offset in enumerate(bias):
        for negative in (False, True):
            first, second, trades = envelope(prepared, coord, selected, offset, negative)
            chord = chord_max(first, second)
            if chord > tolerance:
                return dict(exclusion=[coord, int(negative), "chord"])
            minimum_endpoint = min(first[0], second[1])
            if minimum_endpoint <= highest:
                directions.append([int(second[1] < first[0]), 1])
                continue
            optimum, direction = maximize(first, second, trades)
            if optimum > tolerance:
                return dict(exclusion=[coord, int(negative), "support", *direction.as_integer_ratio()])
            if optimum > highest:
                highest, tight = optimum, [coord, int(negative)]
            directions.append(list(direction.as_integer_ratio()))
    return dict(bound=list(highest.as_integer_ratio()), tight=tight, directions=directions)


def evaluate(case, saved, raw, source, spec):
    fields = ("key", "path", "family", "bits")
    assert all(case[key] == saved[key] for key in fields)
    view = next(item for item in saved["views"] if item["group"] == spec["range_lanes"])
    selected = relevant(case, view, 4, source["budget_denominators"])
    if not selected:
        return []
    prepared = signed_branches(raw, case, source["active_outputs"], spec["range_lanes"])
    receivers = biases(case["reference"])
    certificates = []
    for (name, prefix), budget in sorted(selected.items(), key=lambda item: -item[0][1]):
        facts = analyze_prefix(prepared, set(case["order"][:prefix]), receivers[name],
                               Fraction(case["amplitude"], budget))
        certificates.append(dict(receiver=name, prefix=prefix, easiest=budget, **facts))
    return certificates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    source, cases, archived = load_archives(spec)
    raw = {key: [(a >> 16, b >> 16) for a, b in values]
           for capture in source["archives"] for key, values in grouped(capture, source)}
    output = [evaluate(case, saved, raw[tuple(case["key"])], source, spec)
              for case, saved in zip(cases, archived, strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), certificates=output)
    (args.output / "certificates.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Proved {sum(map(len, output))} disputed prefix pairs", flush=True)


if __name__ == "__main__":
    main()
