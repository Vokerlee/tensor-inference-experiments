"""Verify monotone shift radii and replay matrix/vector receiving certificates."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from math import isqrt
from pathlib import Path

from conv_budgeted_issues import biases
from conv_receiver_energy import inputs as convolution_inputs, prepare
from learned_column_observer_inputs import captured


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/shift-radius-receivers-20261216/protocol.json"
RADII = ("lower", "exact", "bit_length", "monotone")


def shift_pair(a, b, exponent):
    if exponent >= 0:
        return a << (2 * exponent), b
    return a, b << (-2 * exponent)


def ceiling_average(a, b, exponent):
    x, y = shift_pair(a, b, exponent)
    return ((x + y - 1) >> (abs(exponent) + 1)) + 1


def shift_radii(a, b):
    if not a or not b:
        return 0, 0, 0
    exponent = ((b - 1).bit_length() - (a - 1).bit_length() + 1) // 2
    x, y = shift_pair(a, b, exponent)
    step = (2 * x < y) - (2 * y < x)
    upper = ceiling_average(a, b, exponent + step)
    # 3/(2*sqrt(2)) < 16/15. Since upper - 1 is strictly below
    # the real upper estimate, this is a lower bound on ceil(sqrt(a*b)).
    lower = (((upper - 1) * 15) >> 4) + 1
    return lower, ceiling_average(a, b, exponent), upper


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def moments(vector):
    n = len(vector)
    total = sum(vector)
    return total, n * dot(vector, vector) - total * total


def radii(a, b):
    lower, first, improved = shift_radii(a, b)
    root = isqrt(a * b)
    exact = root + (root * root < a * b)
    assert lower <= exact <= improved <= first
    return lower, exact, first, improved


def pair_differences(rows):
    return [[a - b for a, b in zip(left, right, strict=True)]
            for left, right in zip(rows[::2], rows[1::2], strict=True)]


def packet(weights, error):
    count = len(error)
    total, spread = moments(error)
    exact = []
    intervals = [[] for _ in RADII]
    widths = Counter()
    uncertain = 0
    classes = {}
    unresolved_classes = set()
    for row in weights:
        w_sum, w_spread = moments(row)
        center = w_sum * total
        exact.append(dot(row, error))
        widths[w_spread.bit_length(), spread.bit_length()] += 1
        rounded = radii(spread, w_spread)
        uncertain += rounded[0] != rounded[-1]
        if spread and w_spread:
            even_shift = ((w_spread & -w_spread).bit_length() - 1) & ~1
            family = w_spread >> even_shift
            classes.setdefault(family, []).append((even_shift // 2, rounded[1]))
            if rounded[0] != rounded[-1]:
                unresolved_classes.add(family)
        for box, radius in zip(intervals, rounded, strict=True):
            low, high = (center - radius) // count, -(-(center + radius) // count)
            box.append((low, high))
        assert intervals[1][-1][0] <= exact[-1] <= intervals[1][-1][1]
    for members in classes.values():
        exponent, radius = max(members)
        for small, target in members:
            assert ((radius - 1) >> (exponent - small)) + 1 == target
    return exact, intervals, widths, uncertain, len(classes), len(unresolved_classes)


def add_packets(packets, indices):
    size = len(packets[0][0])
    error = [0] * size
    boxes = [[(0, 0)] * size for _ in RADII]
    for i in indices:
        vector, intervals, *_ = packets[i]
        error = [x + y for x, y in zip(error, vector, strict=True)]
        for j, box in enumerate(intervals):
            boxes[j] = [(a + c, b + d) for (a, b), (c, d) in zip(boxes[j], box, strict=True)]
    return error, boxes


def output_error(name, reference, error, boxes):
    if name in ("linear", "contrast"):
        bounds = [max(max(-lo, hi) for lo, hi in box) for box in boxes]
        return max(map(abs, error)), bounds
    if name == "rms":
        bounds = [sum(max(-lo, hi) ** 2 for lo, hi in box) for box in boxes]
        return dot(error, error), bounds
    bounds = [
        max(max(0, x) - max(0, x + lo), max(0, x + hi) - max(0, x))
        for box in boxes for x, (lo, hi) in zip(reference, box, strict=True)
    ]
    size = len(reference)
    actual = max(abs(max(0, x + e) - max(0, x)) for x, e in zip(reference, error, strict=True))
    return actual, [max(bounds[i:i + size]) for i in range(0, len(bounds), size)]


def rms_visible(x, error, epsilon, k):
    adjusted = [a + e for a, e in zip(x, error, strict=True)]
    u, v, cross = dot(x, x), dot(adjusted, adjusted), dot(x, adjusted)
    aa, bb = u + epsilon, v + epsilon
    left = k * k * (u * bb + v * aa) - aa * bb
    right = 2 * k * k * cross
    if left <= 0 <= right:
        return True
    if right <= 0 < left:
        return False
    square, radical = left * left, right * right * aa * bb
    return square <= radical if left > 0 else square >= radical


def evaluate(counters, demand, name, reference, indices, variants, denominators, amplitude,
             epsilon=None):
    error, boxes = add_packets(variants, indices)
    realized, bounds = output_error(name, reference, error, boxes)
    lo, exact, bit_length, upper = bounds
    assert lo <= exact <= upper <= bit_length and realized <= exact
    root_slots = sum(count for i in indices for (a, b), count in variants[i][2].items() if a and b)
    decisions = {}
    for k in denominators:
        if name == "rms":
            budget = (4 * k * k - 1) * (dot(reference, reference) + epsilon) // (4 * k ** 4)
            visible = rms_visible(reference, error, epsilon, k)
        else:
            budget = amplitude // k
            visible = realized <= budget
        passing = exact <= budget
        assert not passing or visible
        if upper <= budget:
            gate = "cheap_accept"
        elif lo > budget:
            gate = "cheap_reject"
        else:
            gate = "refine"
        assert gate == "refine" or (gate == "cheap_accept") == passing
        stats = counters.setdefault(f"{name}/{k}", Counter())
        stats.update(samples=1, exact=passing, bit_length=bit_length <= budget,
                     monotone=upper <= budget, realized=visible, root_slots=root_slots,
                     refined_root_slots=root_slots if gate == "refine" else 0, **{gate: 1})
        if gate == "refine":
            demand.setdefault(f"{name}/{k}", set()).update(indices)
        decisions[k] = (passing, bit_length <= budget, upper <= budget, visible, gate)
    return decisions


def cached_counts(table, demand, receiver, packets, denominators):
    baseline = sum(count for packet in packets for (a, b), count in packet[2].items() if a and b)
    coalesced = sum(packet[4] for packet in packets)
    for k in denominators:
        key = f"{receiver}/{k}"
        demanded = demand.get(key, ())
        used = sum(packets[i][3] for i in demanded)
        coalesced_used = sum(packets[i][5] for i in demanded)
        assert coalesced_used <= coalesced <= baseline and coalesced_used <= used
        table[key].update(cached_root_slots=baseline, cached_refined_root_slots=used,
                          coalesced_root_slots=coalesced, coalesced_refined_root_slots=coalesced_used)


def convolution(spec, counters, widths):
    settings, source, named, captures = convolution_inputs()
    assert settings == json.loads((ROOT / spec["convolution_protocol"]).read_bytes())
    output = []
    for case in named:
        key, family, bits, path = case["key"], case["family"], case["bits"], case["path"]
        matrices, values, errors = prepare(captures[tuple(key)], family, source["active_outputs"], bits, path)
        nominal = [sum(parts) for parts in zip(*([dot(row, x) for row in m]
                                                for m, x in zip(matrices, values, strict=True)), strict=True)]
        assert nominal == case["reference"]
        original = [packet(w, e) for w, e in zip(matrices, errors, strict=True)]
        contrast = [packet(pair_differences(w), e) for w, e in zip(matrices, errors, strict=True)]
        for group in [*original, *contrast]:
            widths.update(group[2])
        table = counters.setdefault(f"{path}/{bits}", {})
        receipts = {"linear": (nominal, original), "contrast": (nominal, contrast)}
        for receiver, bias in biases(nominal).items():
            receipts[receiver] = ([x + b for x, b in zip(nominal, bias, strict=True)], original)
        selected = {}
        demand = {}
        for count in range(1, len(case["order"]) + 1):
            order = case["order"][:count]
            for name, (reference, variants) in receipts.items():
                decisions = evaluate(table, demand, name, reference, order, variants,
                                     spec["tolerance_denominators"], case["amplitude"])
                for k, flags in decisions.items():
                    entry = selected.setdefault(f"{name}/{k}", [0] * 4)
                    for j, passed in enumerate(flags[:4]):
                        if passed:
                            entry[j] = count
        for receiver, (_, variants) in receipts.items():
            cached_counts(table, demand, receiver, variants, spec["tolerance_denominators"])
        output.append(dict(key=key, family=family, bits=bits, path=path, selected=selected))
    return output


def rounded_error(lanes, bits):
    cap = (1 << (bits - 1)) - 1
    needed = max(1, (max(map(abs, lanes)) + cap - 1) // cap)
    step = 1 << (needed - 1).bit_length()
    error = []
    for value in lanes:
        whole, rem = divmod(value, step)
        code = whole + (rem * 2 > step or (rem * 2 == step and whole % 2))
        assert -cap <= code <= cap
        error.append(code * step - value)
    return error


def gemm(spec, counters, widths):
    learned = json.loads((ROOT / spec["learned_gemm_protocol"]).read_bytes())
    matrix, vectors, bias, epsilon, info = captured(learned)
    k_width = learned["physical_k"]
    output = []
    for index, vector in zip(info["selected"], vectors, strict=True):
        baseline = [dot(row, vector) + offset for row, offset in zip(matrix, bias, strict=True)]
        amplitude = max(map(abs, baseline))
        for bits in learned["widths"]:
            packets = [packet([row[start:start + k_width] for row in matrix],
                              rounded_error(vector[start:start + k_width], bits))
                       for start in range(0, len(vector), k_width)]
            for pkt in packets:
                widths.update(pkt[2])
            table = counters.setdefault(f"gemm/{bits}", {})
            demand = {}
            receivers = ("linear", "relu", "rms")
            for mask in range(1, 1 << len(packets)):
                indices = [i for i in range(len(packets)) if mask & (1 << i)]
                checks = {
                    name: evaluate(table, demand, name, baseline, indices, packets,
                                   spec["tolerance_denominators"], amplitude, epsilon)
                    for name in receivers
                }
                output.append(dict(row=index, bits=bits, mask=mask, checks=checks))
            for name in receivers:
                cached_counts(table, demand, name, packets, spec["tolerance_denominators"])
    return output


def controls():
    cases = 0
    common = [*range(33), *(2 ** i + j for i in (20, 33, 75) for j in (-1, 0, 1))]
    for a, b in product(common, repeat=2):
        lower, exact, first, refined = radii(a, b)
        if a and b:
            window = a.bit_length() + b.bit_length() + 2
            assert refined == min(ceiling_average(a, b, j) for j in range(-window, window + 1))
            assert 8 * (refined - 1) ** 2 <= 9 * a * b
        assert refined <= shift_radii(a + 1, b)[2] and refined <= shift_radii(a, b + 1)[2]
        assert lower <= exact <= refined <= first
        cases += 1
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    where = parser.parse_args().output
    spec = json.loads(PROTOCOL.read_bytes())
    stats, widths = {}, Counter()
    conv = convolution(spec, stats, widths)
    dense = gemm(spec, stats, widths)
    output = dict(conv=conv, gemm=dense, counts=stats, controls=controls(),
                  operand_bits=[[*width, count] for width, count in sorted(widths.items())])
    where.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(output, sort_keys=True, separators=(",", ":")).encode()
    (where / "cases.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps(dict(convolution_cases=len(conv), gemm_masks=len(dense),
                          controls=output["controls"])), flush=True)


if __name__ == "__main__":
    main()
