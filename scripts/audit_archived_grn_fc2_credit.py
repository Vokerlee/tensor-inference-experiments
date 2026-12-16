"""Reproject all archived precision choices and audit pooled certificates."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_partial_gram_contrast import value, word
from archived_grn_fc2_credit import K, N, PROTOCOL, load


UNIT = 2**149


def binary32(number):
    return value(word(number))


def lattice(number):
    scaled = number * UNIT
    assert scaled.denominator == 1
    return int(scaled)


def reproject(weights, source, offset):
    restored = []
    for panel in (source[:256], source[256:]):
        maximum = max(map(abs, panel))
        scale = 1
        while scale * 127 < maximum:
            scale *= 2
        restored.extend(round(Fraction(sample, scale)) * scale for sample in panel)
    raw_outputs, output_errors = [], []
    for output, constant in zip(weights, offset, strict=True):
        reference = sum(weight * sample for weight, sample in zip(output, source, strict=True)) + constant
        approximate = []
        for mask in range(1, 4):
            operand = (restored[:256] if mask & 1 else source[:256])
            operand += restored[256:] if mask & 2 else source[256:]
            approximate.append(sum(weight * sample for weight, sample in zip(output, operand, strict=True)) + constant)
        raw_outputs.append(reference)
        output_errors.append([estimate - reference for estimate in approximate])
    return raw_outputs, output_errors, [q - x for x, q in zip(source, restored, strict=True)]


def interval(coordinates, terms):
    low, high = min(coordinates), max(coordinates)
    positive = sum(max(0, term) for term in terms)
    negative = sum(min(0, term) for term in terms)
    bounds = (low * positive, high * positive), (low * negative, high * negative)
    return sum(map(min, bounds)), sum(map(max, bounds))


def check_row(row, weights, source, offset, widths):
    outputs, errors, residual = reproject(weights, source, offset)
    assert row["reference"] == sum(y * y for y in outputs)
    assert row["exact"] == [0] + [sum(d * d for d in column) for column in zip(*errors, strict=True)]
    assert row["opposite_output_pairs"] == sum(left * right < 0 for left, right, _ in errors)
    assert row["unsigned_exact"][:3] == row["exact"][:3]
    assert row["unsigned_exact"][3] == sum((abs(a) + abs(b)) ** 2 for a, b, _ in errors)
    assert all(a + b == c for a, b, c in errors)
    for width in widths:
        r = 0
        e, unsigned = [0] * 4, [0] * 4
        for weight, constant, output, exact in zip(weights, offset, outputs, errors, strict=True):
            full = [interval(weight[i:i + width], source[i:i + width]) for i in range(0, K, width)]
            a, b = [constant + sum(side) for side in zip(*full, strict=True)]
            assert a <= output <= b
            r += (0 if a <= 0 <= b else min(abs(a), abs(b))) ** 2
            partial = []
            for start, stop in ((0, 256), (256, K)):
                terms = [interval(weight[i:i + width], residual[i:i + width])
                         for i in range(start, stop, width)]
                partial.append(tuple(sum(side) for side in zip(*terms, strict=True)))
            lo, hi = [sum(side) for side in zip(*partial, strict=True)]
            assert lo <= exact[2] <= hi
            for mask, (a, b) in enumerate([*partial, (lo, hi)], start=1):
                assert a <= exact[mask - 1] <= b
                e[mask] += max(a * a, b * b)
            unsigned[1:3] = e[1:3]
            unsigned[3] += sum(max(map(abs, pair)) for pair in partial) ** 2
        assert row[f"box{width}"] == {"reference": r, "signed": e, "unsigned": unsigned}


def choices(protocol, evidence, selections, counters):
    issues = protocol["issue_counts"]
    types = {"exact": ("reference", "exact"), "unsigned_exact": ("reference", "unsigned_exact")}
    for width in protocol["descriptor_widths"]:
        name = f"box{width}"
        types[name + "_oracle_scale"] = ("reference", (name, "signed"))
        types[name + "_self"] = ((name, "reference"), (name, "signed"))
        types[name + "_self_unsigned"] = ((name, "reference"), (name, "unsigned"))

    def field(row, key):
        return row[key] if isinstance(key, str) else row[key[0]][key[1]]

    start = 0
    for selection, positions in zip(selections, protocol["spatial_cohorts"], strict=True):
        assert selection["positions"] == positions
        rows = evidence[start:start + len(positions)]
        start += len(positions)
        assert set(types) == set(selection["policies"])
        for policy, (denominators, energies) in types.items():
            credit = [field(row, denominators) for row in rows]
            costs = [field(row, energies) for row in rows]
            cutoff = sum(credit)
            for k in protocol["tolerance_divisors"]:
                factor = k**2
                reference = selection["policies"][policy][str(k)]
                pointwise = sum(2 if min(error[1], error[3]) * factor <= budget else 3
                                for error, budget in zip(costs, credit, strict=True))
                # Enumerate issue-saving row subsets before selecting the lowest loss within each subset.
                feasible = []
                for flags in product((False, True), repeat=len(rows)):
                    masks = [min((1, 3) if flag else (0, 2), key=lambda mask: (error[mask], mask))
                             for flag, error in zip(flags, costs, strict=True)]
                    loss = sum(error[mask] for error, mask in zip(costs, masks, strict=True))
                    if loss * factor <= cutoff:
                        feasible.append((3 * len(rows) - sum(flags), loss, masks))
                pooled, _, masks = min(feasible)
                assert reference == {"pointwise": pointwise, "pooled": pooled, "masks": masks}
                exact_error = sum(row["exact"][mask] for row, mask in zip(rows, masks, strict=True))
                assert exact_error * factor <= sum(row["reference"] for row in rows)
                assert pooled <= pointwise <= len(rows) * max(issues)
                counters["audited_policies"] += 1
                key = f"{policy}/{k}"
                counters[key + "/savings"] += len(rows) * max(issues) - pooled
                counters[key + "/pooling_improves"] += pooled < pointwise
    assert start == len(evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    assert protocol["block_widths"] == [256, 128] and protocol["issue_counts"] == [3, 2, 3, 2]
    positions = [position for cohort in protocol["spatial_cohorts"] for position in cohort]
    summary = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert summary["protocol_sha256"] == sha256(raw).hexdigest()
    counters = Counter()
    hashes = {}
    for layer, block in zip(summary["layers"], protocol["blocks"], strict=True):
        assert layer["block"] == block
        original, gamma, normalized, gain, codes, steps, offset, source_hashes = load(block, positions)
        hashes.update(source_hashes)
        gains = [value(g) for g in gain]
        assert gains == [binary32(1 + binary32(value(g) * value(n))) for g, n in zip(gamma, normalized, strict=True)]
        weights = []
        for j in range(N):
            scale0, scale1 = map(value, steps[2 * j:2 * j + 2])
            first = [lattice(binary32(c * scale0)) for c in codes[512 * j:512 * j + 256]]
            tail = [lattice(binary32(c * scale1)) for c in codes[512 * j + 256:512 * j + K]]
            weights.append(first + tail)
        prepared_offset = [lattice(value(w)) * UNIT for w in offset]
        for index, row in enumerate(layer["rows"]):
            on_boundary = original[index * K:(index + 1) * K]
            source = [lattice(binary32(value(x) * g)) for x, g in zip(on_boundary, gains, strict=True)]
            check_row(row, weights, source, prepared_offset, protocol["descriptor_widths"])
            counters["audited_rows"] += 1
        assert len(layer["rows"]) == len(positions)
        choices(protocol, layer["rows"], layer["selections"], counters)
    assert summary["inputs"] == hashes
    result = {"counts": {"layers": len(summary["layers"]), "rows": counters["audited_rows"],
                         "policies": counters["audited_policies"]}, "totals": counters}
    (target / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
