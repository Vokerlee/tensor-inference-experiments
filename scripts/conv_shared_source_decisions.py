"""Optimize source-consistent rounding in a packed convolution."""

import argparse
from bisect import bisect_right
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from bf16_common_lattice import grouped
from conv_budgeted_issues import biases, blocks, weights
from conv_joint_relu import block_support
from conv_shared_spatial_residual import SITES, archive, load


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-shared-source-decisions-20261216/protocol.json"
COPY_OWNER = tuple(pixel for window in SITES for pixel in window)


def load_sources(spec):
    source, cases, _, _ = load(json.loads(archive(spec, "spatial_protocol")))
    with zipfile.ZipFile(BytesIO(archive(spec, "spatial_evidence"))) as path:
        spatial = json.loads(gzip.decompress(path.read("summary.json.gz")))
    assert spatial["protocol_sha256"] == spec["spatial_protocol_sha256"]
    return source, cases, spatial["cases"]


def owners(case, raw, outputs, size):
    groups = [[] for _ in range(16)]
    filters = weights(256, outputs, case["family"])
    prepared = blocks(raw, filters, outputs, "im2col")
    for packet, block in enumerate(prepared):
        facts = block_support(*block, case["bits"], size, 1, case["records"][packet]["header"])
        groups[COPY_OWNER[packet]].append((facts, case["records"][packet]["error"]))
    lanes = len(case["reference"])
    source_upper = [0] * lanes
    certified, actual, gain = [], [], []
    for group in groups:
        gain.append(len(group))
        fact_vector, actual_vector = [], []
        for coordinate in range(lanes):
            for facts, _ in group:
                source_upper[coordinate] += facts["source"][coordinate]
            fact_vector.extend((sum(facts["upper"][coordinate] for facts, _ in group),
                                -sum(facts["lower"][coordinate] for facts, _ in group)))
            delta = sum(error[coordinate] for _, error in group)
            actual_vector.extend((delta, -delta))
        certified.append(fact_vector)
        actual.append(actual_vector)
    return source_upper, certified, actual, gain


def inequalities(z, bias, amplitude, denominator):
    limit = amplitude // denominator
    constraints = []
    for coordinate, (reference, offset) in enumerate(zip(z, bias, strict=True)):
        value = reference + offset
        output = max(value, 0)
        constraints.append((2 * coordinate, output - value + limit))
        if output * denominator > amplitude:
            constraints.append((2 * coordinate + 1, limit))
    return constraints


def halves(actions, gain, start, stop):
    rows = [(0, 0, (0,) * len(actions[0]))]
    for owner in range(start, stop):
        row = tuple(actions[owner])
        rows.extend([(mask | (1 << owner), score + gain[owner],
                      tuple(a + b for a, b in zip(values, row, strict=True)))
                     for mask, score, values in rows[:]])
    return rows


def score(mask, savings):
    return savings, -mask.bit_count(), -mask


class SubsetIndex:
    """Intersect suffix bitsets for the receiver's linear inequalities."""

    def __init__(self, actions, gain):
        self.left = halves(actions, gain, 0, 8)
        self.right = sorted(halves(actions, gain, 8, 16), key=lambda row: score(*row[:2]))
        self.indexes = []
        for dimension in range(len(actions[0])):
            ordered = sorted((row[2][dimension], index) for index, row in enumerate(self.right))
            values, masks = [], [0]
            for value, index in ordered:
                values.append(value)
                masks.append(masks[-1] | (1 << index))
            self.indexes.append((values, masks))
        self.full = (1 << len(self.right)) - 1

    def choose(self, constraints):
        best_mask, savings = 0, 0
        active = [(dimension, cutoff, *self.indexes[dimension])
                  for dimension, cutoff in constraints]
        for left, base, vector in self.left:
            choices = self.full
            for dimension, cutoff, values, masks in active:
                choices &= masks[bisect_right(values, cutoff - vector[dimension])]
                if not choices:
                    break
            if choices:
                suffix, extra, _ = self.right[choices.bit_length() - 1]
                candidate = left | suffix
                total = base + extra
                if score(candidate, total) > score(best_mask, savings):
                    best_mask, savings = candidate, total
        return dict(mask=best_mask, copies=savings, sources=best_mask.bit_count())


def ranked_prefix(actions, gain, constraints, order):
    values = [0] * len(actions[0])
    mask, total, best = 0, 0, dict(mask=0, copies=0, sources=0)
    for position in order:
        mask |= 1 << position
        total += gain[position]
        values = [a + b for a, b in zip(values, actions[position], strict=True)]
        if all(values[dimension] <= budget for dimension, budget in constraints):
            best = dict(mask=mask, copies=total, sources=mask.bit_count())
    return best


def evaluate(case, prior, source, spec, raw):
    assert prior["path"] == case["path"] == "im2col"
    assert all(prior[x] == case[x] for x in ("key", "family", "bits"))
    upper, box_actions, actual_actions, gain = owners(
        case, raw, source["active_outputs"], spec["range_lanes"]
    )
    order = list(dict.fromkeys(COPY_OWNER[packet] for packet in case["order"]))
    box, actual = SubsetIndex(box_actions, gain), SubsetIndex(actual_actions, gain)
    selected = {}
    for (receiver, offset), budget in product(
        biases(case["reference"]).items(), source["budget_denominators"]
    ):
        safe = inequalities(upper, offset, case["amplitude"], budget)
        realized = inequalities(case["reference"], offset, case["amplitude"], budget)
        name = f"{receiver}/{budget}"
        choices = dict(ordered=ranked_prefix(box_actions, gain, safe, order), safe=box.choose(safe),
                       realized=actual.choose(realized))
        assert choices["ordered"]["copies"] <= choices["safe"]["copies"] <= choices["realized"]["copies"]
        selected[name] = choices
    return dict(**{key: case[key] for key in ("key", "bits", "family", "path")},
                gain=gain, source_order=order, selected=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    source, cases, prior = load_sources(spec)
    raw = {key: [(a >> 16, b >> 16) for a, b in values]
           for capture in source["archives"] for key, values in grouped(capture, source)}
    results = [evaluate(case, saved, source, spec, raw[tuple(case["key"])])
               for case, saved in zip(cases, prior, strict=True) if case["path"] == "im2col"]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=results)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Optimized source-owner subsets in {len(results)} archived cases", flush=True)


if __name__ == "__main__":
    main()
