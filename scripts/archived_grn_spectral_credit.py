"""Bound input rounding error using a prepared spectral bound and output probes."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import io
import json
from math import isqrt
from pathlib import Path
from zipfile import ZipFile

from archived_grn_fc2_credit import K, PROTOCOL as PARENT, ROOT, load, operands, quantize


PROTOCOL = ROOT / "data/archived-grn-spectral-credit-20261216/protocol.json"
EVIDENCE = ROOT / "reports/statistics/2026-12-16-archived-grn-fc2-credit/evidence.zip"


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def ceil_sqrt(x):
    root = isqrt(x)
    return root + (root * root < x)


def constants(weights):
    narrow_rows = [weight[:256] for weight in weights]
    gram = [[dot(a, b) for b in narrow_rows] for a in narrow_rows]
    first = max(sum(map(abs, row)) for row in gram)
    second = ceil_sqrt(max(sum(abs(dot(row, col)) for col in gram) for row in gram))
    order = sorted(range(len(weights)), key=lambda index: (-dot(weights[index], weights[index]), index))
    return {"gram": first, "gram_squared": second, "bound": min(first, second), "order": order}


def metrics(weights, row, offset, prepared, coordinate_counts):
    rounded = quantize(row)
    residual_energy = sum((rounded[i] - row[i]) ** 2 for i in range(256))
    projections = [offset[i] + dot(weights[i], row) for i in prepared["order"][:max(coordinate_counts)]]
    return {"residual_energy": residual_energy, "error_upper": residual_energy * prepared["bound"],
            "lower_reference": {str(count): sum(x * x for x in projections[:count])
                                for count in coordinate_counts}}


def summarize_choices(rows, prior, groups, divisors, coordinate_counts):
    totals = Counter()
    cursor = 0
    for group in groups:
        stop = cursor + len(group)
        for label in ["oracle", *(str(count) for count in coordinate_counts)]:
            if label == "oracle":
                reference = [row["reference"] for row in prior[cursor:stop]]
            else:
                reference = [row["lower_reference"][label] for row in rows[cursor:stop]]
            bounds = [row["error_upper"] for row in rows[cursor:stop]]
            for divisor in divisors:
                cost = divisor**2
                pointwise = sum(upper * cost <= denominator
                                for upper, denominator in zip(bounds, reference, strict=True))
                budget = sum(reference)
                pooled = 0
                for upper in sorted(bounds):
                    budget -= upper * cost
                    if budget < 0:
                        break
                    pooled += 1
                key = f"{label}/{divisor}"
                totals[key + "/savings"] += pooled
                totals[key + "/pooling_improves"] += pooled > pointwise
        cursor = stop
    assert cursor == len(rows) == len(prior)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    parent = json.loads(PARENT.read_bytes())
    archive = EVIDENCE.read_bytes()
    with ZipFile(io.BytesIO(archive)) as evidence:
        prior = json.loads(gzip.decompress(evidence.read("summary.json.gz")))
    assert protocol["residual_mask"] == 1 and parent["block_widths"] == [256, 128] and K == 384
    positions = [position for cohort in parent["spatial_cohorts"] for position in cohort]
    counts = protocol["reference_coordinates"]
    totals, layers = Counter(), []
    for block, old in zip(parent["blocks"], prior["layers"], strict=True):
        assert block == old["block"]
        source = load(block, positions)
        assert all(prior["inputs"][file] == sha for file, sha in source[-1].items())
        weights, rows, offset = operands(source)
        prepared = constants(weights)
        results = [metrics(weights, row, offset, prepared, counts) for row in rows]
        for result, exact in zip(results, old["rows"], strict=True):
            assert exact["exact"][1] <= result["error_upper"]
            assert all(lower <= exact["reference"] for lower in result["lower_reference"].values())
        totals.update(summarize_choices(results, old["rows"], parent["spatial_cohorts"],
                                        parent["tolerance_divisors"], counts))
        layers.append({"block": block, "prepared": prepared, "rows": results})
    target.mkdir(parents=True, exist_ok=False)
    summary = {"protocol_sha256": sha256(raw).hexdigest(), "parent_sha256": sha256(archive).hexdigest(),
               "layers": layers, "totals": totals}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(summary, sort_keys=True).encode(), mtime=0))
    print(f"Computed spectral certificates for {len(layers)} archived layers", flush=True)


if __name__ == "__main__":
    main()
