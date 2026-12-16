"""Verify static spectral bounds and recompute each affordable saving set."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

from archived_grn_fc2_credit import PROTOCOL as PARENT, load, operands
from archived_grn_spectral_credit import EVIDENCE, PROTOCOL


def prepare_check(weights, recorded):
    n = len(weights)
    gram = [[0] * n for _ in range(n)]
    for column in zip(*(row[:256] for row in weights), strict=True):
        for i, wi in enumerate(column):
            for j in range(i + 1):
                gram[i][j] += wi * column[j]
    for i in range(n):
        for j in range(i):
            gram[j][i] = gram[i][j]
    assert recorded["gram"] == max(sum(abs(x) for x in row) for row in gram)
    power = max(sum(abs(sum(gram[i][k] * gram[k][j] for k in range(n)))
                    for j in range(n)) for i in range(n))
    root = recorded["gram_squared"]
    assert root * root >= power and (root == 0 or (root - 1) ** 2 < power)
    assert recorded["bound"] == min(recorded["gram"], root)
    rank = [(-sum(value**2 for value in weights[i]), i) for i in recorded["order"]]
    assert sorted(recorded["order"]) == list(range(n)) and sorted(rank) == rank


def check_row(weights, source, offset, prepared, row, prior, anchors):
    maximum = max(map(abs, source[:256]))
    step = 1
    while 127 * step < maximum:
        step *= 2
    residual = [step * round(Fraction(value, step)) - value for value in source[:256]]
    energy = sum(value * value for value in residual)
    assert energy == row["residual_energy"]
    exact = sum(sum(a * b for a, b in zip(vector[:256], residual, strict=True)) ** 2 for vector in weights)
    assert exact == prior["exact"][1] <= row["error_upper"] == prepared["bound"] * energy
    output = [sum(a * b for a, b in zip(vector, source, strict=True)) + c
              for vector, c in zip(weights, offset, strict=True)]
    assert sum(value**2 for value in output) == prior["reference"]
    for number in anchors:
        assert row["lower_reference"][str(number)] == sum(output[i] ** 2 for i in prepared["order"][:number])


def check_choices(totals, rows, exact, protocol, parent):
    start = 0
    for cohort in parent["spatial_cohorts"]:
        end = start + len(cohort)
        budgets = {"oracle": [row["reference"] for row in exact[start:end]]}
        for number in protocol["reference_coordinates"]:
            budgets[str(number)] = [row["lower_reference"][str(number)] for row in rows[start:end]]
        for label, budget in budgets.items():
            for divisor in parent["tolerance_divisors"]:
                costs = [row["error_upper"] * divisor**2 for row in rows[start:end]]
                feasible = [subset for count in range(len(cohort) + 1) for subset in combinations(costs, count)
                            if sum(subset) <= sum(budget)]
                pooled = max(map(len, feasible))
                pointwise = sum(cost <= allowed for cost, allowed in zip(costs, budget, strict=True))
                key = f"{label}/{divisor}"
                totals[key + "/savings"] += pooled
                totals[key + "/pooling_improves"] += pooled > pointwise
        start = end
    assert start == len(rows) == len(exact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    parent = json.loads(PARENT.read_bytes())
    positions = [position for cohort in parent["spatial_cohorts"] for position in cohort]
    with ZipFile(EVIDENCE) as archive:
        prior = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    current = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert current["protocol_sha256"] == sha256(raw).hexdigest()
    assert current["parent_sha256"] == sha256(EVIDENCE.read_bytes()).hexdigest()
    totals = Counter()
    rows_checked = 0
    for block, old, layer in zip(parent["blocks"], prior["layers"], current["layers"], strict=True):
        assert block == old["block"] == layer["block"]
        weights, observations, offset = operands(load(block, positions))
        prepare_check(weights, layer["prepared"])
        for source, row, old_row in zip(observations, layer["rows"], old["rows"], strict=True):
            check_row(weights, source, offset, layer["prepared"], row, old_row, protocol["reference_coordinates"])
            rows_checked += 1
        check_choices(totals, layer["rows"], old["rows"], protocol, parent)
    assert totals == current["totals"]
    result = {"counts": {"layers": len(current["layers"]), "rows": rows_checked,
                         "choice_tables": (len(protocol["reference_coordinates"]) + 1)
                         * len(parent["tolerance_divisors"]) * len(parent["spatial_cohorts"]) * len(current["layers"])},
              "totals": totals}
    (target / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
