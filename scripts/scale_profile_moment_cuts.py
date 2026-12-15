"""Construct sharp scale-certificate envelopes from bucket masses and moments."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/scale-profile-moment-cuts-20261216/protocol.json"


def distribute(mass, mean, lower, upper):
    if lower == upper:
        return [(lower, mass)]
    right = mass * (mean - lower) / (upper - lower)
    return [(lower, mass - right), (upper, right)]


def fit(distribution, cap):
    total = sum(weight for _, weight in distribution)
    carried = 0
    for location, weight in sorted(distribution):
        carried += weight
        if 2 * carried >= total:
            optimum = min(location, cap)
            return {"beta": str(optimum), "loss": str(sum(weight * abs(optimum - point)
                                                       for point, weight in distribution))}
    raise ValueError("a nonempty positive mass is required")


def envelope(case):
    buckets = [tuple(map(F, values)) for values in case["buckets"]]
    index = {value: number for number, values in enumerate(buckets) for value in values}
    mass, moment = defaultdict(F), defaultdict(F)
    for location, weight in (tuple(map(F, row)) for row in case["profile"]):
        number = index[location]
        mass[number] += weight
        moment[number] += weight * location
    lower = [(F(0), F(case["residual"]))]
    upper = lower.copy()
    records = []
    for number, values in enumerate(buckets):
        records.append([str(mass[number]), str(moment[number])])
        if mass[number] == 0:
            continue
        mean = moment[number] / mass[number]
        lower.extend(distribute(mass[number], mean, max(value for value in values if value <= mean),
                                min(value for value in values if value >= mean)))
        upper.extend(distribute(mass[number], mean, values[0], values[-1]))
    cap, threshold = F(case["cap"]), F(case["threshold"])
    lo, hi = fit(lower, cap), fit(upper, cap)
    decision = "ambiguous"
    if F(hi["loss"]) <= threshold:
        decision = "accept-all"
    elif F(lo["loss"]) > threshold:
        decision = "reject-all"
    return {"id": case["id"], "moments": records,
            "lower_distribution": [[str(point), str(weight)] for point, weight in lower if weight],
            "upper_distribution": [[str(point), str(weight)] for point, weight in upper if weight],
            "lower": lo, "upper": hi, "decision": decision}


def collision(spec):
    result = {}
    for key in ("center", "endpoints"):
        sides = spec[key]
        decoded = tuple(sum(F(row["partial"][coordinate]) for row in sides) for coordinate in range(2))
        reference = tuple(sum(F(row["partial"][coordinate]) * F(row["ratio"]) for row in sides)
                          for coordinate in range(2))
        norm_product_squared = sum(value**2 for value in decoded) * sum(value**2 for value in reference)
        divisor = F(isqrt(norm_product_squared.numerator), isqrt(norm_product_squared.denominator))
        assert divisor**2 == norm_product_squared
        difference2 = 2 - 2 * sum(a * b for a, b in zip(decoded, reference)) / divisor
        result[key] = {"decoded": list(map(str, decoded)), "reference": list(map(str, reference)),
                       "error2": str(difference2)}
    return result


def workload(spec):
    path = ROOT / spec["report"]
    encoded = path.read_bytes()
    archive = json.loads(gzip.decompress(encoded))
    contexts = 256 * 32
    budget = 2 * 1024**2
    state_bytes = 128 * 2
    counts = []
    for k in spec["k_values"]:
        variants = {"exact-partials": 6 * (k // 256), "four-buckets": 32, "eight-buckets": 64}
        for label, per_context in variants.items():
            counts.append({"k": k, "layout": label, "metadata_bytes": contexts * per_context,
                           "max_m_rows": budget // (32 * (state_bytes + per_context))})
    return {"archive_sha256": sha256(encoded).hexdigest(), "calls": len(archive["calls"]),
            "prefix_record_columns": archive["partial_storage"]["prefix_record_columns"],
            "stored_partial_chain_fields": sorted(archive["calls"][0]["case"]["product_chain"]), "layouts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "envelopes": [envelope(case) for case in protocol["profiles"]],
        "collision": collision(protocol["normalized_output_collision"]),
        "archived_workload": workload(protocol["archived_workload"]),
    }
    (args.output / "cases.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
