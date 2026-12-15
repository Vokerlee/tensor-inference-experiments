"""Evaluate exact normalization envelopes and a reciprocal weighted-median guard."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from math import isqrt
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/normalization-scale-certificates-20261216/protocol.json"


def rational_root(value):
    result = Fraction(isqrt(value.numerator), isqrt(value.denominator))
    if result * result != value:
        raise ValueError("The frozen fixture requires an exact rational square root")
    return result


def geometry_bound(case):
    s = Fraction(case["s"])
    r2 = Fraction(case["r2"])
    low, high = map(Fraction, case["gain"])
    assert 0 < low <= high
    center = low * s
    if s <= 1:
        assert low == high == 1
        return min(r2, (1 + s) ** 2), "inside-decoded"
    if r2 >= (center + 1) ** 2:
        return Fraction(4), "diameter"
    if center < 1:
        return (1 - center + rational_root(r2)) ** 2, "inside-reference-center"
    if r2 <= center**2 - 1:
        cosine = rational_root(1 - r2 / center**2)
        return 2 * (1 - cosine), "tangent"
    return (r2 - (center - 1) ** 2) / center, "sphere-intersection"


def reciprocal_median(entries):
    total = sum(entries.values())
    carried = 0
    for location, weight in sorted(entries.items()):
        carried += weight
        if 2 * carried >= total:
            return location
    raise ValueError("A positive total weight is required")


def fit_scale(case, rho):
    s = Fraction(case["s"])
    entries = defaultdict(Fraction)
    entries[Fraction(0)] = Fraction(case["other_radius"])
    for ratio, weight in zip(map(Fraction, case["ratios"]), map(Fraction, case["weights"]), strict=True):
        entries[1 / ratio] += ratio * weight
    cap = s * rational_root(1 - rho**2)
    beta = min(reciprocal_median(entries), cap)
    threshold = rho * s

    def loss(candidate):
        return sum(weight * abs(candidate - location) for location, weight in entries.items())

    minimum = loss(beta)
    baseline = loss(1)
    return {
        "id": case["id"],
        "reciprocal_gain": str(beta),
        "reciprocal_gain_cap": str(cap),
        "radius_over_gain": str(minimum),
        "threshold": str(threshold),
        "accept": 0 < beta and minimum <= threshold,
        "unit_gain_radius": str(baseline),
        "unit_gain_accept": 1 <= cap and baseline <= threshold,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    geometric = []
    for case in protocol["geometry"]["cases"]:
        value, region = geometry_bound(case)
        geometric.append({"id": case["id"], "error2": str(value), "region": region})
    scale = protocol["scale_fit"]
    fits = [fit_scale(case, Fraction(scale["rho"])) for case in scale["cases"]]
    (args.output / "cases.json").write_text(json.dumps({"geometry": geometric, "scale_fit": fits}, indent=2) + "\n")


if __name__ == "__main__":
    main()
