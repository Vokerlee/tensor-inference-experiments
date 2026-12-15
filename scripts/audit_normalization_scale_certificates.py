"""Verify error extrema by ray feasibility and scale fits by breakpoint enumeration."""

import argparse
import copy
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/normalization-scale-certificates-20261216/protocol.json"
DIGEST = "0a68ddfa785cc56517f6d83bf70e0e211b4e323c6b9c58cefb0a540d5b915619"


def norm2(vector):
    return sum(value * value for value in vector)


def projection(vector):
    squared = norm2(vector)
    if squared <= 1:
        return vector
    length = F(isqrt(squared.numerator), isqrt(squared.denominator))
    assert length * length == squared
    return tuple(value / length for value in vector)


def validate_geometry(case, record):
    assert record["id"] == case["id"]
    decoded = F(case["s"])
    gain = F(case["gain"][0])
    center = decoded * gain
    radius2 = F(case["r2"])
    witness = tuple(map(F, case["witness"]))
    assert norm2((witness[0] - center, witness[1])) <= radius2
    image = projection(witness)
    distance2 = norm2((image[0] - min(decoded, 1), image[1]))
    assert F(record["error2"]) == distance2
    if decoded <= 1:
        assert case["gain"] == ["1", "1"]
        assert distance2 in {radius2, (1 + decoded) ** 2}
    elif center < 1 and distance2 < 4:
        distance = 1 - image[0]
        # Nonexpansiveness at the center supplies this upper bound for
        # all larger positive gains, which cannot increase center bias.
        assert image[1] == 0 and distance >= 1 - center
        assert (distance - (1 - center)) ** 2 == radius2
    elif distance2 < 4:
        # Among exterior points with this image, use the closest point
        # on its ray. A smaller cosine gives a strictly larger distance
        # from the ray to any center farther along the decoded direction.
        assert norm2(image) == 1
        closest_length = max(1, center * image[0])
        closest = (closest_length * image[0], closest_length * image[1])
        assert norm2((closest[0] - center, closest[1])) == radius2
        interior_ceiling = (radius2 - (center - 1) ** 2) / center
        assert interior_ceiling <= distance2


def validate_fit(case, record, rho):
    assert record["id"] == case["id"]
    ratios = tuple(map(F, case["ratios"]))
    weights = tuple(map(F, case["weights"]))
    residual = F(case["other_radius"])
    s = F(case["s"])
    beta = F(record["reciprocal_gain"])
    cap = F(record["reciprocal_gain_cap"])
    assert cap >= 0 and cap**2 == s**2 * (1 - rho**2) and 0 <= beta <= cap

    def radius_over_gain(reciprocal):
        if reciprocal == 0:
            return sum(weights)
        gain = 1 / reciprocal
        error = residual + sum(abs(ratio - gain) * weight for ratio, weight in zip(ratios, weights, strict=True))
        return error / gain

    candidates = {F(0), cap}
    candidates.update(1 / ratio for ratio in ratios if 1 / ratio <= cap)
    minimum = min(map(radius_over_gain, candidates))
    assert radius_over_gain(beta) == F(record["radius_over_gain"]) == minimum
    assert F(record["threshold"]) == rho * s
    assert record["accept"] == (beta > 0 and minimum <= rho * s)
    assert F(record["unit_gain_radius"]) == radius_over_gain(F(1))
    assert record["unit_gain_accept"] == (cap >= 1 and radius_over_gain(F(1)) <= rho * s)


def reject(check):
    try:
        check()
    except AssertionError:
        return
    raise AssertionError("corrupted certificate accepted")


def controls(geometry, outputs, scale, fits, rho):
    wrong = copy.deepcopy(outputs["tangent"])
    wrong["error2"] = str(F(wrong["error2"]) / 2)
    reject(lambda: validate_geometry(geometry["tangent"], wrong))
    wrong = copy.deepcopy(outputs["gain-inside-clamp"])
    wrong["error2"] = "0"
    reject(lambda: validate_geometry(geometry["gain-inside-clamp"], wrong))
    wrong = copy.deepcopy(fits["high-weight-small-ratio"])
    wrong["reciprocal_gain"] = "9/4"
    wrong["radius_over_gain"] = "105/16"
    reject(lambda: validate_fit(scale["high-weight-small-ratio"], wrong, rho))
    wrong = copy.deepcopy(fits["clamp-crossing-reject"])
    wrong["reciprocal_gain"] = "8"
    wrong["radius_over_gain"] = "0"
    wrong["accept"] = True
    reject(lambda: validate_fit(scale["clamp-crossing-reject"], wrong, rho))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    protocol = json.loads(raw)
    records = json.loads((args.directory / "cases.json").read_text())
    geometry = {case["id"]: case for case in protocol["geometry"]["cases"]}
    scale = {case["id"]: case for case in protocol["scale_fit"]["cases"]}
    outputs = {record["id"]: record for record in records["geometry"]}
    fits = {record["id"]: record for record in records["scale_fit"]}
    rho = F(protocol["scale_fit"]["rho"])
    assert set(geometry) == set(outputs) and len(geometry) == len(records["geometry"])
    assert set(scale) == set(fits) and len(scale) == len(records["scale_fit"])
    for identity, case in geometry.items():
        validate_geometry(case, outputs[identity])
    for identity, case in scale.items():
        validate_fit(case, fits[identity], rho)
    assert fits["common-power-of-two"]["accept"] and not fits["common-power-of-two"]["unit_gain_accept"]
    assert not fits["clamp-crossing-reject"]["accept"]
    controls(geometry, outputs, scale, fits, rho)
    result = {
        "status": "complete",
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "protocol_sha256": DIGEST,
        "geometry_cases": len(geometry),
        "scale_fit_cases": len(scale),
        "regions": sorted({record["region"] for record in outputs.values()}),
        "accepts": [name for name, record in fits.items() if record["accept"]],
        "unit_gain_accepts": [name for name, record in fits.items() if record["unit_gain_accept"]],
        "rejected_controls": protocol["controls"],
    }
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
