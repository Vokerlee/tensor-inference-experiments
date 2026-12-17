"""Replay the value of axial error information at native LTX RMSNorm."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from math import fsum, hypot, isclose, nextafter, inf, sqrt
from pathlib import Path

from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES
from ltx_norm2_lowering_comparison import EPSILON, compare, energy, load_norm_operator, norm_sources
from normalized_receiver_bounds import (
    direction_ball, ellipsoid_axial_diagonal, rms_energy_bounds, signed_band,
)


ROOT = Path(__file__).resolve().parents[1]
RADIUS_FACTORS = (1, 1.25, 1.5, 2, 4, 8)
DIVISORS = (64, 128, 192, 256, 384, 512, 1024)
BITS = (1, 2, 4, 8)
MODES = ("ball", *(f"axial-{bits}" for bits in BITS), "axial-exact")


def controls():
    checks = 0
    for length, axial, perpendicular, eta in product(
            (0., 1., 4., 10.), range(-6, 8), range(7), (0.25, 1., 6.)):
        y = (length, 0.)
        r = (length + axial, perpendicular)
        actual_energy, actual_sse, _, _ = compare(r, y) if eta == 1e-8 else (
            2 * energy(r) / (energy(r) + eta),
            2 * energy(a/sqrt(energy(r)+eta)-b/sqrt(energy(y)+eta) for a, b in zip(r, y, strict=True)),
            0, 0,
        )
        for looseness, bits in product((1., 1.5), BITS):
            radius = nextafter(hypot(axial, perpendicular) * looseness, inf)
            interval = signed_band(axial, radius, bits) if radius >= 1e-16 else (-radius, radius)
            upper, floor = rms_energy_bounds(length, radius, interval, eta, 2)
            assert actual_sse <= upper + 1e-13 and actual_energy >= floor - 1e-13
            checks += 1
    for length, radial, tangent in ((10., 5., 1.), (10., 0., 1.), (10., 5., 0.), (3., 1., 2.)):
        optimum = -radial / length
        point = (length + radial*optimum, tangent*sqrt(1-optimum**2))
        actual = energy((point[0]/hypot(*point)-1, point[1]/hypot(*point)))
        assert isclose(actual, ellipsoid_axial_diagonal(length, radial, tangent), rel_tol=1e-14)
        checks += 1
    length, radius = 10., 3.
    # A two-dimensional boundary point achieves the ball's acute angular bound.
    axial = -(radius**2)/length
    point = (length + axial, sqrt(radius**2 - axial**2))
    actual = energy((point[0]/hypot(*point)-1, point[1]/hypot(*point)))
    assert isclose(actual, direction_ball(length, radius, (-radius, radius)), rel_tol=1e-14)
    return checks + 1


def moments(reference, candidate):
    channels = len(reference)
    length = sqrt(energy(candidate))
    errors = tuple(a-b for a, b in zip(reference, candidate, strict=True))
    error_norm = sqrt(energy(errors))
    axial = fsum(x*e for x, e in zip(candidate, errors, strict=True))/length if length else 0.
    signal, sse, radial, angular = compare(reference, candidate)
    return dict(reference_energy=signal, sse=sse, radial=radial, transverse=angular,
                axial=axial, error_norm=error_norm, candidate_norm=length, channels=channels)


def bounds(record, factor):
    length, axial, channels = (record[key] for key in ("candidate_norm", "axial", "channels"))
    radius = max(record["error_norm"] * factor * (1 + 1e-14), abs(axial))
    intervals = {
        "ball": (-radius, radius),
        **{f"axial-{bits}": signed_band(axial, radius, bits) for bits in BITS},
        "axial-exact": (axial, axial),
    }
    results = {}
    for mode, interval in intervals.items():
        sse, floor = rms_energy_bounds(length, radius, interval, channels*EPSILON, channels)
        assert sse + channels * 5e-14 >= record["sse"]
        assert floor <= record["reference_energy"] + channels * 5e-14
        results[mode] = (sse, floor)
    return results


def region_decisions(sites):
    signal = fsum(site["reference_energy"] for site in sites)
    error = fsum(site["sse"] for site in sites)
    result = {}
    for factor in RADIUS_FACTORS:
        rows = [bounds(site, factor) for site in sites]
        result[str(factor)] = {
            mode: tuple(map(fsum, zip(*(item[mode] for item in rows), strict=True)))
            for mode in MODES
        }
        assert all(result[str(factor)]["axial-exact"][0] <= cap[0] + signal * 1e-14
                   for cap in result[str(factor)].values())
    return dict(reference_energy=signal, sse=error, bounds=result)


def study(report):
    identities, provenance = norm_sources(report)
    cases, totals, joint = [], Counter(), Counter()
    for operator in report["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        shape, reference, candidates = load_norm_operator(operator, identities)
        regions, channels = shape[:2]
        count = 32
        width = count * channels
        for region in range(regions):
            start = region * width
            source = tuple(reference[start + pos:start + width:count] for pos in range(count))
            record = {"operator": operator["operator"], "region": region, "channels": channels, "routes": {}}
            decisions = {}
            for mode in SCHEMES:
                values = candidates[mode]
                sites = [moments(ref, values[start + pos:start + width:count]) for pos, ref in enumerate(source)]
                result = region_decisions(sites)
                record["routes"][mode] = result | {"sites": sites}
                mode_decisions = decisions.setdefault(mode, {})
                for divisor in DIVISORS:
                    actual = result["sse"]*divisor**2 <= result["reference_energy"]
                    totals[f"{mode}/{divisor}/actual"] += int(actual)
                    for factor, estimates in result["bounds"].items():
                        for label, (error, floor) in estimates.items():
                            accepted = error*divisor**2 <= floor
                            assert not accepted or actual
                            key = f"{divisor}/{factor}/{label}"
                            totals[f"{mode}/{key}"] += int(accepted)
                            mode_decisions[key] = accepted
            for key, direct in decisions[SCHEMES[0]].items():
                winograd = decisions[SCHEMES[1]][key]
                label = ("both" if direct and winograd else SCHEMES[0] if direct else
                         SCHEMES[1] if winograd else "neither")
                joint[f"{key}/{label}"] += 1
            cases.append(record)
    assert len(cases) == 105 and len({case["operator"] for case in cases}) == 20
    return dict(provenance=provenance, records=cases, counts=totals, paired=joint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    archive_path = ARCHIVE / CAPTURE / "report.json.gz"
    report = json.loads(gzip.decompress(archive_path.read_bytes()))
    checked = controls()
    result = study(report) | {"controls": checked}
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"{checked} controls and {len(result['records'])} paired native regions", flush=True)


if __name__ == "__main__":
    main()
