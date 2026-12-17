"""Price useful wide output panels with matched LTX normalized receivers."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import frexp, fsum, ldexp, prod, sqrt
from pathlib import Path

from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES
from ltx_norm2_lowering_comparison import EPSILON, compare, load_norm_operator, norm_sources
from protected_normalization_radius import capped_chord, check_capped_controls, check_controls, point_limit, radius


PANEL = 128
DIVISORS = (64, 128, 256, 512)
SOURCES = ("min", "group-min", "exponents", "per-site")
INFLATIONS = (1, 2, 4)
PEAK_PROFILES = ("peak-exponents", "peak-per-site")


def floors(norms):
    group_min = [min(norms[i:i+4]) for i in range(0, len(norms), 4)]
    exponent_cap = [ldexp(1.0, frexp(x)[1] - 1) for x in norms]
    return ([min(norms)] * len(norms),
            [group_min[i//4] for i in range(len(norms))],
            exponent_cap, norms)


def score(reference, candidate, wide):
    channels, sites = len(reference[0]), len(reference)
    epsilon = channels * EPSILON
    protected = [sqrt(fsum(x*x for x in row[:wide]) + epsilon) for row in reference]
    error = [fsum((a-b)**2 for a, b in zip(ref[wide:], cand[wide:], strict=True))
             for ref, cand in zip(reference, candidate, strict=True)]
    actual = fsum(compare(ref, ref[:wide] + cand[wide:])[1]
                  for ref, cand in zip(reference, candidate, strict=True)) / channels
    pointwise = fsum(point_limit(norm*norm, loss)
                     for norm, loss in zip(protected, error, strict=True))
    assert actual <= pointwise + 2e-11
    cap = fsum(error)
    peak = max(error)
    bounds = floors(protected)
    capped = {key: {} for key in PEAK_PROFILES}
    for key, floor in zip(PEAK_PROFILES, bounds[2:], strict=True):
        for inflation in INFLATIONS:
            limit, allocation = capped_chord(floor, inflation*cap, inflation*peak)
            achieved = fsum(point_limit(a*a, e) for a, e in zip(floor, allocation, strict=True))
            assert limit + 2e-11 >= achieved
            assert limit + 2e-11 >= pointwise
            capped[key][str(inflation)] = limit
    values = {}
    for value in DIVISORS:
        goal = sites / value**2
        eligible = actual <= goal
        thresholds = [radius(floor, goal)[0] for floor in bounds]
        assert all(x <= thresholds[-1] * (1 + 1e-10) for x in thresholds[:-1])
        assert all(cap > threshold * (1 - 1e-12) or eligible for threshold in thresholds)
        assert not (pointwise <= goal and not eligible)
        values[str(value)] = dict(actual=eligible, exact_site_energy=pointwise <= goal,
                                  radii=dict(zip(SOURCES, thresholds, strict=True)))
    return dict(max_site_to_min=max(protected) / min(protected), energy=cap, peak_energy=peak, capped=capped,
                actual_absolute_rms=sqrt(actual / sites),
                pointwise_absolute_rms=sqrt(pointwise / sites), decisions=values)


def transpose_region(values, offset, channels, sites):
    return [list(values[offset+i:offset+channels*sites:sites]) for i in range(sites)]


def possible_savings(records):
    out = []
    for mode in SCHEMES:
        for divisor in DIVISORS:
            for profile in ("actual", "exact_site_energy", *SOURCES, *PEAK_PROFILES):
                for inflation in ((1,) if profile in ("actual", "exact_site_energy") else INFLATIONS):
                    summary = Counter()
                    for row in records:
                        costs = row["narrow_issues_per_panel"][mode]
                        head = row["modes"][mode]
                        for wider, observed in enumerate(head):
                            budget = observed["decisions"][str(divisor)]
                            if profile in ("actual", "exact_site_energy"):
                                admit = budget[profile]
                            elif profile in PEAK_PROFILES:
                                admit = observed["capped"][profile][str(inflation)] <= row["sites"] / divisor**2
                            else:
                                admit = inflation * observed["energy"] <= budget["radii"][profile]
                            if admit:
                                remaining = row["panels"] - wider
                                summary["all_narrow"] += wider == 0
                                summary["can_narrow"] += remaining > 0
                                summary["remaining_panels"] += remaining
                                summary["narrow_issue_opportunity"] += remaining * costs
                                break
                    out.append(dict(mode=mode, divisor=divisor, observer=profile, inflation=inflation,
                                    **{k: summary[k] for k in ("all_narrow", "can_narrow", "remaining_panels",
                                                                "narrow_issue_opportunity")}))
    return out


def study():
    relative = f"{CAPTURE}/report.json.gz"
    ledger = (ARCHIVE / relative).read_bytes()
    manifest = json.loads((ARCHIVE / "index.json").read_bytes())
    match, = [item for item in manifest["files"] if item["archive"] == relative]
    assert sha256(ledger).hexdigest() == match["archive_sha256"]
    report = json.loads(gzip.decompress(ledger))
    identities, provenance = norm_sources(report)
    records = []
    for operator in report["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        shape, references, arrays = load_norm_operator(operator, identities)
        regions, channels = shape[:2]
        sites = prod(shape[2:])
        panels = -(-channels // PANEL)
        narrow = {row["scheme"]: row["integer_partial_vectors"] for row in operator["schemes"]
                  if row["scheme"] in SCHEMES}
        work = {mode: narrow[mode] // (regions * panels) for mode in SCHEMES}
        assert all(work[mode] * regions * panels == narrow[mode] for mode in SCHEMES)
        for region in range(regions):
            origin = region * channels * sites
            reference = transpose_region(references, origin, channels, sites)
            decisions = {}
            for mode in SCHEMES:
                candidate = transpose_region(arrays[mode], origin, channels, sites)
                decisions[mode] = [score(reference, candidate, min(channels, h*PANEL))
                                   for h in range(panels+1)]
                assert decisions[mode][-1]["actual_absolute_rms"] == decisions[mode][-1]["energy"] == 0
                assert all(a["energy"] >= b["energy"] for a, b in zip(decisions[mode], decisions[mode][1:]))
            records.append(dict(operator=operator["operator"], region=region, channels=channels,
                                panels=panels, sites=sites, narrow_issues_per_panel=work, modes=decisions))
    assert len(records) == 105 and len({row["operator"] for row in records}) == 20
    return dict(provenance=provenance, records=records, summaries=possible_savings(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = check_controls()
    result = study()
    for item in result["summaries"]:
        print(json.dumps(item), flush=True)
    result["controls"] = checks
    result["capped_controls"] = check_capped_controls()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(f"Checked {checks} independent controls and {len(result['records'])} convolution regions.",
          flush=True)


if __name__ == "__main__":
    main()
