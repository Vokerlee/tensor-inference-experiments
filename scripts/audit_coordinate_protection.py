"""Diagnose cancellation and compare protected coordinates at vector receivers."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from math import fsum, isclose, sqrt
from pathlib import Path
from random import Random

from coordinate_protection import (
    allocate, chord, conditioned_chord, credit, deflation_order, minimum_size, ratio_choice,
    signed_reach, signed_receiver_budget,
)
from learned_gemm_causal_scales import PROTOCOL, captured, compile_kernel, dot, gram, spectral_cap, tail_kernel
from learned_paired_prefix import sources
from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES
from ltx_norm2_lowering_comparison import EPSILON, compare, load_norm_operator, norm_sources
from ltx_resident_context_replay import ROOT, parent
from paired_prefix_bound import pair_energy
from parametric_receiver_admission import budget_coefficients, covered
from receiver_spectral_information import spectral_window


GEMM_COUNTS = (1, 2, 4, 8, 16)
NORM_CAPS = (1, 4, 16, 128)
DIVISORS = (128, 256)


def check_controls():
    count = 0
    for reference, error, divisor in product(product(range(-1, 3), repeat=3),
                                             product(range(3), repeat=3), (2, 4)):
        weights = credit(reference, error, divisor)
        order = sorted(range(3), key=lambda lane: -weights[lane])
        epsilon = 1
        limit = (4 * divisor**2 - 1) * sum(error) - 4 * epsilon
        optimum = next(width for width in range(4)
                       if any(chord(reference, error, chosen, epsilon) <= 1 / divisor**2
                              for chosen in combinations(range(3), width)))
        assert minimum_size(weights, limit, order) == optimum
        count += 1
    ref = (1.0, 1.0)
    old = (2.0, 2.0)
    new = (1.0, 2.0)
    assert compare(ref, old)[1] < compare(ref, new)[1]
    assert sum((a-b)**2 for a, b in zip(ref, old, strict=True)) > sum(
        (a-b)**2 for a, b in zip(ref, new, strict=True))
    for other in (old, new):
        a2 = fsum(a*a for a in ref) + 2 * EPSILON
        b2 = fsum(b*b for b in other) + 2 * EPSILON
        debt = fsum((a-b)**2 for a, b in zip(ref, other, strict=True))
        assert isclose(normalized_error(a2, b2, debt, 2 * EPSILON), compare(ref, other)[1]/2,
                       rel_tol=1e-12, abs_tol=1e-14)
    for squares, error, width in product(((0, 0, 1), (1, 4, 9), (0, 4, 4)),
                                          product(range(3), repeat=3), range(4)):
        loss = tuple(Fraction(value) for value in error)
        _, actual = ratio_choice(squares, loss, 1, width)
        expected = min(chord(tuple(sqrt(x) for x in squares), error, picked, 1)
                       for picked in combinations(range(len(squares)), width))
        assert isclose(actual, expected, rel_tol=1e-14)
        count += 1
    for curves in (((4, 3, 0), (3, 1, 0), (5, 3, 0)),
                   ((10, 9, 0), (5, 1, 0), (2, 1, 0))):
        for budget in range(7):
            widths, observed = allocate(curves, budget)
            options = (sum(curve[j] for curve, j in zip(curves, widths, strict=True))
                       for widths in product(range(3), repeat=3) if sum(widths) == budget)
            assert sum(widths) == budget and observed == min(options)
            count += 1
    for x, y, error, q, side in product(((-1, 1), (0, 0), (1, 1), (3, -1)),
                                         ((1, 0), (1, 1), (3, -1)), range(3), (2, 4), (-1, 1)):
        gramian = pair_energy(x, y)
        bins = 16
        actual = signed_reach(gramian, q, side, error, bins)
        expected = 0
        for k in range(1, bins + 1):
            t = Fraction(side * k, bins)
            limits = (min(0, t), max(0, t))
            expected_ok = covered((budget_coefficients(gramian, (error, 0, 0), q),), *limits)
            assert expected_ok == (error <= signed_receiver_budget(gramian, q, side, abs(t)))
            if expected_ok:
                expected = k
        assert actual == expected
        count += 1
    rng = Random(53)
    for _ in range(512):
        anchor = 2.0**rng.randint(-4, 4)
        candidate = 2.0**rng.randint(-4, 4)
        error = 2.0**rng.randint(-8, 8)
        q, r = sqrt(candidate), sqrt(error)

        def actual(a, b):
            ref2 = anchor + (q + a)**2 + b*b
            return 2 * (1 - (anchor + q*(q + a)) / sqrt((anchor + candidate) * ref2))

        limit = conditioned_chord(anchor, candidate, error)
        advance = max(-r, -error / q)
        assert isclose(actual(advance, sqrt(max(0.0, error-advance*advance))), limit,
                       rel_tol=1e-10, abs_tol=1e-14)
        radial = rng.uniform(-r, r)
        vertical = rng.uniform(0, sqrt(error-radial*radial))
        assert actual(radial, vertical) <= limit + 1e-14
        assert limit <= error / (anchor + error/4) + 1e-14
        count += 1
    return count + 3


def gates(reference, floor, actual, bound):
    options = dict(truth=(reference, actual), exact_error=(floor, actual),
                   exact_reference=(reference, bound), certificate=(floor, bound))
    verdicts = {}
    for divisor, sign in product((32, 64, 128), (-1, 1)):
        lo, hi = min(sign, 0), max(sign, 0)
        passed = {key: covered((budget_coefficients(energy, (loss, 0, 0), divisor),), lo, hi)
                  for key, (energy, loss) in options.items()}
        assert passed["truth"] or not any(passed.values())
        verdicts[f"{divisor}/{sign}"] = passed
    return verdicts


def gemm():
    prior, parent_sha = parent(ROOT / "reports/statistics/2026-12-17-protected-cohort-schedule",
                               "report.json.gz")
    spec = PROTOCOL.read_bytes()
    assert prior["source"]["protocol"] == sha256(spec).hexdigest()
    weights, inputs, bias, _, source = captured(json.loads(spec))
    full = compile_kernel(weights, "lane")
    tail = tail_kernel(full, 2)
    raw = sources(inputs, bias, full, tail, 2, 22)
    covariance = gram(tuple(zip(*tail.matrix, strict=True)))
    deflated = deflation_order(covariance, max(GEMM_COUNTS))
    reference_order = tuple(sorted(range(len(full.matrix)),
                                   key=lambda lane: (-dot(full.matrix[lane], full.matrix[lane]), lane)))
    results = []
    for mode, order in (("protected-reference", reference_order), ("deflated-tail", deflated)):
        for width in GEMM_COUNTS:
            selected = order[:width]
            hidden = tuple(i for i in range(len(full.matrix)) if i not in selected)
            submatrix = [[covariance[i][j] for j in hidden] for i in hidden]
            bound = spectral_window(submatrix, spectral_cap(submatrix))["upper"]
            rows = []
            for rec in prior["source"]["pairs"]:
                left, right = (raw[rec[label]] for label in ("left", "right"))
                reference = pair_energy(left["reference"], right["reference"])
                floor = pair_energy([left["reference"][i] for i in selected],
                                    [right["reference"][i] for i in selected])
                corrected = sum(right["errors"][i]**2 for i in hidden)
                previous = rec["error_bound"][0]
                actual = dot(right["errors"], right["errors"])
                upper = bound * dot(right["residual"], right["residual"])
                assert corrected <= min(actual, upper)
                rows.append(dict(left=rec["left"], right=rec["right"],
                                 without_overwrite=gates(reference, floor, actual, previous),
                                 overwrite=gates(reference, floor, corrected, upper),
                                 uncorrected=actual, corrected=corrected,
                                 original_upper=previous, corrected_upper=upper,
                                 sign_hint=dict(
                                     original=signed_reach(floor, 64, -1, previous, 16),
                                     repaired=signed_reach(floor, 64, -1, upper, 16),
                                     full_reference=signed_reach(reference, 64, -1, upper, 16),
                                     output_floor_zero=not signed_receiver_budget(floor, 64, -1))))
            results.append(dict(mode=mode, width=width, selected=selected, bound=bound, pairs=rows))
    return dict(layer=source["layer"], protocol=sha256(spec).hexdigest(),
                learned_parent=parent_sha, records=results)


def normalized_error(a2, b2, error, epsilon):
    a, b = sqrt(a2), sqrt(b2)
    difference = (a2 - b2) / (a + b)
    # First compute the chord of (x, sqrt(epsilon)) and remove the auxiliary axis.
    value = (error - difference**2) / (a * b) - epsilon * (difference / (a * b))**2
    assert value >= -1e-13
    return max(0.0, value)


def norm_site(reference, candidate, position):
    n = len(reference)
    epsilon = n * EPSILON
    errors = tuple((x - y)**2 for x, y in zip(reference, candidate, strict=True))
    if n < max(NORM_CAPS):
        raise ValueError("The fixed protection menu exceeds the native width.")
    prefix = tuple(range(n))
    spread = tuple(sorted(range(n), key=lambda lane: (lane % 128, lane // 128)))
    visible = tuple(sorted(range(n), key=lambda lane: (-abs(candidate[lane]), lane)))
    a2 = fsum(x*x for x in reference) + epsilon
    b2 = fsum(y*y for y in candidate) + epsilon
    all_error = fsum(errors)
    norm_delta = tuple((x - y) * (x + y) for x, y in zip(reference, candidate, strict=True))
    original = normalized_error(a2, b2, all_error, epsilon)
    factors = (1, 2, 4)
    baseline = {factor: conditioned_chord(epsilon, b2-epsilon, factor*all_error) for factor in factors}
    recovered = {}
    reserve = {}
    for divisor in DIVISORS:
        weights = credit(reference, errors, divisor)
        threshold = (4 * divisor**2 - 1) * fsum(errors) - 4 * epsilon
        oracle = tuple(sorted(range(n), key=lambda lane: (-weights[lane], lane)))
        orders = (("prefix", prefix), ("spread", spread), ("narrow-magnitude", visible), ("oracle", oracle))
        values = {label: minimum_size(weights, threshold, order) for label, order in orders}
        assert values["oracle"] <= min(values.values())
        comparison = {}
        for label, order in orders:
            stats = {}
            for size in NORM_CAPS:
                exact_lanes = tuple(sorted(order[:size]))
                if exact_lanes not in recovered:
                    subset = fsum(errors[lane] for lane in exact_lanes)
                    debt = max(0.0, all_error - subset)
                    repaired_b2 = b2 + fsum(norm_delta[lane] for lane in exact_lanes)
                    actual = normalized_error(a2, repaired_b2, debt, epsilon)
                    anchor = fsum(reference[lane]**2 for lane in exact_lanes) + epsilon
                    guard = debt / (anchor + debt/4)
                    candidate_tail = max(0.0, repaired_b2 - anchor)
                    observed = {factor: conditioned_chord(anchor, candidate_tail, factor*debt)
                                for factor in factors}
                    assert actual <= observed[1] + 1e-12 and observed[1] <= guard + 1e-12
                    recovered[exact_lanes] = actual, guard, observed
                actual, guard, observed = recovered[exact_lanes]
                assert (values[label] <= size) == (guard <= 1 / divisor**2)
                stats[size] = dict(actual=actual, chord=guard, conditioned=observed,
                                   worsened=actual > original + 1e-15)
            comparison[label] = stats
        reserve[divisor] = dict(minimum=values, protected=comparison)
    squares = tuple(value**2 for value in reference)
    curve = []
    for size in range(9):
        selected, upper = ratio_choice(squares, errors, epsilon, size)
        debt = max(0.0, all_error - fsum(errors[i] for i in selected))
        repaired_b2 = b2 + fsum(norm_delta[i] for i in selected)
        actual = normalized_error(a2, repaired_b2, debt, epsilon)
        assert actual <= upper + 1e-12
        if curve:
            assert upper <= curve[-1][1] + 1e-13
        curve.append((actual, upper))
    return dict(position=position, original=original, thresholds=reserve, curve=curve,
                conditioned_baseline=baseline)


def native():
    relative = f"{CAPTURE}/report.json.gz"
    ledger = (ARCHIVE / relative).read_bytes()
    manifest = json.loads((ARCHIVE / "index.json").read_bytes())
    match, = [item for item in manifest["files"] if item["archive"] == relative]
    assert sha256(ledger).hexdigest() == match["archive_sha256"]
    report = json.loads(gzip.decompress(ledger))
    identities, provenance = norm_sources(report)
    records = []
    totals = Counter()
    for operator in report["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        shape, reference, arrays = load_norm_operator(operator, identities)
        regions, channels = shape[:2]
        width = 32 * channels
        for region in range(regions):
            origin = region * width
            for mode in SCHEMES:
                candidate = arrays[mode]
                sites = [norm_site(reference[origin+pos:origin+width:32],
                                   candidate[origin+pos:origin+width:32], pos) for pos in range(32)]
                profiles = {}
                for divisor in DIVISORS:
                    values = [site["thresholds"][divisor] for site in sites]
                    cutoffs = {}
                    for label in values[0]["minimum"]:
                        for size in NORM_CAPS:
                            profile = f"{label}/{size}"
                            per_site = [row["protected"][label][size] for row in values]
                            pooled = fsum(cell["actual"] for cell in per_site) / 32
                            upper = fsum(cell["chord"] for cell in per_site) / 32
                            site_passes = sum(row["minimum"][label] <= size for row in values)
                            worsened = sum(cell["worsened"] for cell in per_site)
                            observed = {factor: fsum(cell["conditioned"][factor] for cell in per_site) / 32
                                        for factor in (1, 2, 4)}
                            cutoffs[profile] = dict(actual=pooled, bound=upper, sites=site_passes,
                                                    conditioned=observed, worsened=worsened)
                            prefix = f"{mode}/{divisor}/{profile}"
                            totals[prefix + "/actual"] += pooled <= 1 / divisor**2
                            totals[prefix + "/bound"] += upper <= 1 / divisor**2
                            totals[prefix + "/sites"] += site_passes
                            totals[prefix + "/worsened"] += worsened
                            for factor, score in observed.items():
                                totals[prefix + f"/conditioned/{factor}"] += score <= 1 / divisor**2
                    profiles[divisor] = dict(cutoffs=cutoffs, required={
                        label: [row["minimum"][label] for row in values] for label in values[0]["minimum"]})
                curves = [site["curve"] for site in sites]
                caps = tuple(tuple(bounds for _, bounds in curve) for curve in curves)
                allocation = {}
                for uniform in (1, 2, 4):
                    widths, total = allocate(caps, 32 * uniform)
                    exact = fsum(curve[k][0] for k, curve in zip(widths, curves, strict=True))
                    balance = fsum(curve[uniform][1] for curve in curves)
                    assert exact <= total + 1e-12 and total <= balance + 1e-12
                    allocation[uniform] = dict(widths=widths, actual=exact / 32,
                                               bound=total / 32, balanced=balance / 32)
                    for divisor in DIVISORS:
                        prefix = f"{mode}/{divisor}/{uniform}"
                        totals[prefix + "/pooled"] += total / 32 <= 1 / divisor**2
                        totals[prefix + "/balanced"] += balance / 32 <= 1 / divisor**2
                original = fsum(row["original"] for row in sites) / 32
                baseline = {factor: fsum(row["conditioned_baseline"][factor] for row in sites) / 32
                            for factor in (1, 2, 4)}
                assert original <= baseline[1] + 1e-12
                for divisor in DIVISORS:
                    totals[f"{mode}/{divisor}/no-repair/actual"] += original <= 1 / divisor**2
                    for factor, score in baseline.items():
                        totals[f"{mode}/{divisor}/no-repair/conditioned/{factor}"] += score <= 1 / divisor**2
                records.append(dict(operator=operator["operator"], region=region, lowering=mode,
                                    channels=channels, original=original, conditioned_baseline=baseline,
                                    choices=profiles, allocation=allocation))
    assert len(records) == 210
    return dict(source=sha256(ledger).hexdigest(), provenance=provenance, records=records, totals=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    report = dict(controls=check_controls(), gemm=gemm(), normalized=native())
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(report["controls"], "controls and", len(report["normalized"]["records"]),
          "paired learned convolution/normalization records.")


if __name__ == "__main__":
    main()
