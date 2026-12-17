"""Audit weighted residual-energy routing on fixed matrix and vector cuts."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from audit_address_observer import frozen_layouts, frozen_partition, identity_key
from audit_receiver_partitions import fixtures, positions
from dyadic_activation_codebook import E2M1, E4M3FN
from dyadic_bucket_receiver import (
    BucketGeometry, BucketObservation, CenteredBuckets, WeightedGroupReceiver, compress_energies, split_energy,
)
from dyadic_packet_ceiling import minimum_bound
from dyadic_partition_receiver import relative_risk
from dyadic_signed_observer import exact_outputs, prepare, square_norm
from observed_receiver_box import Box, difference, joint_risk, relu_box
from packet_residual_envelope import partition
from quantizer_cell_reflections import alternate


ROOT = Path(__file__).resolve().parents[1]
CUTS = ("pooled", "address", "group", "lane")
FORMATS = ("int8", "int4", "e4m3-pot", "e2m1-pot")
DIVISORS = (16, 32, 64, 128)
RATES = (512, 2048)
WEIGHTED = ((0, 1), (1, 0), (0, 2), (2, 0))


def controls():
    checked = 0
    for columns in (((1, 3), (0, 2), (2, -2), (-1, 4), (0, 1)),
                    ((2, 2), (-2, -2), (1, -3), (4, 1), (-2, 0))):
        matrix = np.asarray(columns, dtype=object).T
        signs = np.asarray((1, -1, 1, -1, 1))
        sizes = (2, 3)
        for groups in ([[0, 1], [2, 3, 4]], [[0], [1], [2, 4], [3]]):
            layout = frozen_partition(groups, sizes)
            for scheme in CUTS[1:]:
                observation = split_energy(matrix, signs, layout, sizes, scheme)
                for powers in ((0, 0), *WEIGHTED):
                    plan = WeightedGroupReceiver.compile(matrix, layout, signs, 0, observation, powers)
                    for raw in product((-3, -1, 0, 2), repeat=5):
                        residual = np.asarray(raw, dtype=object)
                        sums = plan.receiver.sums(residual)
                        assert square_norm(residual) == sum(observation.energy(residual))
                        actual = square_norm(matrix @ residual)
                        for bound, scale in plan.bounds(sums, observation.energy(residual)).values():
                            assert actual * scale <= bound
                            checked += 1
    assert E4M3FN.codes[-1] == 448 * 512 and E2M1.codes[-1] == 12
    assert E2M1.packet_row((0, 1, 2, -3), ((0, 4),)) == ((0, 4, 8, -12), 2, (-1,))
    for table in (E4M3FN, E2M1):
        for radius in range(1, 21):
            source = tuple(range(-radius, radius+1))
            spans = ((0, len(source)),)
            codes, binary, _ = table.packet_row(source, spans)
            lifted = tuple(value << binary for value in source)
            signs = tuple((-1)**index for index in range(len(source)))
            lower, upper = table.signed_cells(lifted, codes, spans, signs, binary)
            for original, code, sign, lo, hi in zip(source, codes, signs, lower, upper, strict=True):
                for candidate, decoded in zip(source, codes, strict=True):
                    valid = decoded == code and (code != 0 or (candidate < 0) == (original < 0))
                    point = sign * (code - (candidate << binary))
                    assert valid == (lo <= point <= hi)
                    checked += 1
    return checked + 2


def encoded_inputs(case, spans):
    result = {}
    for name in FORMATS:
        if name.startswith("int"):
            result[name] = [(row, codes, 0) for row, codes in zip(case.inputs, case.encode(int(name[3:])), strict=True)]
        else:
            table = E4M3FN if name == "e4m3-pot" else E2M1
            rows = []
            for row in case.inputs:
                encoded, exponent, _ = table.packet_row(row, spans)
                rows.append((tuple(value << exponent for value in row), encoded, exponent))
            result[name] = rows
    return result


def refine(layout, labels, sizes):
    groups = []
    for group in layout.groups:
        for index in range(2):
            subset = [lane for lane in group if labels[lane] == index]
            if subset:
                groups.append(subset)
    return frozen_partition(groups, sizes)


def serial(plan_count, groups, width, lanes, tries, case, accepted, rate):
    source = 4*width + 3*groups
    vector = 2*lanes + tries*(2*groups**2 + 4*plan_count)
    return (-(-source // rate) + -(-vector // rate)
            + case.K256 + (0 if accepted else case.K128))


def tail_cost(plan, sums, energy):
    # Compare only the tail charge for a cheap profile selector:
    # inverse-lift stability is fixed and cancels in this ratio.
    receiver = plan.receiver
    score = receiver.tail_ceiling * plan.remaining(sums, energy)
    scale = plan.metric_scale * receiver.common**2
    return score, scale


def metadata_tests(plans, sums, energy, centered, error):
    tests = {}
    exact = None if centered is None else centered.numerators(sums, energy)
    for bits in (4, 8):
        raw = compress_energies(energy, bits)
        tests[f"raw{bits}"] = minimum_bound(plan.bounds(sums, raw)["packed16"] for plan in plans)
        if exact is None:
            continue
        post = compress_energies(exact, bits)
        best = []
        for plan in plans:
            assert plan.projected_remaining(exact, centered.common) == plan.remaining(sums, energy)
            remaining = plan.projected_remaining(post, centered.common)
            best.append(plan.bounds_remaining(sums, remaining)["packed16"])
        tests[f"centered{bits}"] = minimum_bound(best)
    assert all(error * divisor <= upper for upper, divisor in tests.values())
    return tests


def vector_tests(case, plans, sums, energy, candidate, reference, bound):
    if case.receiver != "local":
        return {}
    boxes = []
    for plan in plans:
        remaining = plan.remaining(sums, energy)
        intervals = plan.reference_boxes(sums, remaining, candidate)
        assert all(box.contains(value) for box, value in zip(intervals, reference, strict=True))
        boxes.append(intervals)
    intersection = tuple(Box(max(x.lo for x in coords), min(x.hi for x in coords))
                         for coords in zip(*boxes, strict=True))
    output = tuple(max(0, int(value)) for value in candidate)
    exact = tuple(max(0, int(value)) for value in reference)
    mapped = tuple(relu_box(box) for box in intersection)
    probes = {"relu": (output, exact, mapped, 1)}
    if case.domain == "sana":
        probes["relu-horizontal"] = (tuple(output[i + 1] - output[i] for i in (0, 2)),
                                     tuple(exact[i + 1] - exact[i] for i in (0, 2)),
                                     tuple(difference(mapped[i], mapped[i + 1]) for i in (0, 2)), 2)
    result = {}
    for cut, (y, r, intervals, dilation) in probes.items():
        assert all(box.contains(value) for box, value in zip(intervals, r, strict=True))
        error, signal = square_norm(a-b for a, b in zip(y, r, strict=True)), square_norm(r)
        ceiling, scale = bound
        assert error * scale <= dilation * ceiling
        measured = {}
        for divisor in DIVISORS:
            passes = error*divisor**2 <= signal
            norm = (divisor+1)**2 * dilation * ceiling <= square_norm(y)*scale
            axis = joint_risk(y, intervals, divisor) <= 0
            assert passes or not (norm or axis)
            measured[divisor] = (passes, norm, axis)
        result[cut] = measured
    return result


def assess(case, frozen, counters):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    matrix, exponent, _ = prepare(weights, allow_wide=weights.shape[0] <= 4)
    bias = np.asarray(case.exact_bias or (0,)*matrix.shape[0], dtype=object)
    weight_scale = 1 << exponent
    signs = np.asarray(frozen["signs"])
    sizes = partition(case.scale_groups, matrix.shape[1], 256)
    spans = positions(sizes)
    cases = {}
    for name, candidates in encoded_inputs(case, spans).items():
        raw, encoded, scale = zip(*candidates, strict=True)
        reference = exact_outputs(matrix, raw)*weight_scale
        calculated = exact_outputs(matrix, encoded)*weight_scale
        cases[name] = [
            (a, b, y+(bias << precision), r+(bias << precision), square_norm(y-r),
             square_norm(r+(bias << precision)), precision)
            for a, b, y, r, precision in zip(raw, encoded, calculated, reference, scale, strict=True)
        ]

    examples = {(row["budget"], row["row"]): row["reflection"]["candidate"]
                for row in frozen["records"] if row["reflection"] and row["reflection"]["candidate"] is not None}
    reports = []
    for budget in (0, 24):
        layout = frozen_partition(frozen["layouts"][str(budget)], sizes)
        width = matrix.shape[1]
        pooled = BucketObservation(np.zeros(width, dtype=int), 1)
        baseline = WeightedGroupReceiver.compile(matrix, layout, signs, exponent, pooled, (0,))
        for scheme in CUTS:
            observation = pooled if scheme == "pooled" else split_energy(matrix, signs, layout, sizes, scheme)
            if scheme == "pooled":
                plans = [baseline]
            else:
                geometry = BucketGeometry.prepare(matrix, layout, signs, exponent, observation)
                plans = [geometry.weighted(powers) for powers in ((0, 0), *WEIGHTED)]
            centered = CenteredBuckets.compile(layout, observation)
            rows = []
            for name, values in cases.items():
                for i, (raw, encoded, y, r, error, signal, precision) in enumerate(values):
                    residual = np.asarray(encoded, dtype=object) - raw
                    formula = baseline.receiver.sums(residual)
                    energy = observation.energy(residual)
                    assert sum(energy) == square_norm(residual)
                    candidate_energy = square_norm(y)
                    bounds = [plan.bounds(formula, energy)["packed16"] for plan in plans]
                    minimum = minimum_bound(bounds)
                    assert all(error * divisor <= upper for upper, divisor in bounds)
                    assert bounds[0][0]*minimum[1] >= minimum[0]*bounds[0][1]
                    tails = [tail_cost(plan, formula, energy) for plan in plans]
                    cheapest = tails.index(minimum_bound(tails))
                    chosen = bounds[cheapest]
                    geometric = [plan.diagnostic(formula, energy, y, candidate_energy) for plan in plans]
                    compact = metadata_tests(plans, formula, energy, centered, error)
                    vector = vector_tests(case, plans, formula, energy, y, r, minimum)
                    known = examples.get((budget, i)) if name == "int8" else None
                    separated = known is not None and energy != observation.energy(np.asarray(encoded, dtype=object)-known)
                    witness = None
                    if case.domain == "gemm-fixed" and budget == 24 and scheme != "pooled" and name != "int4":
                        local = refine(layout, observation.labels, sizes)
                        if name == "int8":
                            codebook, limit = None, 64
                        elif name == "e4m3-pot":
                            codebook, limit = E4M3FN, 64
                        else:
                            codebook, limit = E2M1, 16
                        if limit**2 * error <= signal:
                            witness = alternate(matrix, exponent, signs, local, spans, raw, encoded, 8, y,
                                                20261217 + i, 12, axis=plans[cheapest].receiver.adverse_axis,
                                                codebook=codebook, source_lift=precision, divisor=limit)
                            if witness and witness["candidate"] is not None:
                                test = np.asarray(encoded, dtype=object)-witness["candidate"]
                                assert np.array_equal(formula, baseline.receiver.sums(test))
                                assert energy == observation.energy(test)
                                witness.update(original=raw, codes=encoded, buckets=observation.labels.tolist())
                    results = {}
                    for divisor in DIVISORS:
                        actual = error * divisor**2 <= signal
                        packed = (divisor+1)**2 * minimum[0] <= candidate_energy * minimum[1]
                        cheap = (divisor+1)**2 * chosen[0] <= candidate_energy * chosen[1]
                        full = any(relative_risk(g, divisor)[0] < -1e-9 for g in geometric if g is not None)
                        assert actual or not (packed or full)
                        assert packed or not cheap
                        collision = bool(actual and witness and witness["candidate"] is not None
                                         and witness["error"]*divisor**2 > witness["signal"])
                        assert not (collision and (packed or full))
                        key = f"{case.domain}/{case.route}/{case.receiver}/{budget}/{scheme}/{name}/{divisor}"
                        for label, item in (("cases", 1), ("actual", actual), ("packed", packed),
                                            ("selected", cheap), ("ellipsoid", full), ("old-separated", separated),
                                            ("old-examples", known is not None), ("same-message", collision)):
                            counters[f"{key}/{label}"] += int(item)
                        if case.domain != "sana":
                            for rate in RATES:
                                counters[f"{key}/serial-all/{rate}"] += serial(observation.count, len(layout.groups),
                                                                               width, len(y), len(plans),
                                                                               case, packed, rate)
                                counters[f"{key}/serial-selected/{rate}"] += serial(observation.count, len(layout.groups),
                                                                                    width, len(y), 1, case, cheap, rate)
                        for mode, (ceiling, denominator) in compact.items():
                            admitted = (divisor+1)**2 * ceiling <= candidate_energy * denominator
                            assert packed or not admitted
                            counters[f"{key}/{mode}"] += int(admitted)
                        for cut, comparisons in vector.items():
                            for mode, value in zip(("actual", "norm", "box"), comparisons[divisor], strict=True):
                                counters[f"{key}/vector/{cut}/{mode}"] += int(value)
                        results[divisor] = (actual, packed, cheap, full, collision)
                    rows.append(dict(format=name, row=i, lattice=precision, error=error, signal=signal,
                                     bounds=bounds, selected=cheapest, energy=energy, compact=compact, vector=vector,
                                     tested=results, separated=bool(separated), collision=witness))
            reports.append(dict(scheme=scheme, budget=budget, groups=len(layout.groups),
                                bucket_sizes=np.bincount(observation.labels, minlength=observation.count).tolist(),
                                labels=observation.labels.tolist(), rows=rows))
    return dict(domain=case.domain, route=case.route, receiver=case.receiver, identity=case.identity, reports=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    checked = controls()
    frozen, counters = frozen_layouts(), Counter()
    cases = []
    for case in fixtures():
        cases.append(assess(case, frozen[identity_key(case)], counters))
        if len(cases) % 25 == 0:
            print(f"Verified {len(cases)} learned geometry cases", flush=True)
    assert len(cases) == len(frozen) == 199
    report = dict(controls=checked, cases=cases, counts=counters, numpy=np.__version__)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(
        gzip.compress(json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
    )
    print(f"{checked} exact controls and {len(cases)} learned geometry cases", flush=True)


if __name__ == "__main__":
    main()
