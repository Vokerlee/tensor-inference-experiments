"""Measure one- and two-bit sparse observations on fixed receiving cuts."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_address_observer import frozen_layouts, frozen_partition, identity_key
from audit_bucket_receiver import encoded_inputs, refine
from audit_receiver_partitions import fixtures, positions
from dyadic_activation_codebook import E2M1, E4M3FN
from dyadic_candidate_norm import CandidateNormEnvelope, SuffixNormEnvelope
from dyadic_packet_ceiling import minimum_bound
from dyadic_partition_receiver import PartitionReceiver
from dyadic_sign_interval_receiver import SparseIntervalReceiver, choose_coordinates, minimum_group_energy
from dyadic_signed_observer import exact_outputs, prepare, square_norm
from observed_receiver_box import Box
from packet_residual_envelope import partition
from quantizer_cell_reflections import alternate
from quantizer_cell_support import signed_cell


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-bucket-receiver"
MODES = ("cell", "sign", "sign-band", "exact")
BUDGETS = (4, 12, 24)
DIVISORS = (16, 32, 64, 128)


def interval(value, cell, kind):
    if kind == "cell":
        return cell
    if kind == "exact":
        return Box(value, value)
    lo, hi = (max(0, cell.lo), cell.hi) if value >= 0 else (cell.lo, min(-1, cell.hi))
    if kind == "sign-band":
        middle = (lo + hi) // 2
        lo, hi = (lo, middle) if value <= middle else (middle + 1, hi)
    result = Box(lo, hi)
    assert result.contains(value)
    return result


def controls():
    tested = 0
    for a, b, c, d, z in product(range(-2, 3), repeat=5):
        boxes = (Box(min(a, b), max(a, b)), Box(min(c, d), max(c, d)))
        winner = minimum_group_energy(z, 2, boxes)
        # Compare with an independent dense rational grid on the closed
        # two-variable domain. The optimum coordinates have denominators
        # 2, 3 or 4, so a grid of twelfths includes them exactly.
        candidates = ((x, y) for x in range(12*boxes[0].lo, 12*boxes[0].hi+1)
                      for y in range(12*boxes[1].lo, 12*boxes[1].hi+1))
        brute = min(2*(x*x+y*y) + (12*z-x-y)**2 for x, y in candidates)
        assert 288*winner == brute
        tested += 1
    matrix = np.asarray(((1, 0, 3, 5, -2), (0, 2, 4, 2, 1)), dtype=object)
    gram = matrix @ matrix.T
    sizes = (3, 2)
    signs = np.asarray((1, -1, 1, 1, -1))
    layout = frozen_partition([[0, 1, 2], [3, 4]], sizes)
    picked = choose_coordinates(matrix, signs, layout, 3)
    plan = SparseIntervalReceiver.compile(matrix, gram, layout, signs, 0, picked)
    base = PartitionReceiver.compile(matrix, gram, layout, signs, 0)
    for row in product((-3, -1, 0, 2), repeat=5):
        delta = np.asarray(row, dtype=object)
        sums = base.sums(delta)
        energy = square_norm(delta)
        actual = square_norm(matrix @ delta)
        for kind in MODES:
            boxes = tuple(interval(int(signs[index])*row[index], Box(-3, 3), kind) for index in picked)
            upper, denom = plan.bound(sums, energy, boxes)
            assert actual*denom <= upper
            tested += 1
    bias = np.asarray((3, -2), dtype=object)
    norm = CandidateNormEnvelope.compile(matrix, bias, base)
    for row in product((-2, 0, 3), repeat=5):
        original = np.asarray(row, dtype=object)
        sums, tail = base.observe(original, square_norm(original))
        for lift in (0, 2):
            bounds = norm.range(sums, tail, lift)
            exact = square_norm(matrix @ original + (bias << lift))
            assert bounds[0]**2 <= exact*norm.common**2 <= bounds[1]**2
            tested += 1
    tail = frozen_partition([[0, 1]], (2,))
    suffix = SuffixNormEnvelope.compile(matrix[:, 3:], tail, signs[3:], 0)
    for row in product((-2, 0, 3), repeat=5):
        original = np.asarray(row, dtype=object)
        observed = matrix[:, :3] @ original[:3] + bias
        limits = suffix.range(observed, original[3:])
        exact = square_norm(matrix @ original + bias)
        assert limits[0]**2 <= exact*suffix.common**2 <= limits[1]**2
        tested += 1
    return tested


def archive():
    index = json.loads((PARENT / "index.json").read_bytes())
    payload = (PARENT / "evidence.zip").read_bytes()
    item, = (value for value in index["files"] if value["archive"] == "evidence.zip")
    assert item["sha256"] == sha256(payload).hexdigest()
    with ZipFile(PARENT / "evidence.zip") as bundle:
        data = json.loads(gzip.decompress(bundle.read("report.json.gz")))
    return {identity_key(case): case for case in data["cases"]}


def cell_boxes(raw, q, name, spans, signs, lift):
    if name.startswith("int"):
        return tuple(Box(int(lo), int(hi)) for lo, hi in zip(
            *signed_cell(raw, q, int(name[3:]), spans, signs, True), strict=True
        ))
    table = E4M3FN if name == "e4m3-pot" else E2M1
    return tuple(Box(lo, hi) for lo, hi in zip(
        *table.signed_cells(raw, q, spans, signs, lift, symmetric_peak=True), strict=True
    ))


def separate(raw, q, signs, coordinates, cells, kind, witness):
    if witness is None:
        return None
    other = witness["candidate"]
    assert witness["original"] == list(raw) and witness["codes"] == list(q)
    return any(interval(int(signs[i])*(q[i]-raw[i]), cells[i], kind)
               != interval(int(signs[i])*(q[i]-other[i]), cells[i], kind) for i in coordinates)


def known_pairs(case):
    examples = {}
    for plan in case["reports"]:
        if plan["budget"] == 24:
            for row in plan["rows"]:
                attempt = row["collision"]
                if attempt and attempt["candidate"] is not None:
                    examples.setdefault((row["format"], row["row"]), {})[plan["scheme"]] = attempt
    return examples


def prefix_plans(matrix, exponent, signs, sizes, layout):
    count = len(sizes)
    choices = sorted({count // 3, 2 * count // 3} - {0, count})
    plans = []
    for prefix in choices:
        offset = sum(sizes[:prefix])
        groups = [tuple(i-offset for i in group) for packet in layout.packets[prefix:] for group in packet]
        tail = frozen_partition(groups, sizes[prefix:])
        plan = SuffixNormEnvelope.compile(matrix[:, offset:], tail, signs[offset:], exponent)
        plans.append((prefix, offset, plan))
    return plans


def prefix_ranges(matrix, factor, bias, q, lift, plans, complete_energy):
    values = np.asarray(q, dtype=object)
    results = {}
    for prefix, start, plan in plans:
        seen = exact_outputs(matrix[:, :start], [q[:start]])[0] * factor + (bias << lift)
        low, high = plan.range(seen, values[start:])
        assert low**2 <= complete_energy*plan.common**2 <= high**2
        results[prefix] = (low**2, high**2, plan.common**2)
    return results


def decide_with_norm(upper, den, divisor, available):
    low2, high2, scale = available
    threshold = (divisor+1)**2 * upper * scale
    return threshold <= low2*den, threshold > high2*den


def assess(case, frozen, previous, counters):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    matrix, exponent, gram = prepare(weights, allow_wide=weights.shape[0] <= 4)
    bias = np.asarray(case.exact_bias or (0,)*matrix.shape[0], dtype=object)
    factor = 1 << exponent
    signs = np.asarray(frozen["signs"])
    sizes = partition(case.scale_groups, matrix.shape[1], 256)
    spans = positions(sizes)
    layout = frozen_partition(frozen["layouts"]["24"], sizes)
    base = PartitionReceiver.compile(matrix, gram, layout, signs, exponent)
    candidate_norm = CandidateNormEnvelope.compile(matrix, bias, base)
    prefix = prefix_plans(matrix, exponent, signs, sizes, layout)
    plans = {n: SparseIntervalReceiver.compile(matrix, gram, layout, signs, exponent,
                                               choose_coordinates(matrix, signs, layout, n)) for n in BUDGETS}
    witnesses = known_pairs(previous)
    previous_plans = {row["scheme"]: row for row in previous["reports"] if row["budget"] == 24}
    reports = []
    for fmt, records in encoded_inputs(case, spans).items():
        raw, encoded, scale = zip(*records, strict=True)
        reference = exact_outputs(matrix, raw)*factor
        candidate = exact_outputs(matrix, encoded)*factor
        for row, (x, q, lifted, r, y) in enumerate(zip(raw, encoded, scale, reference, candidate, strict=True)):
            delta = np.asarray(q, dtype=object)-x
            energy = square_norm(delta)
            sums, remaining = base.observe(delta, energy)
            pooled = base.bounds(sums, remaining)["packed16"]
            err = square_norm(y-r)
            y = y + (bias << lifted)
            r = r + (bias << lifted)
            exact_energy, candidate_energy = square_norm(r), square_norm(y)
            assert err * pooled[1] <= pooled[0]
            cells = cell_boxes(x, q, fmt, spans, signs, lifted)
            q_sums, q_remaining = base.observe(np.asarray(q, dtype=object), square_norm(q))
            available = candidate_norm.range(q_sums, q_remaining, lifted)
            assert available[0]**2 <= candidate_energy*base.common**2 <= available[1]**2
            preissue_norm2 = (available[0]**2, available[1]**2, base.common**2)
            prefix_norm2 = prefix_ranges(matrix, factor, bias, q, lifted, prefix, candidate_energy)
            report = dict(format=fmt, row=row, err=err, signal=exact_energy, caps=[],
                          preissue_norm2=preissue_norm2, prefix_norm2=prefix_norm2)
            for budget, plan in plans.items():
                measured = {}
                for mode in MODES:
                    intervals = tuple(interval(int(signs[i]) * int(delta[i]), cells[i], mode) for i in plan.coordinates)
                    upper, den = minimum_bound((pooled, plan.bound(sums, energy, intervals)))
                    assert err * den <= upper
                    differences = {route: separate(x, q, signs, plan.coordinates, cells, mode, witness)
                                   for route, witness in witnesses.get((fmt, row), {}).items()}
                    found = None
                    if (case.domain, fmt, budget, mode) == ("gemm-fixed", "e2m1-pot", 24, "sign-band"):
                        limit = 16
                        if limit**2 * err <= exact_energy:
                            old = previous_plans["group"]
                            local = refine(layout, old["labels"], sizes)
                            reported = [(i, box.lo, box.hi) for i, box in zip(plan.coordinates, intervals, strict=True)]
                            found = alternate(matrix, exponent, signs, local, spans, x, q, 4, y, 20261217 + row,
                                              12, axis=base.adverse_axis, codebook=E2M1, source_lift=lifted,
                                              divisor=limit, reported_intervals=reported)
                            if found and found["candidate"] is not None:
                                changed = np.asarray(q, dtype=object) - found["candidate"]
                                assert np.array_equal(base.sums(changed), sums) and square_norm(changed) == energy
                                assert all(interval(int(signs[i])*int(changed[i]), cells[i], mode) == box
                                           for i, box in zip(plan.coordinates, intervals, strict=True))
                                found.update(original=x, codes=q, coordinates=plan.coordinates,
                                             signs=signs.tolist(), bucket_labels=old["labels"])
                    tests, preissue, checkpoints = {}, {}, {}
                    for divisor in DIVISORS:
                        true = divisor**2 * err <= exact_energy
                        packed = (divisor+1)**2 * upper <= candidate_energy*den
                        original = (divisor+1)**2 * pooled[0] <= candidate_energy*pooled[1]
                        collision = bool(true and found and found["candidate"] is not None
                                         and found["error"]*divisor**2 > found["signal"])
                        assert not ((packed and not true) or (original and not packed) or (packed and collision))
                        key = f"{case.domain}/{case.route}/{case.receiver}/{fmt}/{budget}/{mode}/{divisor}"
                        early, impossible = decide_with_norm(upper, den, divisor, preissue_norm2)
                        assert (packed or not early) and (not packed or not impossible)
                        for label, good in (("passes", true), ("packed", packed), ("pooled", original),
                                            ("new-collision", collision), ("before-array-pass", early),
                                            ("skip-failed-check", impossible),
                                            ("skipped-actual-pass", impossible and true)):
                            counters[f"{key}/{label}"] += int(good)
                        for route, different in differences.items():
                            counters[f"{key}/witnesses/{route}"] += 1
                            counters[f"{key}/separated/{route}"] += int(different)
                        tests[divisor] = (true, packed, original, collision)
                        preissue[divisor] = (early, impossible)
                        branch = {}
                        for passed, profile in prefix_norm2.items():
                            yes, no = decide_with_norm(upper, den, divisor, profile)
                            assert (packed or not yes) and (not packed or not no)
                            for label, good in (("accept", yes), ("reject", no), ("reject-with-actual-pass", no and true)):
                                counters[f"{key}/prefix-{passed}/{label}"] += int(good)
                            branch[passed] = (yes, no)
                        checkpoints[divisor] = branch
                    measured[mode] = dict(bounds=(upper, den), tests=tests, preissue=preissue,
                                          prefix=checkpoints, separated=differences, witness=found)
                report["caps"].append(dict(budget=budget, observed=len(plan.coordinates), modes=measured))
            reports.append(report)
    return dict(domain=case.domain, identity=case.identity, route=case.route, receiver=case.receiver,
                coordinates={str(n): plan.coordinates for n, plan in plans.items()}, rows=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    tested = controls()
    frozen, prior = frozen_layouts(), archive()
    counts = Counter()
    cases = []
    for case in fixtures():
        key = identity_key(case)
        cases.append(assess(case, frozen[key], prior[key], counts))
        if len(cases) % 25 == 0:
            print(f"{len(cases)} geometries checked", flush=True)
    assert len(cases) == len(prior) == len(frozen) == 199
    report = dict(controls=tested, cases=cases, counts=counts, numpy=np.__version__)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(
        gzip.compress(json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    )
    print(f"{tested} exact controls and {len(cases)} geometry fixtures", flush=True)


if __name__ == "__main__":
    main()
