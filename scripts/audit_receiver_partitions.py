"""Replay positional residual observations at fixed arithmetic and group budgets."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dyadic_partition_receiver import PartitionReceiver, relative_risk
from dyadic_signed_observer import exact_outputs, prepare, square_norm
from dyadic_signed_packet_ceiling import packet_signs
from ellipsoid_cone import diagonal_quadratic_maximum
from learned_rank_geometry_inputs import gemm, sana, wan
from packet_cell_witness import reorder_packet
from packet_residual_envelope import packet_gram, partition
from receiver_column_partitions import bank_balanced, compile_partitions, split_gain, worst_window_load


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-packet-residual-envelope"
EXTRA = (0, 4, 12, 24)
POLICIES = ("contiguous", "spectral", "bank-balanced")
FORMATS = (8, 4)
DIVISORS = (16, 32, 64, 128)
RATES = (512, 2048)
WINDOW = 32


def controls():
    checked = 0
    for columns in (((1, 0), (0, 3), (2, -2), (-1, 4), (0, 1)),
                    ((2, 2), (-2, -2), (1, -3), (4, 1), (-2, 0))):
        matrix = np.asarray(columns, dtype=object).T
        gram = matrix @ matrix.T
        signs = np.asarray((1, -1, 1, -1, 1))
        for policy in POLICIES:
            parts = compile_partitions(matrix.astype(np.float64) * signs, (2, 3), policy, (0, 1, 2), window=2)
            for value in parts.values():
                compiled = PartitionReceiver.compile(matrix, gram, value, signs, 0)
                for src in product((-3, -1, 0, 2), repeat=5):
                    delta = np.asarray(src, dtype=object)
                    actual = square_norm(matrix @ delta)
                    sums, remaining = compiled.observe(delta, square_norm(delta))
                    for bound, scale in compiled.bounds(sums, remaining).values():
                        assert actual * scale <= bound
                        checked += 1
    scores = (1, 5, 0, 3, 5, 2, 2)
    indices = tuple(range(len(scores)))
    left, right = bank_balanced(scores, indices, 3)
    assert len(right) == 3 and sorted((*left, *right)) == list(indices)
    feasible = [pick for pick in combinations(indices, 3)
                if all(abs(2 * sum(i in pick for i in indices[j:j+3]) - len(indices[j:j+3])) <= 1
                       for j in (0, 3, 6))]
    assert sum(scores[i] for i in right) == max(sum(scores[i] for i in pick) for pick in feasible)
    sample = np.asarray(((1., 2., -1., 2.), (0., -1., 2., 1.)))
    central = sample - sample.mean(axis=1, keepdims=True)
    after = np.concatenate(tuple(block - block.mean(axis=1, keepdims=True)
                                 for block in (sample[:, :2], sample[:, 2:])), axis=1)
    decrement = central @ central.T - after @ after.T
    assert np.isclose(np.trace(decrement), split_gain(sample, (0, 1), (2, 3)))
    assert np.linalg.matrix_rank(decrement, tol=1e-12) == 1
    for level in (1., 1e10):
        hi, lo = diagonal_quadratic_maximum(np.asarray((level-1, level)), np.asarray((.2, 0.)), -level, 1.)
        assert abs(hi - .04) < 1e-5 and abs(lo - .04) < 1e-5
    return checked + 6


def frozen_pairs():
    manifest = json.loads((PARENT / "index.json").read_bytes())
    capsule = (PARENT / "evidence.zip").read_bytes()
    expected, = [file for file in manifest["files"] if file["archive"] == "evidence.zip"]
    assert sha256(capsule).hexdigest() == expected["sha256"]
    with ZipFile(PARENT / "evidence.zip") as archive:
        report = json.loads(gzip.decompress(archive.read("report.json.gz")))
    gemm_case, = [case for case in report["cases"] if case["domain"] == "gemm-fixed"]
    examples = {row["row"]: row["cell_examples"] for row in gemm_case["rows"]
                if row["cell_examples"].get("alternatives", {}).get("signed-significand8-cell")}
    assert len(examples) == 15
    signs = np.asarray(next(iter(examples.values()))["observer_signs"])
    assert all(np.array_equal(item["observer_signs"], signs) for item in examples.values())
    return signs, examples


def fixtures():
    for case in gemm():
        if case.receiver == "local":
            yield case
    yield from wan()
    for case in sana():
        if case.receiver in ("local", "horizontal"):
            yield case


def positions(sizes):
    borders = np.cumsum((0, *sizes))
    return tuple(zip(borders[:-1], borders[1:], strict=True))


def shared_bad_pair(compiled, original, example):
    if example is None:
        return None
    assert list(original) == example["original"]
    difference = np.asarray(example["alternatives"]["signed-significand8-cell"], dtype=object) - original
    return bool(np.any(compiled.sums(difference)))


def best_same_message(matrix, shift, y, raw, codes, bits, spans, axis, signs, labels, keep_example):
    """Ascend an exact relative-risk score with source-cell permutations."""
    approximate = matrix.astype(np.float64)

    def proposed(direction):
        gradient = approximate.T @ direction
        reordered = []
        for lo, hi in spans:
            reordered.extend(reorder_packet(raw[lo:hi], codes[lo:hi], gradient[lo:hi],
                                            bits, significand=8, observed_signs=signs[lo:hi],
                                            group_labels=labels[lo:hi]))
        return reordered

    def evaluate(reordered):
        error = exact_outputs(matrix, [reordered])[0] * shift
        return reordered, error, square_norm(error), square_norm(y-error)

    def risk(point):
        return 64**2 * point[2] - point[3]

    def best_ratio(candidates):
        best = candidates[0]
        for candidate in candidates[1:]:
            if candidate[2] * best[3] > best[2] * candidate[3]:
                best = candidate
        return best

    initial = [evaluate(proposed(axis)), evaluate(proposed(-axis))]
    simple = best_ratio(initial)
    original = evaluate([q-x for q, x in zip(codes, raw, strict=True)])
    final = [*initial, original]
    for seed in sorted(final, key=risk, reverse=True)[:2]:
        current = seed
        for _ in range(5):
            gradient = np.asarray(y + (64**2-1)*current[1], dtype=np.float64)
            norm = np.linalg.norm(gradient)
            if not norm:
                break
            proposed_point = evaluate(proposed(gradient / norm))
            if risk(proposed_point) <= risk(current):
                break
            current = proposed_point
            final.append(current)
    best = best_ratio(final)
    example = None
    if keep_example and risk(original) <= 0 < risk(best):
        example = [q-d for q, d in zip(codes, best[0], strict=True)]
        assert evaluate([q-x for q, x in zip(codes, example, strict=True)])[2:] == best[2:]
    return simple[2:], best[2:], example


def layout_counts(value, width, lanes, packets, policy):
    groups = len(value.groups)
    group_bits = (max(map(len, value.packets))-1).bit_length()
    assignment_bits = (groups * (max(width-1, 1)).bit_length() if policy == "contiguous"
                       else width * group_bits)
    # Independent serial resource projections. The window coordinate is
    # fan-in before any vector shuffle or reduction scheduling.
    return dict(groups=groups, window_peak=worst_window_load(value, width, WINDOW),
                static_bytes=(assignment_bits + width + 7)//8 + groups*(groups+1),
                source_slots=4*width + 3*groups, vector_slots=2*lanes + 2*groups**2 + 4*packets)


def assess(case, counters, root_signs, examples, upstream):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    matrix, exponent, gram = prepare(weights, allow_wide=weights.shape[0] <= 4)
    sizes = partition(case.scale_groups, matrix.shape[1], 256)
    spans = positions(sizes)
    source_key = (case.domain, case.route, case.identity)
    if case.domain == "gemm-fixed":
        signs = root_signs
    elif case.receiver == "horizontal":
        signs, _ = upstream[source_key]
    else:
        signs = packet_signs(matrix, packet_gram(matrix, sizes), sizes)
    columns = matrix.astype(np.float64) * signs
    alternatives = {name: compile_partitions(columns, sizes, name, EXTRA, WINDOW) for name in POLICIES}
    if case.receiver == "horizontal":
        _, alternatives["upstream-spectral"] = upstream.pop(source_key)
    elif case.domain == "sana":
        upstream[source_key] = (signs, alternatives["spectral"])
    scale = 1 << exponent
    bias = np.asarray(case.exact_bias or (0,) * matrix.shape[0], dtype=object)
    reference = exact_outputs(matrix, case.inputs) * scale + bias
    encoded = {bits: case.encode(bits) for bits in FORMATS}
    candidate = {bits: exact_outputs(matrix, codes) * scale + bias for bits, codes in encoded.items()}
    errors = {bits: np.asarray(codes, dtype=object) - np.asarray(case.inputs, dtype=object)
              for bits, codes in encoded.items()}
    reports = []
    for name, layouts in alternatives.items():
        for budget, value in layouts.items():
            if budget == 0 and name != "contiguous":
                continue
            certificate = PartitionReceiver.compile(matrix, gram, value, signs, exponent)
            counts = layout_counts(value, matrix.shape[1], matrix.shape[0], len(sizes), name)
            labels = value.labels(matrix.shape[1])
            rows = []
            for bits in FORMATS:
                for index, (y, r, residual) in enumerate(zip(candidate[bits], reference, errors[bits], strict=True)):
                    error, signal, observed = square_norm(y-r), square_norm(r), square_norm(y)
                    sums, remaining = certificate.observe(residual, square_norm(residual))
                    bound = certificate.bounds(sums, remaining)
                    diagnostic = certificate.diagnostic(sums, remaining, y, observed)
                    assert all(error * denominator <= upper for upper, denominator in bound.values())
                    distinguished = None
                    adverse = None
                    single_axis = None
                    example = None
                    if case.domain == "gemm-fixed" and bits == 8:
                        distinguished = shared_bad_pair(certificate, case.inputs[index], examples.get(index))
                        single_axis, adverse, new = best_same_message(
                            matrix, scale, y, case.inputs[index], encoded[bits][index], bits, spans,
                            certificate.adverse_axis, signs, labels, budget == max(EXTRA)
                        )
                        if new is not None:
                            example = dict(original=case.inputs[index], alternate=new,
                                           encoded=encoded[bits][index], labels=labels.tolist(),
                                           signs=signs.tolist(), widths=sizes)
                    decisions = {}
                    oracle = {}
                    for divisor in DIVISORS:
                        exact = error * divisor**2 <= signal
                        accepted = {kind: (divisor+1)**2 * upper <= observed * denominator
                                    for kind, (upper, denominator) in bound.items()}
                        assert exact or not any(accepted.values())
                        if diagnostic is not None:
                            dual, witness = relative_risk(diagnostic, divisor)
                            assert witness <= dual
                            oracle[divisor] = (dual, witness)
                            accepted["full-ellipsoid"] = bool(dual < -1e-10)
                            accepted["adverse-ellipsoid"] = bool(witness > 1e-9)
                            assert not accepted["full-ellipsoid"] or exact
                            assert not accepted["adverse-ellipsoid"] or not accepted["packed16"]
                        prefix = f"{case.domain}/{case.route}/{case.receiver}/{name}/{budget}/{bits}/{divisor}"
                        counters[f"{prefix}/cases"] += 1
                        counters[f"{prefix}/actual"] += int(exact)
                        if adverse is not None:
                            ambiguous = exact and adverse[0] * divisor**2 > adverse[1]
                            assert not (accepted["packed16"] and ambiguous)
                            accepted["same-message-fail"] = ambiguous
                            accepted["same-message-fail-single"] = exact and single_axis[0] * divisor**2 > single_axis[1]
                        for label, valid in accepted.items():
                            counters[f"{prefix}/{label}"] += int(valid)
                        if case.domain != "sana":
                            counters[f"{prefix}/wide_ticks"] += case.K128
                            for rate in RATES:
                                source_slots, vector_slots = (counts[key] for key in ("source_slots", "vector_slots"))
                                total = (-(-source_slots // rate) + -(-vector_slots // rate) + case.K256
                                         + (0 if accepted["packed16"] else case.K128))
                                counters[f"{prefix}/{rate}/serial_ticks"] += total
                        decisions[divisor] = accepted
                    rows.append(dict(bits=bits, row=index, error=error, energy=signal, bounds=bound,
                                     decisions=decisions, distinguished=distinguished, adverse=adverse,
                                     single_axis=single_axis, example=example, oracle=oracle))
            reports.append(dict(order=name, budget=budget, counts=counts, rows=rows,
                                trace=certificate.tail_trace, ceiling=certificate.tail_ceiling,
                                tail_denominator=certificate.common))
    return dict(domain=case.domain, route=case.route, receiver=case.receiver, identity=case.identity, reports=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    checked = controls()
    root_signs, examples = frozen_pairs()
    counters, upstream = Counter(), {}
    records = [assess(case, counters, root_signs, examples, upstream) for case in fixtures()]
    assert not upstream and len(records) == 199
    result = dict(controls=checked, cases=records, counters=counters, numpy=np.__version__)
    payload = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"{checked} partition controls and {len(records)} learned geometries", flush=True)


if __name__ == "__main__":
    main()
