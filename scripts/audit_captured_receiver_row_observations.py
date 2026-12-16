"""Rebuild the observation cuts with an independent pivot and reference audit."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from math import lcm
from pathlib import Path
import subprocess
import zipfile

from audit_captured_operator_receiver_cut import products, reconstructed_code
from audit_captured_panel_receiver_support import upper_root
from audit_partial_gram_contrast import BASE, FILES, fresh_inputs, value


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-receiver-row-observations-20261216/protocol.json"
DIGEST = "7c0645dbbccaedfc887acb36a5a2fe83c1edf0896e8785063c070d961af665ca"


def archive(protocol, family):
    path = ROOT / protocol[family + "_archive"]
    assert sha256(path.read_bytes()).hexdigest() == protocol[family + "_sha256"]
    with zipfile.ZipFile(path) as book:
        assert json.loads(book.read("audit.json"))["status"] == "complete"
        rows = [json.loads(line) for line in book.read("cases.jsonl").splitlines()]
    if family == "collision":
        return {tuple(row["key"]): row for row in rows}
    return {tuple(row[field] for field in ("layer", "spatial_index", "group_size", "format", "mode")): row for row in rows}


def prepared(weight, cuts):
    unit = max(x.denominator for row in weight for x in row)
    integer = tuple(tuple(int(x * unit) for x in row) for row in weight)
    # Independent order: keep a packed active block, extract the pivot row,
    # and build a new block at each step rather than editing the old Gram.
    gram = [[products(row, col) for col in integer] for row in integer]
    index = list(range(len(weight)))
    old_scale = 1
    steps = []
    states = {}
    for count in range(max(cuts) + 1):
        if count in cuts:
            factor = F(1, old_scale * unit**2)
            trace = factor * sum(row[i] for i, row in enumerate(gram))
            bound = factor * max(sum(map(abs, row)) for row in gram)
            states[count] = (tuple(index), gram, factor, trace, bound)
        if count == max(cuts):
            break
        p = min(range(len(index)), key=lambda i: (-gram[i][i], index[i]))
        diagonal = gram[p][p]
        survivors = [i for i in range(len(index)) if i != p]
        assert diagonal > 0
        steps.append((index[p], F(diagonal, old_scale * unit**2),
                      tuple((index[i], F(gram[i][p], diagonal)) for i in survivors)))
        gram = [[(diagonal * gram[i][j] - gram[i][p] * gram[p][j]) // old_scale
                 for j in survivors] for i in survivors]
        index = [index[i] for i in survivors]
        old_scale = diagonal
    return integer, unit, steps, states


def matvec(weight, base, vector):
    denominator = lcm(*(x.denominator for x in vector))
    integers = [int(x * denominator) for x in vector]
    return tuple(F(products(row, integers), base * denominator) for row in weight)


def output_gram_vector(state, z):
    active, gram, scale, _, _ = state
    vector = tuple(z[i] for i in active)
    denominator = lcm(*(x.denominator for x in vector))
    values = tuple(int(x * denominator) for x in vector)
    return {lane: scale * products(row, values) / denominator for lane, row in zip(active, gram, strict=True)}


def check_cut(certificate, moments, observed, raw, remaining, cuts, eps, taus):
    x2, q2, j = moments
    assert tuple(map(F, certificate["moments"])) == moments
    active, _, _, trace, bound = cuts
    norm2 = products(observed, observed)
    coefficient = j / q2 if q2 else F(0)
    # remaining are inner products with the reference and candidate source
    # components that are orthogonal to all past probe rows.
    residue_x, residue_q = remaining
    center = tuple(y - rx + coefficient * rq for y, rx, rq in zip(raw, residue_x, residue_q, strict=True))
    residual2 = x2 - coefficient * j
    assert min(x2, q2, residual2) >= 0
    center_dot = products(center, observed)
    transverse2 = products(center, center) * norm2 - center_dot**2
    active_product = output_gram_vector(cuts, observed)
    adjustment = products(observed, residue_q) / q2 if q2 else F(0)
    h = tuple(active_product.get(i, F(0)) - adjustment * residue_q[i] for i in range(len(observed)))
    axial = products(h, observed)
    remaining_trace = trace - (products(residue_q, residue_q) / q2 if q2 else F(0))
    side_bound = min(bound, remaining_trace - axial / norm2)
    cross = upper_root(products(h, h) * norm2 - axial**2)
    axial_lower = center_dot - upper_root(residual2 * axial)
    clamp = norm2 >= eps**2 and axial_lower >= eps * upper_root(norm2)
    values = [upper_root(transverse2) - tau * center_dot
              + upper_root(residual2 * (norm2 * side_bound + 2 * tau * cross + tau**2 * axial)) for tau in taus]
    assert F(certificate["axial"]) == axial_lower and certificate["clamp"] == clamp
    assert list(map(F, certificate["cone"])) == values
    assert certificate["accept"] == [clamp and bound <= 0 for bound in values]


def rounded_bin(value):
    # Fraction.__round__ is exact nearest-even, including negative ties.
    return round(16 * value)


def collision_indices(source, rows, base, steps, actual, alternatives):
    probes = tuple(rows[step[0]] for step in steps)
    records = []
    for case in alternatives:
        if case is None:
            records.append(None)
            continue
        values = matvec(probes, base, tuple(source[i] for i in case["order"]))
        indexes = list(enumerate(zip(actual, values, strict=True), 1))
        records.append({"exact": next((i for i, (a, b) in indexes if a != b), None),
                        "bin-1/16": next((i for i, (a, b) in indexes if rounded_bin(a) != rounded_bin(b)), None)})
    return records


def verify_observations(record, raw, steps, layer, key):
    assert tuple(record["key"]) == key and record["key"][0] == layer
    observed = tuple(raw[pivot] for pivot, _, _ in steps)
    assert tuple(map(F, record["observed"])) == observed
    return observed


def verify_labels(accept, labels):
    assert all(not a or b for a, b in zip(accept, labels, strict=True))


def verify_distinctions(record, expected):
    assert record["distinctions"] == expected


def reject(check):
    try:
        check()
    except AssertionError:
        return
    raise AssertionError("corrupted receiver observation accepted")


def audit_layer_order(report, steps):
    assert report["row_order"] == [pivot for pivot, _, _ in steps]
    assert list(map(F, report["pivot_variance"])) == [variance for _, variance, _ in steps]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    spec_bytes = PROTOCOL.read_bytes()
    assert sha256(spec_bytes).hexdigest() == DIGEST
    spec = json.loads(spec_bytes)
    for name, digest in FILES.items():
        assert sha256((ROOT / BASE / name).read_bytes()).hexdigest() == digest
    evidence, collisions = archive(spec, "label"), archive(spec, "collision")
    assert set(evidence) == set(collisions) and len(evidence) == 96
    thresholds = tuple(str(cosine) for cosine, _ in spec["cosines_and_tangents"])
    taus = tuple(F(tau) for _, tau in spec["cosines_and_tangents"])
    cuts = spec["query_counts"]
    eps = F(spec["epsilon"])
    outcomes = defaultdict(lambda: defaultdict(int))
    counted = set()
    controls_done = False
    false_distinction_rejected = False
    for block in (0, 1, 2):
        layer = f"stages.0.blocks.{block}.mlp.fc2"
        matrix, sources, indices = fresh_inputs(block)
        weight = tuple(tuple(map(value, row)) for row in matrix)
        integer, base, steps, states = prepared(weight, cuts)
        path = args.directory / (layer.replace(".", "-") + ".json")
        report = json.loads(path.read_text())
        audit_layer_order(report, steps)
        records = {tuple(row["key"]): row for row in report["records"]}
        assert len(records) == len(report["records"]) == 32
        counted.update(records)
        for words, spatial in zip(sources, indices):
            source = tuple(map(value, words))
            raw = matvec(integer, base, source)
            for key, record in records.items():
                if key[:2] != (layer, spatial):
                    continue
                q = reconstructed_code(source, *key[2:])
                z = matvec(integer, base, q)
                assert products(z, z) == F(evidence[key]["decoded2"])
                observed = verify_observations(record, raw, steps, layer, key)
                labels = evidence[key]["labels"]["full"]["accept"]
                alternative = collision_indices(source, integer, base, steps, observed, collisions[key]["swaps"])
                verify_distinctions(record, alternative)
                if not false_distinction_rejected and any(item is not None for item in alternative):
                    changed = [dict(item) if item is not None else None for item in alternative]
                    target = next(item for item in changed if item is not None)
                    target["exact"] = 0
                    reject(lambda: verify_distinctions(dict(record, distinctions=changed), alternative))
                    false_distinction_rejected = True
                certificates = {row["count"]: row for row in record["certificates"]}
                assert set(certificates) == set(cuts)
                x2, q2, j = products(source, source), products(q, q), products(source, q)
                rx, rq = list(raw), list(z)
                for count in range(len(steps) + 1):
                    if count in states:
                        certificate = certificates[count]
                        check_cut(certificate, (x2, q2, j), z, raw, (rx, rq), states[count], eps, taus)
                        verify_labels(certificate["accept"], labels)
                        for index, cosine in enumerate(thresholds):
                            row = outcomes[count, cosine]
                            row["cases"] += 1
                            row["actual"] += int(labels[index])
                            row["clamp"] += int(certificate["clamp"])
                            row["certified"] += int(certificate["accept"][index])
                            if alternative[index] is not None:
                                row["collisions"] += 1
                                for field in ("exact", "bin-1/16"):
                                    index_found = alternative[index][field]
                                    row["separated-" + field] += int(index_found is not None and index_found <= count)
                    if count == len(steps):
                        break
                    pivot, variance, columns = steps[count]
                    a, b = rx[pivot], rq[pivot]
                    x2 -= a**2 / variance
                    q2 -= b**2 / variance
                    j -= a * b / variance
                    for lane, coefficient in columns:
                        rx[lane] -= coefficient * a
                        rq[lane] -= coefficient * b
                    rx[pivot] = rq[pivot] = F(0)
                if not controls_done:
                    bad = dict(report, row_order=list(reversed(report["row_order"])))
                    reject(lambda: audit_layer_order(bad, steps))
                    bad = dict(record, observed=[str(observed[0] + 1)] + record["observed"][1:])
                    reject(lambda: verify_observations(bad, raw, steps, layer, key))
                    reject(lambda: verify_labels([True] * len(labels), [False] + labels[1:]))
                    controls_done = True
    assert counted == set(evidence) and controls_done and false_distinction_rejected
    assert all(not row.get("separated-exact", 0) and not row.get("separated-bin-1/16", 0)
               for (count, _), row in outcomes.items() if count == 0)
    summary = [{"queries": key[0], "cosine": key[1], **values} for key, values in sorted(outcomes.items())]
    audit = {"status": "complete", "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
             "protocol_sha256": DIGEST, "cases": len(counted), "summary": summary,
             "ledger": [{"queries": n, "logical_probe_products": n * 384, "fp32_receipt_bytes_if_representable": n * 4,
                         "projection_update_components_for_both_centers": 2 * sum(95 - k for k in range(n))}
                        for n in cuts], "dense_reference_products": 96 * 384,
             "rejected_controls": spec["negative_controls"]}
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: value for key, value in audit.items() if key != "summary"}))


if __name__ == "__main__":
    main()
