"""Verify prepared metrics and the receiver cut using root-free moment checks."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import zipfile

from audit_captured_scale_receiver_frontier import selected_magnitude
from audit_partial_gram_contrast import BASE, FILES, fresh_inputs, value


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-operator-receiver-cut-20261216/protocol.json"
DIGEST = "b117d251053e8e36b4fed70a40a13e8adf75259f2468772e836b3ad01ef8cf0d"


def products(a, b):
    return sum(map(lambda pair: pair[0] * pair[1], zip(a, b, strict=True)))


def prepared(weight):
    scale = max(x.denominator for row in weight for x in row)
    integer = tuple(tuple(int(scale * x) for x in row) for row in weight)
    gram = [[0] * len(integer) for _ in integer]
    for j in range(len(integer)):
        for i in range(j + 1):
            gram[i][j] = gram[j][i] = abs(products(integer[i], integer[j]))
    row_sums = [sum(row) for row in gram]
    factors = [max(1, count) for count in row_sums]
    candidates = [F(max(row_sums))]
    for _ in range(3):
        propagated = [products(row, factors) for row in gram]
        candidates.append(max(F(next_value, previous) for next_value, previous in zip(propagated, factors)))
        factors = [max(1, term) for term in propagated]
    columns = tuple(zip(*integer))
    diagonal = [0] * len(columns)
    for i, column in enumerate(columns):
        diagonal[i] += products(column, column)
        for j in range(i):
            cross = abs(products(column, columns[j]))
            diagonal[i] += cross
            diagonal[j] += cross
    unit = F(1, scale**2)
    energies = [row[i] for i, row in enumerate(gram)]
    bounds = {"frobenius": sum(energies) * unit, "row-sum": candidates[0] * unit,
              "weighted-row-sum": min(candidates) * unit}
    probes = sorted(range(len(integer)), key=lambda idx: (-energies[idx], idx))[:4]
    return bounds, [unit * term for term in diagonal], probes, integer, scale


def reconstructed_code(source, size, name, mode):
    levels = tuple(map(F, range(8))) if name == "symmetric-int4" else tuple(map(F, (0, "1/2", 1, "3/2", 2, 3, 4, 6)))
    output = []
    for start in range(0, len(source), size):
        group = source[start:start + size]
        ideal = max(abs(x) for x in group) / levels[-1] or F(1)
        step = F(1)
        while step > 2 * ideal:
            step /= 2
        while step < ideal:
            step *= 2
        if step / 2 == ideal:
            step /= 2
        used = ideal if mode == "payload-first" else step
        output.extend((step if x >= 0 else -step) * selected_magnitude(abs(x) / used, levels) for x in group)
    return tuple(output)


def exact_norm(integer, scale, code):
    scale_code = max(x.denominator for x in code)
    vector = tuple(int(scale_code * x) for x in code)
    ints = [products(row, vector) for row in integer]
    return F(products(ints, ints), (scale * scale_code)**2)


def root_free(moments, s, bound, eps, c2):
    x, q, j = moments
    if min(x, q, j, s) <= 0 or s < eps**2:
        return {"clamp": False, "accept": [False] * len(c2)}
    excess = x * q - j**2
    assert excess >= 0 and bound * q >= s
    f = x * s - bound * excess
    right = f - eps**2 * q
    clamp = right >= 0 and right**2 >= 4 * eps**2 * excess * (bound * q - s)
    return {"clamp": clamp, "accept": [clamp and f >= cos * x * s for cos in c2]}


def parent_data(protocol):
    path = ROOT / protocol["parent_evidence"]
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == protocol["parent_sha256"]
    with zipfile.ZipFile(path) as archive:
        audit = json.loads(archive.read("audit.json"))
        assert audit["status"] == "complete" and audit["checked_cases"] == 96
        records = [json.loads(line) for line in archive.read("cases.jsonl").splitlines()]
    keys = ("layer", "spatial_index", "group_size", "format", "mode")
    indexed = {tuple(row[key] for key in keys): row for row in records}
    assert len(indexed) == len(records) == 96
    return indexed


def hand_check(spec, record):
    w = tuple(tuple(map(F, row)) for row in spec["weight"])
    x, q = (tuple(map(F, spec[field])) for field in ("source", "code"))
    bound, eps, tolerance = (F(spec[field]) for field in ("bound", "eps", "cosine2"))
    row_bounds = [bound - products(row, row) for row in w]
    assert min(row_bounds) >= 0 and products(*w)**2 <= row_bounds[0] * row_bounds[1]
    y = tuple(products(row, x) for row in w)
    z = tuple(products(row, q) for row in w)
    s = products(z, z)
    assert products(y, z) > 0 and products(y, z)**2 == tolerance * products(y, y) * s
    result = root_free((products(x, x), products(q, q), products(x, q)), s, bound, eps, (tolerance,))
    assert result["clamp"] == spec["clamp"]
    assert record == {"id": spec["id"], **result}
    if "alternate_weight" in spec:
        alternate = [tuple(map(F, row)) for row in spec["alternate_weight"]]
        assert tuple(products(row, q) for row in alternate) == z
        assert sum(products(row, row) for row in alternate) == bound
        crossed = tuple(products(row, x) for row in alternate)
        assert products(crossed, crossed) < eps**2


def reject(check):
    try:
        check()
    except AssertionError:
        return
    raise AssertionError("corrupted receiver certificate accepted")


def verify_late(record, bounds, moments, weighted, norm2, eps, cosines2):
    for name in bounds:
        assert record["late"][name] == root_free(moments, norm2, bounds[name], eps, cosines2)
    assert record["late"]["diagonal"] == root_free(weighted, norm2, F(1), eps, cosines2)


def verify_early(record, norms, direct2, moments, bound, eps, cosines2):
    assert tuple(map(F, record["probe_values2"])) == norms and max(norms) <= direct2
    for name, lower in (("one-row", norms[0]), ("four-rows", max(norms))):
        assert record["early"][name] == root_free(moments, lower, bound, eps, cosines2)
        assert all(not early or late for early, late in zip(record["early"][name]["accept"],
                                                          record["late"]["weighted-row-sum"]["accept"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    protocol = json.loads(raw)
    prior = parent_data(protocol)
    for name, digest in FILES.items():
        assert sha256((ROOT / BASE / name).read_bytes()).hexdigest() == digest
    result = json.loads((args.directory / "cases.json").read_text())
    cases = {tuple(row["key"]): row for row in result["cases"]}
    assert set(cases) == set(prior) and len(cases) == len(result["cases"])
    layers = {row["layer"]: row for row in result["layers"]}
    cosines2 = tuple(F(value)**2 for value in protocol["cosines"])
    eps = F(protocol["epsilon"])
    aggregates = defaultdict(lambda: defaultdict(int))
    controls_done = False
    for block in (0, 1, 2):
        layer = f"stages.0.blocks.{block}.mlp.fc2"
        matrix, sources, indices = fresh_inputs(block)
        weight = tuple(tuple(map(value, row)) for row in matrix)
        bounds, diagonal, probes, integer, scale = prepared(weight)
        layer_record = layers[layer]
        assert {k: F(v) for k, v in layer_record["bounds"].items()} == bounds
        assert list(map(F, layer_record["diagonal"])) == diagonal and layer_record["probe_rows"] == probes
        for words, spatial in zip(sources, indices):
            source = tuple(map(value, words))
            for key, record in cases.items():
                if key[:2] != (layer, spatial):
                    continue
                q = reconstructed_code(source, *key[2:])
                norms = tuple(products(weight[i], q)**2 for i in probes)
                direct2 = exact_norm(integer, scale, q)
                assert F(record["observed2"]) == F(prior[key]["decoded2"]) == direct2
                pairs = ((source, source), (q, q), (source, q))
                moments = tuple(products(a, b) for a, b in pairs)
                weighted = tuple(products(tuple(a_i * h for a_i, h in zip(a, diagonal)), b) for a, b in pairs)
                assert tuple(map(F, record["plain"])) == moments and tuple(map(F, record["weighted"])) == weighted
                verify_late(record, bounds, moments, weighted, direct2, eps, cosines2)
                verify_early(record, norms, direct2, moments, bounds["weighted-row-sum"], eps, cosines2)
                for index, cosine in enumerate(protocol["cosines"]):
                    target = aggregates[key[2], key[3], key[4], cosine]
                    target["cases"] += 1
                    actual = prior[key]["labels"]["full"]["accept"][index]
                    target["actual"] += int(actual)
                    for observation in ("early", "late"):
                        for name, decision in record[observation].items():
                            assert not decision["accept"][index] or actual
                            target[name] += int(decision["accept"][index])
                if not controls_done:
                    bad = dict(bounds, frobenius=F(0))
                    reject(lambda: verify_late(record, bad, moments, weighted, direct2, eps, cosines2))
                    reject(lambda: verify_early(record, (direct2 + 1,) + norms[1:], direct2,
                                                moments, bounds["weighted-row-sum"], eps, cosines2))
                    controls_done = True
    for spec, record in zip(protocol["geometry_witnesses"], result["geometry"], strict=True):
        hand_check(spec, record)
        if spec["id"] == "cap-crossing":
            reject(lambda: hand_check(spec, dict(record, clamp=True)))
    reject(lambda: parent_data(dict(protocol, parent_sha256="0" * 64)))
    summary = [{"size": key[0], "format": key[1], "mode": key[2], "cosine": key[3], **values}
               for key, values in sorted(aggregates.items())]
    audit = {"status": "complete", "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
             "protocol_sha256": DIGEST, "cases": len(cases), "summary": summary, "geometry": result["geometry"],
             "rejected_controls": protocol["negative_controls"]}
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: value for key, value in audit.items() if key != "summary"}))


if __name__ == "__main__":
    main()
