"""Independently verify shaped support and code-preserving fixed-weight witnesses."""

import argparse
import copy
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isqrt, lcm
from pathlib import Path
import subprocess
import zipfile

from audit_captured_operator_receiver_cut import products, reconstructed_code
from audit_captured_panel_receiver_support import prep_panel, squares, upper_root
from audit_partial_gram_contrast import BASE, FILES, fresh_inputs, value


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-output-geometry-20261216/protocol.json"
DIGEST = "a36d470944ba6d2049ac45766229c66ae11fc1393784b297c85856bda7d6dcae"
EPS = F(1, 65536)


def archive(protocol, family):
    path = ROOT / protocol[family + "_archive"]
    assert sha256(path.read_bytes()).hexdigest() == protocol[family + "_sha256"]
    with zipfile.ZipFile(path) as book:
        assert json.loads(book.read("audit.json"))["status"] == "complete"
        rows = [json.loads(line) for line in book.read("cases.jsonl").splitlines()]
    if family == "parent":
        return {tuple(row["key"]): row for row in rows}
    return {tuple(row[field] for field in ("layer", "spatial_index", "group_size", "format", "mode")): row for row in rows}


def encoded_rows(rows):
    unit = max(x.denominator for row in rows for x in row)
    return tuple(tuple(int(x * unit) for x in row) for row in rows), unit


def exact_product(rows, base, vector):
    denominator = lcm(*(x.denominator for x in vector))
    integers = [int(x * denominator) for x in vector]
    return tuple(F(products(row, integers), base * denominator) for row in rows)


def make_bank(rows):
    ints, base = encoded_rows(rows)
    gram = tuple(tuple(products(a, b) for b in ints) for a in ints)
    measures = tuple(F(sum(map(abs, row)), base**2) for row in gram)
    trace = sum(row[i] for i, row in enumerate(gram))
    squared = sum(squares(row) for row in gram)
    return ints, base, gram, measures, F(trace, base**2), F(squared, base**4)


def projected(bank, panel, vector, mode):
    _, base, gram, diagonal, _, _ = bank
    uncoupled = exact_product(gram, base**2, vector) if mode == "dense" else tuple(d * x for d, x in zip(diagonal, vector))
    compression = products(vector, panel["u"]) / panel["q2"] if panel["q2"] else F(0)
    return tuple(x - compression * u for x, u in zip(uncoupled, panel["u"]))


def audit_upper(bank, panel, z, s2, h, axial, mode):
    _, base, gram, diagonal, trace, norm2 = bank
    u = panel["u"]
    q2 = panel["q2"]
    observed_trace = squares(u) / q2 if q2 else F(0)
    if mode == "diagonal":
        largest = max(diagonal)
        index = diagonal.index(largest)
        second = max(entry for i, entry in enumerate(diagonal) if i != index)
        inflated = largest - (largest - second) * z[index]**2 / s2
        return min(inflated, sum(diagonal) - observed_trace - axial / s2)
    correction = 2 * products(exact_product(gram, base**2, u), u) / q2 if q2 else F(0)
    matrix2 = norm2 + observed_trace**2 - correction
    complement = matrix2 - (2 * squares(h) * s2 - axial**2) / s2**2
    return min(max(diagonal), trace - observed_trace - axial / s2, upper_root(complement))


def accepted(y, z, cosine):
    y2, z2, inner = squares(y), squares(z), products(y, z)
    if y2 >= EPS**2:
        return inner >= 0 and inner**2 >= cosine**2 * y2 * z2
    norm_limit = y2 + EPS**2 * (2 * cosine - 1)
    assert norm_limit > 0
    return inner >= 0 and norm_limit**2 * z2 <= 4 * EPS**2 * inner**2


def direction_at(vectors, z, s2, code, sign, tau):
    assert sign in {-1, 1} and 0 <= code < len(vectors)
    raw = vectors[code]
    cross = tuple(a - products(raw, z) / s2 * b for a, b in zip(raw, z))
    assert squares(cross) > 0
    scale2 = s2 / squares(cross)
    scale = F(isqrt(scale2.numerator * 2**48 // scale2.denominator), 2**24)
    return tuple(sign * scale * a - tau * b for a, b in zip(cross, z))


def dense_witness(panels, banks, center, z, s2, entry, cosine, tau):
    direction = direction_at([center] + [panel["u"] for panel in panels], z, s2,
                             entry["direction"], entry["sign"], tau)
    factors = tuple(map(F, entry["factors"]))
    output = list(center)
    for bank, panel, factor in zip(banks, panels, factors, strict=True):
        image = projected(bank, panel, direction, "dense")
        assert len(bank[0][0]) - 1 >= len(z)
        assert factor >= 0 and factor**2 * products(direction, image) <= panel["r2"]
        for i, val in enumerate(image):
            output[i] += factor * val
    assert not accepted(output, z, cosine)


def check_geometry(record, banks, panels, z, thresholds, labels, mode):
    center = tuple(sum(p["alpha"] * u for p, u in zip(panels, row)) for row in zip(*(p["u"] for p in panels)))
    s2 = squares(z)
    central = products(center, z)
    side = upper_root(s2 * squares(center) - central**2)
    axial = central
    terms = []
    for bank, panel in zip(banks, panels, strict=True):
        hz = projected(bank, panel, z, mode)
        along = products(z, hz)
        axial -= upper_root(panel["r2"] * along)
        cross = upper_root(squares(hz) * s2 - along**2)
        ceiling = audit_upper(bank, panel, z, s2, hz, along, mode)
        terms.append((along, cross, ceiling, panel["r2"]))
    assert F(record["axial"]) == axial
    clamp = axial >= EPS * upper_root(s2)
    assert record["clamp"] == clamp
    for (cosine, tau), label, entry in zip(thresholds, labels, record["decisions"], strict=True):
        safe = side - tau * central + sum(upper_root(radius * (tau**2 * a + 2 * tau * b + s2 * c))
                                         for a, b, c, radius in terms)
        assert F(entry["bound"]) == safe and entry["accept"] == (clamp and safe <= 0)
        assert not entry["accept"] or label
        if entry.get("adverse") is not None:
            assert mode == "dense" and not entry["accept"]
            dense_witness(panels, banks, center, z, s2, entry["adverse"], cosine, tau)


def check_permutation(entry, source, q, weight, base, size, name, mode, z, label, cosine):
    assert label
    order = entry["order"]
    assert sorted(order) == list(range(len(source)))
    assert all(i // size == j // size and q[i] == q[j] for i, j in enumerate(order))
    changed = tuple(source[i] for i in order)
    assert reconstructed_code(changed, size, name, mode) == q
    for start in range(0, len(source), size):
        end = start + size
        old, fresh, group = source[start:end], changed[start:end], q[start:end]
        assert max(map(abs, fresh)) == max(map(abs, old))
        assert squares(fresh) == squares(old) and products(fresh, group) == products(old, group)
    output = exact_product(weight, base, changed)
    assert F(entry["normalized_input2"]) == squares(output) and F(entry["inner"]) == products(output, z)
    assert not accepted(output, z, cosine)


def reject(check):
    try:
        check()
    except AssertionError:
        return
    raise AssertionError("corrupted shaped-receiver record accepted")


def controls(record, panels, banks, z, thresholds, labels, source, code, weight, base, key):
    incorrect = copy.deepcopy(record)
    incorrect["axial"] = str(F(incorrect["axial"]) + 1)
    reject(lambda: check_geometry(incorrect, banks, panels, z, thresholds, labels, "dense"))
    center = tuple(sum(p["alpha"] * x for p, x in zip(panels, row)) for row in zip(*(p["u"] for p in panels)))
    fake = {"direction": 0, "sign": 0, "factors": ["0"] * len(panels)}
    reject(lambda: dense_witness(panels, banks, center, z, squares(z), fake, *thresholds[0]))
    order = list(range(len(source)))
    first, other = next((i, j) for i in range(len(code)) for j in range(i + 1, len(code)) if code[i] != code[j])
    order[first], order[other] = order[other], order[first]
    wrong = {"order": order}
    reject(lambda: check_permutation(wrong, source, code, weight, base, *key[2:], z, True, thresholds[0][0]))
    wrong = copy.deepcopy(record)
    wrong["decisions"][0]["accept"] = True
    reject(lambda: check_geometry(wrong, banks, panels, z, thresholds, [False] * len(thresholds), "dense"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    protocol = json.loads(raw)
    assert F(protocol["epsilon"]) == EPS
    for name, digest in FILES.items():
        assert sha256((ROOT / BASE / name).read_bytes()).hexdigest() == digest
    previous, parent = archive(protocol, "label"), archive(protocol, "parent")
    with (args.directory / "cases.jsonl").open() as stream:
        cases = {tuple(row["key"]): row for row in map(json.loads, stream)}
    assert set(previous) == set(parent) == set(cases) and len(cases) == 96
    thresholds = tuple(tuple(map(F, pair)) for pair in protocol["cosines_and_tangents"])
    summaries = defaultdict(lambda: defaultdict(int))
    fixed_weight = defaultdict(lambda: defaultdict(int))
    controlled = False
    for block in (0, 1, 2):
        layer = f"stages.0.blocks.{block}.mlp.fc2"
        matrix, sources, indices = fresh_inputs(block)
        rows = tuple(tuple(map(value, row)) for row in matrix)
        integer, base = encoded_rows(rows)
        plans = {size: [make_bank(tuple(row[first:first + size] for row in rows))
                        for first in range(0, len(rows[0]), size)] for size in (128, 256)}
        for words, spatial in zip(sources, indices):
            source = tuple(map(value, words))
            for key, case in cases.items():
                if key[:2] != (layer, spatial):
                    continue
                q = reconstructed_code(source, *key[2:])
                z = exact_product(integer, base, q)
                prior = previous[key]
                assert squares(z) == F(prior["decoded2"])
                labels = prior["labels"]["full"]["accept"]
                for size, banks in plans.items():
                    panels = []
                    for start, bank in zip(range(0, len(source), size), banks, strict=True):
                        w, b = bank[:2]
                        panels.append(prep_panel(w, b, q[start:start + size], source[start:start + size],
                                                 [F(1)] * len(w[0]), max(bank[3])))
                    for mode in ("dense", "diagonal"):
                        record = case["views"][str(size)][mode]
                        check_geometry(record, banks, panels, z, thresholds, labels, mode)
                        if not controlled and mode == "dense":
                            controls(record, panels, banks, z, thresholds, labels, source, q, integer, base, key)
                            controlled = True
                        for (cosine, _), label, entry in zip(thresholds, labels, record["decisions"], strict=True):
                            total = summaries[size, mode, str(cosine)]
                            total["cases"] += 1
                            total["actual"] += int(label)
                            total["clamp"] += int(record["clamp"])
                            total["accept"] += int(entry["accept"])
                            total["adverse"] += int(entry.get("adverse") is not None)
                for (cosine, _), label, entry in zip(thresholds, labels, case["swaps"], strict=True):
                    total = fixed_weight[str(cosine)]
                    total["cases"] += 1
                    total["actual"] += int(label)
                    total["collision"] += int(entry is not None)
                    if entry is not None:
                        check_permutation(entry, source, q, integer, base, *key[2:], z, label, cosine)
    result = {"status": "complete", "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "protocol_sha256": DIGEST, "cases": len(cases),
              "summary": [{"size": key[0], "metric": key[1], "cosine": key[2], **counts}
                          for key, counts in sorted(summaries.items())], "fixed_weight": dict(fixed_weight),
              "ledger": {"n128_dense_symmetric_fp32_bytes": 33024, "n128_output_diagonal_fp32_bytes": 512,
                         "k128_n128_fp4_weight_payload_bytes": 8192, "k256_n128_fp4_weight_payload_bytes": 16384},
              "rejected_controls": protocol["controls"]}
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "summary"}))


if __name__ == "__main__":
    main()
