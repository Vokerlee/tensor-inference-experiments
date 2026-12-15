"""Reconstruct archived receiver products and audit the certificate frontier."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import isqrt
from pathlib import Path
import subprocess

from audit_partial_gram_contrast import BASE, FILES, fresh_inputs, value


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-scale-receiver-frontier-20261216/protocol.json"
DIGEST = "129762c82b830ad1257a068b539bc1dd03f91543dc18b80f82357f7beba87309"
EPS = F(1, 65536)
GRID = 16777216


def norm2(vector):
    return sum(x * x for x in vector)


def rooted(number):
    n = isqrt(number.numerator * GRID**2 // number.denominator)
    lower = F(n, GRID)
    upper = lower if lower**2 == number else F(n + 1, GRID)
    assert lower**2 <= number <= upper**2
    return lower, upper


def selected_magnitude(x, levels):
    for index, (left, right) in enumerate(zip(levels, levels[1:])):
        middle = (left + right) / 2
        if x < middle or x == middle and index % 2 == 0:
            return left
    return levels[-1]


def exact_case(weight, base, columns, source, size, mode, name):
    if name == "symmetric-int4":
        levels = tuple(map(F, range(8)))
    else:
        levels = tuple(map(F, (0, "1/2", 1, "3/2", 2, 3, 4, 6)))
    groups, output, header = [], [F(0)] * len(weight), [F(0)] * len(weight)
    remainder, weights = [], []
    for start in range(0, len(source), size):
        end = start + size
        activation = source[start:end]
        ideal = max(abs(x) for x in activation) / levels[-1] or F(1)
        step = F(1)
        while step < ideal:
            step *= 2
        while step / 2 >= ideal:
            step /= 2
        encode_step = step if mode == "header-first" else ideal
        magnitudes = [selected_magnitude(abs(x) / encode_step, levels) for x in activation]
        codes2 = [int(2 * code) if x >= 0 else -int(2 * code) for code, x in zip(magnitudes, activation)]
        partial = [0] * len(weight)
        for coeff, column in zip(codes2, columns[start:end], strict=True):
            for idx, weight_integer in enumerate(column):
                partial[idx] += coeff * weight_integer
        decoded = tuple(F(number, 2 * base) * step for number in partial)
        a = ideal / step
        for idx, val in enumerate(decoded):
            output[idx] += val
            header[idx] += val * a
        e2 = sum((x - F(code, 2) * ideal)**2 for x, code in zip(activation, codes2, strict=True))
        f2 = F(sum(number**2 for column in columns[start:end] for number in column), base**2)
        w2 = norm2(decoded)
        groups.append({"a": a, "w2": w2, "source_residual2": e2, "weight_frobenius2": f2, "w": rooted(w2)[1]})
        remainder.append(e2)
        weights.append(f2)
    residual = min(rooted(sum(remainder) * sum(weights))[1],
                   sum(rooted(a * b)[1] for a, b in zip(remainder, weights, strict=True)))
    return groups, output, header, residual


def losses(groups, residual):
    exact = [(1 / row["a"], row["a"] * row["w"]) for row in groups]
    exact.append((F(0), residual))
    upper = [(F(0), residual)]
    for i in range(4):
        lo, hi = F(4 + i, 4), F(5 + i, 4)
        points = [(point, mass) for point, mass in exact if lo <= point < hi or i == 3 and point == hi]
        weight = sum(mass for _, mass in points)
        first_moment = sum(point * mass for point, mass in points)
        left_mass = (hi * weight - first_moment) / (hi - lo)
        upper.extend(((lo, left_mass), (hi, weight - left_mass)))
    return exact, upper


def absolute_objective(points, position):
    return sum(weight * abs(position - point) for point, weight in points)


def validate_decisions(record, groups, residual, decoded2, cosine):
    exact, upper = losses(groups, residual)
    cap = cosine * rooted(decoded2)[0] / EPS
    weights = sum(row["w"] for row in groups)
    lo, hi = min(row["a"] for row in groups), max(row["a"] for row in groups)
    for name in ("unit", "fixed", "range", "buckets", "full-profile"):
        beta, bound = F(record[name]["beta"]), F(record[name]["bound"])
        points = upper if name == "buckets" else exact
        if name == "range":
            expected = min(2 / (lo + hi), cap) if residual < weights * lo else F(0)
            assert beta == expected
            expectation = max(abs(beta * lo - 1), abs(beta * hi - 1)) * weights + residual * beta
        else:
            expectation = absolute_objective(points, beta)
            if name in ("unit", "fixed"):
                assert beta == (1 if name == "unit" else F(4, 3))
            else:
                candidates = {F(0), cap} | {point for point, _ in points if 0 < point < cap}
                assert 0 <= beta <= cap and expectation == min(absolute_objective(points, point) for point in candidates)
        assert expectation == bound
        assert record[name]["accept"] == (0 < beta <= cap and bound**2 <= (1 - cosine**2) * decoded2)


def verify_case(record, identity, raw, expected, cosines, totals=None):
    assert tuple(record[field] for field in ("layer", "spatial_index", "group_size", "format", "mode")) == identity
    groups, output, header, radius = expected
    assert [{name: F(number) for name, number in row.items()} for row in record["groups"]] == groups
    decoded2 = norm2(output)
    assert F(record["decoded2"]) == decoded2 and F(record["payload_radius"]) == radius
    for contract, reference, residual in (("headers", header, F(0)), ("full", raw, radius)):
        norms = norm2(reference)
        inner = sum(a * b for a, b in zip(reference, output, strict=True))
        assert min(norms, decoded2) > EPS**2
        labels = record["labels"][contract]
        assert F(labels["reference2"]) == norms and F(labels["inner"]) == inner
        for index, cosine in enumerate(cosines):
            decision = record["decisions"][contract][index]
            actual = inner >= 0 and inner**2 >= norms * decoded2 * cosine**2
            assert labels["accept"][index] == actual
            validate_decisions(decision, groups, residual, decoded2, cosine)
            hits = [name for name, outcome in decision.items() if outcome["accept"]]
            assert not hits or actual
            if totals is not None:
                row = totals[contract, identity[2], identity[3], identity[4], str(cosine)]
                row["cases"] += 1
                row["actual"] += int(actual)
                for name in decision:
                    row[name] += int(name in hits)


def controls(record, identity, raw, expected, cosines, names):
    for index, name in enumerate(names):
        broken = json.loads(json.dumps(record))
        if index == 0:
            broken["spatial_index"] += 1
        elif index == 1:
            broken["payload_radius"] = "0"
        elif index == 2:
            broken["groups"][0]["w"] = str(F(broken["groups"][0]["w"]) + 1)
        else:
            broken["labels"]["headers"]["accept"][0] = not broken["labels"]["headers"]["accept"][0]
        try:
            verify_case(broken, identity, raw, expected, cosines)
        except AssertionError:
            continue
        raise AssertionError("modified receiver record accepted: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    specification = PROTOCOL.read_bytes()
    assert sha256(specification).hexdigest() == DIGEST
    protocol = json.loads(specification)
    for name, digest in FILES.items():
        assert sha256((ROOT / BASE / name).read_bytes()).hexdigest() == digest
    cosines = tuple(map(F, protocol["tolerance_cosines"]))
    count = 0
    totals = defaultdict(lambda: defaultdict(int))
    with (args.directory / "cases.jsonl").open() as stream:
        for block in (0, 1, 2):
            matrix, sources, indices = fresh_inputs(block)
            rows = tuple(tuple(map(value, row)) for row in matrix)
            base = max(x.denominator for row in rows for x in row)
            columns = tuple(tuple(int(x * base) for x in column) for column in zip(*rows))
            for words, spatial in zip(sources, indices, strict=True):
                source = tuple(map(value, words))
                raw = tuple(sum(w * x for w, x in zip(row, source, strict=True)) for row in rows)
                for size, name, mode in product(protocol["group_sizes"], protocol["formats"], protocol["encoder_modes"]):
                    identity = (f"stages.0.blocks.{block}.mlp.fc2", spatial, size, name, mode)
                    case = json.loads(next(stream))
                    expected = exact_case(rows, base, columns, source, size, mode, name)
                    verify_case(case, identity, raw, expected, cosines, totals)
                    if not count:
                        controls(case, identity, raw, expected, cosines, protocol["controls"])
                    count += 1
        assert not next(stream, "")
    summary = [{"contract": key[0], "group_size": key[1], "format": key[2], "mode": key[3],
                "cosine": key[4], **counts} for key, counts in sorted(totals.items())]
    result = {"status": "complete", "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "protocol_sha256": DIGEST, "cases": count, "summary": summary,
              "rejected_controls": protocol["controls"]}
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "summary"}))


if __name__ == "__main__":
    main()
