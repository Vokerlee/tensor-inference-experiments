"""Frozen sparse/mixed-binade profiles, including a non-adjacent-gap hypothesis."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback


PATHS = ("scripts/probe_sparse_binade_order.py", "scripts/audit_sparse_binade_order.py",
         ".github/workflows/sparse-binade-order.yml")
PAIRS = ((4, 3), (5, 3), (5, 4), (6, 4), (8, 4))


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def sources(b, depth):
    return [0] + sorted({value << exponent for exponent in range(depth + 1)
                         for value in range(1 << (b - 1), 1 << b)})


def rounding_table(values, b, bits, depth):
    entries = [(0, 0)]
    for exponent in range(depth + 1):
        entries += [(code << (b - bits + exponent), code % 2)
                    for code in range(1 << (bits - 1), 1 << bits)]
    entries.append((1 << (b + depth), 0))
    return [min(entries, key=lambda item: (abs(value - item[0]), item[1]))[0] for value in values]


def receivers(k, t):
    if k == 2:
        return {"identity": [[1, 0], [0, 1]], "rank_one": [[1, 1]],
                "equality_pos": [[t, 1], [0, t]], "equality_neg": [[t, -1], [0, t]],
                "violated": [[t, 2], [0, t]], "orthogonal": [[1, 1], [1, -1]]}
    a = t + 1
    return {"identity": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "rank_one": [[1, 1, 1]],
            "pair_plus_single": [[1, 1, 0], [0, 0, 1]],
            "chain": [[a, 1, 0], [0, a, 1], [0, 0, a]],
            "correlated": [[2, 2, 2], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "orthogonal": [[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]]}


def signature(source, b):
    support = sum(1 << i for i, value in enumerate(source) if value)
    upper = sum(1 << i for i, value in enumerate(source) if value >= 1 << b)
    return support, upper


def fixed_label(matrix, support, upper, h):
    active = [i for i in range(len(matrix)) if support & (1 << i)]
    scales = [2 if upper & (1 << i) else 1 for i in range(len(matrix))]
    return all(scales[i] * matrix[i][i] >= h * sum(scales[j] * abs(matrix[i][j]) for j in active if j != i)
               for i in active)


def direct_errors(receiver, original, reconstructed):
    residual = [value - source for value, source in zip(reconstructed, original, strict=True)]
    return [sum(weight * value for weight, value in zip(row, residual, strict=True)) for row in receiver]


def make_case(name, receiver, values, fine, coarse, b, p, q, depth, k):
    h, t = 1 << (b - p - 1), 1 << (b - p - 1 + depth)
    matrix = [[sum(row[i] * row[j] for row in receiver) for j in range(k)] for i in range(k)]
    residuals = {value: (qf - value, qc - value) for value, qf, qc in zip(values, fine, coarse, strict=True)}
    minimum_by_count, argmin_by_count = [None] * (k + 1), [None] * (k + 1)
    signature_minima, profile = {}, []
    for source in product(values, repeat=k):
        rf, rc = zip(*(residuals[value] for value in source), strict=True)
        contrast = sum(matrix[i][j] * (rc[i] * rc[j] - rf[i] * rf[j]) for i in range(k) for j in range(k))
        profile.append(contrast)
        support, upper = signature(source, b)
        count = support.bit_count()
        if minimum_by_count[count] is None or contrast < minimum_by_count[count]:
            minimum_by_count[count], argmin_by_count[count] = contrast, list(source)
        if (support, upper) not in signature_minima or contrast < signature_minima[(support, upper)][0]:
            signature_minima[(support, upper)] = contrast, list(source)
    signatures = [[support, upper, minimum, source, fixed_label(matrix, support, upper, h), minimum >= 0]
                  for (support, upper), (minimum, source) in sorted(signature_minima.items())]
    margins = [[matrix[i][i] - t * sum(sorted((abs(matrix[i][j]) for j in range(k) if j != i), reverse=True)[:s - 1])
                for i in range(k)] for s in range(1, k + 1)]
    labels = [True] + [min(row) >= 0 for row in margins]
    actual = [min(minimum_by_count[:s + 1]) >= 0 for s in range(k + 1)]
    fine_map, coarse_map = dict(zip(values, fine, strict=True)), dict(zip(values, coarse, strict=True))
    witnesses = []
    base = 1 << (b - 1)
    for s, row_margins in enumerate(margins, 1):
        for i, margin in enumerate(row_margins):
            if margin >= 0:
                continue
            neighbors = sorted((j for j in range(k) if j != i), key=lambda j: (-abs(matrix[i][j]), j))[:s - 1]
            source = [0] * k
            source[i] = base + h + 1
            for j in neighbors:
                sign = (matrix[i][j] > 0) - (matrix[i][j] < 0)
                source[j] = (3 * base // 2 - h * sign) << depth
            qf, qc = [fine_map[value] for value in source], [coarse_map[value] for value in source]
            ef, ec = direct_errors(receiver, source, qf), direct_errors(receiver, source, qc)
            lf, lc = sum(value * value for value in ef), sum(value * value for value in ec)
            witnesses.append(dict(limit=s, row=i, margin=margin, source=source, fine=qf, coarse=qc,
                                  fine_errors=ef, coarse_errors=ec, fine_loss=lf, coarse_loss=lc, contrast=lc - lf))
    return dict(id=name, receiver=receiver, gram=matrix, contrasts=profile,
                minimum_by_count=minimum_by_count, argmin_by_count=argmin_by_count,
                signature_minima=signatures, margins=margins, global_labels=labels,
                actual_by_limit=actual, witnesses=witnesses)


def make_row(b, p, q, depth, k):
    values = sources(b, depth)
    fine, coarse = rounding_table(values, b, p, depth), rounding_table(values, b, q, depth)
    t = 1 << (b - p - 1 + depth)
    return dict(source_bits=b, fine_bits=p, coarse_bits=q, depth=depth, k=k,
                hypothesis="H1" if q == p - 1 else "H2", source_unit_exponent=1 - b,
                source_units=values, fine_units=fine, coarse_units=coarse,
                signature_columns=["support_mask", "upper_binade_mask", "minimum", "argmin", "criterion", "actual"],
                cases=[make_case(name, receiver, values, fine, coarse, b, p, q, depth, k)
                       for name, receiver in receivers(k, t).items()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(
        schema="sparse-binade-order-v1", protocol_sha256=args.protocol_sha256,
        source_hashes={path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS},
        profile_order="lexicographic source tuples; Ec-Ef in source-unit squared",
        limitations="Finite decoded-value evidence; H2 may be falsified without invalidating the audit; no native cost or priority claim"))
    totals = dict(rows=0, receivers=0, contrasts=0)
    try:
        with (args.output / "records.jsonl").open("w") as stream:
            for b, p in PAIRS:
                for q in sorted({p - 1, 2}):
                    for depth in (0, 1):
                        for k in ((2, 3) if b <= 5 else (2,)):
                            row = make_row(b, p, q, depth, k)
                            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                            totals["rows"] += 1
                            totals["receivers"] += len(row["cases"])
                            totals["contrasts"] += sum(len(case["contrasts"]) for case in row["cases"])
        save(args.output / "producer.json", dict(status="recorded", **totals))
        print(json.dumps(dict(status="recorded", **totals)))
    except Exception:
        save(args.output / "producer-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
