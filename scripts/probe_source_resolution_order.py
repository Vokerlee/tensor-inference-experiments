"""Frozen finite precision-order profiles; source units are exact dyadic values."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback


PATHS = ("scripts/probe_source_resolution_order.py", "scripts/audit_source_resolution_order.py",
         ".github/workflows/source-resolution-order.yml")


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n")


def receivers(h):
    return {
        "identity": [[1, 0], [0, 1]], "null_column": [[1, 0], [0, 0]],
        "rank_one": [[1, 1], [0, 0]], "equality_pos": [[h, 1], [0, h]],
        "equality_neg": [[h, -1], [0, h]], "violated": [[h, 2], [0, h]],
        "orthogonal": [[1, 1], [1, -1]], "zero": [[0, 0], [0, 0]],
    }


def round_table(b, p):
    step = 1 << (b - p)
    codebook = [(code * step, code) for code in range(1 << (p - 1), (1 << p) + 1)]
    return [min(codebook, key=lambda item: (abs(source - item[0]), item[1] % 2))[0]
            for source in range(1 << (b - 1), 1 << b)]


def gram(receiver):
    return [[sum(row[i] * row[j] for row in receiver) for j in range(2)] for i in range(2)]


def quadratic(matrix, error):
    return sum(error[i] * matrix[i][j] * error[j] for i in range(2) for j in range(2))


def witness(source, fine, coarse, matrix):
    low = min(fine)
    qf = [fine[value - low] for value in source]
    qc = [coarse[value - low] for value in source]
    ef = quadratic(matrix, [value - original for value, original in zip(qf, source, strict=True)])
    ec = quadratic(matrix, [value - original for value, original in zip(qc, source, strict=True)])
    return dict(source=source, fine=qf, coarse=qc, fine_loss=ef, coarse_loss=ec, contrast=ec - ef)


def make_case(identifier, receiver, sources, fine, coarse, h, b, p):
    matrix = gram(receiver)
    margins = [matrix[i][i] - h * abs(matrix[i][1 - i]) for i in range(2)]
    residuals = [(qf - source, qc - source) for source, qf, qc in zip(sources, fine, coarse, strict=True)]
    profile = [quadratic(matrix, [left[1], right[1]]) - quadratic(matrix, [left[0], right[0]])
               for left, right in product(residuals, repeat=2)]
    negative = next((index for index, value in enumerate(profile) if value < 0), None)
    first = None if negative is None else dict(source=[sources[negative // len(sources)], sources[negative % len(sources)]],
                                               contrast=profile[negative])
    witnesses = []
    base, step = 1 << (b - 1), 1 << (b - p)
    for row, margin in enumerate(margins):
        if margin >= 0:
            continue
        cross = matrix[row][1 - row]
        source = [0, 0]
        source[row] = base + 3 * step + h - 1
        source[1 - row] = 3 * base // 2 + h * ((cross > 0) - (cross < 0))
        witnesses.append(dict(row=row, **witness(source, fine, coarse, matrix)))
    return dict(id=identifier, receiver=receiver, gram=matrix, margins=margins,
                criterion=all(value >= 0 for value in margins), contrasts=profile,
                minimum=min(profile), first_negative=first, witnesses=witnesses)


def rank_fixture(b, p, h, fine, coarse):
    base, step = 1 << (b - 1), 1 << (b - p)
    source = [3 * base // 2] * 256
    source[0], source[1] = base + 3 * step + h - 1, 3 * base // 2 + h
    qf = [fine[value - base] for value in source]
    qc = [coarse[value - base] for value in source]
    ef = [qf[i] + qf[i + 1] - source[i] - source[i + 1] for i in range(0, 256, 2)]
    ec = [qc[i] + qc[i + 1] - source[i] - source[i + 1] for i in range(0, 256, 2)]
    return dict(receiver="disjoint_pair_sums_128x256", source=source, fine=qf, coarse=qc,
                fine_errors=ef, coarse_errors=ec, fine_loss=sum(value * value for value in ef),
                coarse_loss=sum(value * value for value in ec), criterion=h == 1,
                rank_obstruction_applies=h > 1)


def make_row(b, p):
    h = 1 << (b - p - 1)
    sources = list(range(1 << (b - 1), 1 << b))
    fine, coarse = round_table(b, p), round_table(b, p - 1)
    alphabet = sorted({(qf - value, qc - value) for value, qf, qc in zip(sources, fine, coarse, strict=True)})
    cases = [make_case(identifier, receiver, sources, fine, coarse, h, b, p)
             for identifier, receiver in receivers(h).items()]
    return dict(source_bits=b, fine_bits=p, h=h, source_unit_exponent=1 - b,
                source_units=sources, fine_units=fine, coarse_units=coarse,
                pair_alphabet=alphabet, cases=cases, rank_fixture=rank_fixture(b, p, h, fine, coarse))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(
        schema="source-resolution-order-v1", protocol_sha256=args.protocol_sha256,
        source_hashes={path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS},
        profile_order="lexicographic source pairs; contrast = coarse_loss - fine_loss in source-unit squared",
        scope="Finite exact decoded-value profiles, not general proof, novelty, target cost or learned-source prevalence"))
    try:
        rows = cases = contrasts = 0
        with (args.output / "records.jsonl").open("w") as stream:
            for b in range(4, 9):
                for p in range(3, b):
                    row = make_row(b, p)
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    rows += 1
                    cases += len(row["cases"])
                    contrasts += sum(len(case["contrasts"]) for case in row["cases"])
        save(args.output / "producer.json", dict(status="recorded", parameter_pairs=rows, receivers=cases, contrasts=contrasts))
        print(json.dumps(dict(status="recorded", parameter_pairs=rows, receivers=cases, contrasts=contrasts)))
    except Exception:
        save(args.output / "producer-failure.json", dict(status="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
