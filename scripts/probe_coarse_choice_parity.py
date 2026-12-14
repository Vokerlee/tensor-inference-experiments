"""Frozen phase certificates and complete small joint coarse-choice oracles."""

import argparse
from bisect import bisect_left
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback


PATHS = ("scripts/probe_coarse_choice_parity.py", "scripts/audit_coarse_choice_parity.py",
         ".github/workflows/coarse-choice-parity.yml")
HS = (1, 2, 3, 4, 8, 16)
TRIPLES = ((4, 3, 2), (5, 4, 3), (5, 4, 2), (6, 4, 3), (6, 4, 2),
           (8, 4, 3), (8, 4, 2), (8, 3, 2))


def encoded(value):
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: encoded(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encoded(item) for item in value]
    return value


def save(path, value):
    path.write_text(json.dumps(encoded(value), sort_keys=True, separators=(",", ":")) + "\n")


def phase_rows():
    for h in HS:
        states = [(r, k, r + 2 * h * k) for r in range(-h, h + 1) for k in range(-4, 5)
                  if k % 2 == 0 or abs(r) < h]
        comparisons = []
        for (r, _, s), (u, _, v) in product(states, repeat=2):
            left, right, cross = s * s - r * r, v * v - u * u, s * v - r * u
            comparisons.append([left, right, cross, h * (left + right) - 2 * abs(cross)])
        yield dict(h=h, states=states, comparisons=comparisons)


def proof_rows():
    for h, a, b in product(HS, range(-4, 5), range(-4, 5)):
        f = h * (a * a + b * b) + 2 * a * b - abs(h * a + b) - abs(h * b + a)
        f2 = 2 * (a * a + b * b) + 2 * a * b - abs(2 * a + b) - abs(2 * b + a)
        correction = (a % 2) * abs(h * a + b) + (b % 2) * abs(h * b + a)
        yield dict(h=h, a=a, b=b, H=h * f + correction, f=f, f2=f2,
                   parity_correction=correction, unit_exception=a * a + b * b == 1)


def table(b, bits):
    step = 1 << (b - bits)
    return [(code * step, code % 2) for code in range(1 << (bits - 1), (1 << bits) + 1)]


def nearest(value, entries):
    return min(entries, key=lambda item: (abs(value - item[0]), item[1]))[0]


def neighbors(value, entries):
    values = [item[0] for item in entries]
    index = bisect_left(values, value)
    return [value] if values[index] == value else values[index - 1:index + 1]


def receivers(k, h):
    if k == 2:
        return {"identity": [[1, 0], [0, 1]], "rank_one": [[1, 1]],
                "equality_pos": [[h, 1], [0, h]], "equality_neg": [[h, -1], [0, h]],
                "violated": [[h, 2], [0, h]], "orthogonal": [[1, 1], [1, -1]]}
    a = h + 1
    return {"identity": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "rank_one": [[1, 1, 1]],
            "pair_plus_single": [[1, 1, 0], [0, 0, 1]], "chain": [[a, 1, 0], [0, a, 1], [0, 0, a]],
            "correlated": [[2, 2, 2], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "orthogonal": [[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]]}


def quadratic(matrix, error):
    return sum(error[i] * matrix[i][j] * error[j] for i in range(len(error)) for j in range(len(error)))


def output_error(receiver, source, reconstructed):
    return [sum(weight * (value - original) for weight, value, original in zip(row, reconstructed, source, strict=True))
            for row in receiver]


def case(name, receiver, sources, fine, adjacent, b, p, k):
    h, base = 1 << (b - p - 1), 1 << (b - 1)
    matrix = [[sum(row[i] * row[j] for row in receiver) for j in range(k)] for i in range(k)]
    margins = [matrix[i][i] - h * sum(abs(matrix[i][j]) for j in range(k) if j != i) for i in range(k)]
    fine_map, adjacent_map = dict(zip(sources, fine, strict=True)), dict(zip(sources, adjacent, strict=True))
    fine_losses, coarse_losses, minima, argmins = [], [], [], []
    for source in product(sources, repeat=k):
        fine_losses.append(quadratic(matrix, [fine_map[value] - value for value in source]))
        losses = [quadratic(matrix, [value - original for value, original in zip(codes, source, strict=True)])
                  for codes in product(*(adjacent_map[value] for value in source))]
        coarse_losses.extend(losses)
        minima.append(min(losses))
        argmins.append(losses.index(min(losses)))
    witnesses = []
    for i, margin in enumerate(margins):
        if margin >= 0:
            continue
        source = [3 * base // 2 - h * ((matrix[i][j] > 0) - (matrix[i][j] < 0)) for j in range(k)]
        source[i] = base + h + 1
        qf = [nearest(value, table(b, p)) for value in source]
        ef = output_error(receiver, source, qf)
        alternatives = []
        for q in range(2, p):
            codes = [nearest(value, table(b, q)) for value in source]
            errors = output_error(receiver, source, codes)
            alternatives.append(dict(precision=q, codes=codes, errors=errors, loss=sum(value * value for value in errors)))
        witnesses.append(dict(row=i, source=source, fine=qf, fine_errors=ef,
                              fine_loss=sum(value * value for value in ef), all_nearest=alternatives))
    return dict(id=name, receiver=receiver, gram=matrix, margins=margins,
                criterion=all(value >= 0 for value in margins), fine_losses=fine_losses,
                coarse_losses=coarse_losses, minimum_coarse=minima, first_argmin=argmins,
                minimum_contrast=min(coarse - fine for coarse, fine in zip(minima, fine_losses, strict=True)),
                witnesses=witnesses)


def choice_row(b, p, q, k):
    sources = list(range(1 << (b - 1), 1 << b))
    fine = [nearest(value, table(b, p)) for value in sources]
    adjacent = [neighbors(value, table(b, q)) for value in sources]
    h = 1 << (b - p - 1)
    return dict(parameters=[b, p, q, k], source_units=sources, fine_units=fine, adjacent_units=adjacent,
                cases=[case(name, receiver, sources, fine, adjacent, b, p, k)
                       for name, receiver in receivers(k, h).items()])


def counterexamples():
    result = []
    for h in HS:
        r, s = [-h, h], [h, h]
        gap = h * sum(v * v - u * u for u, v in zip(r, s, strict=True)) - 2 * abs(s[0] * s[1] - r[0] * r[1])
        result.append(dict(id=f"deleted_parity/{h}", h=h, fine_residuals=r, coarse_residuals=s,
                           k=[1, 0], gap=gap, within_contract=False, violated="odd_k_endpoint"))
    specs = [
        ("half_away_tie", [Fraction(9, 8), Fraction(11, 8)], [Fraction(5, 4), Fraction(3, 2)], [Fraction(1), Fraction(3, 2)], [Fraction(1), Fraction(1)], "fine_not_nearest_even"),
        ("whole_floating_book", [Fraction(9, 8)] * 2, [Fraction(1)] * 2, [Fraction(1, 4), Fraction(2)], [Fraction(1)] * 2, "outside_local_coarse_lattice"),
        ("inactive_correction", [Fraction(9, 8), Fraction(0)], [Fraction(1), Fraction(0)], [Fraction(1), Fraction(1, 2)], [Fraction(1), Fraction(1, 4)], "nonzero_on_inactive_coordinate"),
    ]
    for name, source, fine, coarse, weights, violation in specs:
        ref = sum(value * weight for value, weight in zip(source, weights, strict=True))
        yf, yc = (sum(value * weight for value, weight in zip(codes, weights, strict=True)) for codes in (fine, coarse))
        result.append(dict(id=name, source=source, fine=fine, coarse=coarse, weights=weights,
                           reference=ref, fine_output=yf, coarse_output=yc, fine_loss=(yf - ref) ** 2,
                           coarse_loss=(yc - ref) ** 2, within_contract=False, violated=violation))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(
        schema="coarse-choice-parity-v1", protocol_sha256=args.protocol_sha256,
        source_hashes={path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS},
        phase_columns=["left_square_change", "right_square_change", "cross_change", "gap"],
        orders="phase: Cartesian states; choices: lexicographic sources then scalar adjacent menus",
        scope="Finite phase/choice verification; no general proof, novelty, runtime algorithm or hardware cost claim"))
    totals = dict(phase_pairs=0, proof_rows=0, rows=0, receivers=0, sources=0, choices=0)
    try:
        for filename, rows, key in (("phase.jsonl", phase_rows(), "phase_pairs"), ("proof.jsonl", proof_rows(), "proof_rows")):
            with (args.output / filename).open("w") as stream:
                for row in rows:
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    totals[key] += len(row["comparisons"]) if key == "phase_pairs" else 1
        with (args.output / "choices.jsonl").open("w") as stream:
            for b, p, q in TRIPLES:
                for k in ((2, 3) if b <= 5 else (2,)):
                    row = choice_row(b, p, q, k)
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    totals["rows"] += 1
                    totals["receivers"] += len(row["cases"])
                    totals["sources"] += sum(len(case["fine_losses"]) for case in row["cases"])
                    totals["choices"] += sum(len(case["coarse_losses"]) for case in row["cases"])
        controls = counterexamples()
        save(args.output / "counterexamples.json", controls)
        save(args.output / "producer.json", dict(status="recorded", **totals, counterexamples=len(controls)))
        print(json.dumps(dict(status="recorded", **totals, counterexamples=len(controls))))
    except Exception:
        save(args.output / "producer-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
