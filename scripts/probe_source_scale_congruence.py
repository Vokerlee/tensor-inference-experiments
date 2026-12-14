"""Record complete rational-scale phase and receiving-order certificates."""

import argparse
from hashlib import sha256
from itertools import product
import json
from math import gcd
from pathlib import Path
import traceback


PATHS = ("scripts/probe_source_scale_congruence.py", "scripts/audit_source_scale_congruence.py",
         ".github/workflows/source-scale-congruence.yml")
PAIRS = ((1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 3), (2, 5),
         (3, 1), (3, 2), (3, 4), (3, 5), (3, 7), (3, 8), (4, 1), (4, 3), (4, 5),
         (5, 1), (5, 2), (5, 3), (5, 4), (5, 6), (6, 1), (6, 5), (6, 7),
         (7, 1), (7, 2), (7, 3), (7, 4), (8, 1), (8, 3), (9, 1), (9, 2), (9, 4))


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def nearest_index(value, step):
    index, remainder = divmod(value, step)
    return index + (2 * remainder > step or (2 * remainder == step and index % 2 == 1))


def sources(a, b):
    period = a if b % 2 == 0 else 2 * a
    result = []
    for n in range(period):
        u, m = b * n, nearest_index(b * n, a)
        floor = u // (2 * a) * 2 * a
        result.append(dict(index=n, source_units=u, fine_index=m, fine_units=a * m,
                           residual=a * m - u,
                           coarse_units=[floor] if floor == u else [floor, floor + 2 * a]))
    return result


def receivers(gamma):
    return dict(identity=[[1, 0], [0, 1]], rank_one=[[1, 1]],
                equality_pos=[[gamma, 1], [0, gamma]], equality_neg=[[gamma, -1], [0, gamma]],
                violated=[[gamma, 2], [0, gamma]], orthogonal=[[1, 1], [1, -1]])


def gram(receiver):
    return [[sum(row[i] * row[j] for row in receiver) for j in range(2)] for i in range(2)]


def loss(matrix, error):
    return sum(error[i] * matrix[i][j] * error[j] for i in range(2) for j in range(2))


def profiles(matrix, entries):
    result = []
    for pair in product(entries, repeat=2):
        source = [item["source_units"] for item in pair]
        fine = loss(matrix, [item["residual"] for item in pair])
        coarse = [loss(matrix, [codes[i] - source[i] for i in range(2)])
                  for codes in product(*(item["coarse_units"] for item in pair))]
        result.append([fine, coarse, min(coarse), coarse.index(min(coarse))])
    return result


def witnesses(a, b, matrix, entries, gamma, margins):
    if b % 2 == 0 or a == 1:
        return []
    result = []
    radius = a // 2
    for i, margin in enumerate(margins):
        if margin >= 0:
            continue
        selected = []
        for j in range(2):
            target = radius - (a % 2 == 0) if i == j else radius * ((matrix[i][j] > 0) - (matrix[i][j] < 0))
            selected.append(next(item for item in entries
                                 if item["residual"] == target and item["fine_index"] % 2 == (i == j)))
        source = [item["source_units"] for item in selected]
        fine = [item["fine_units"] for item in selected]
        coarse = [fine[j] - a * (i == j) for j in range(2)]
        fine_loss = loss(matrix, [fine[j] - source[j] for j in range(2)])
        coarse_loss = loss(matrix, [coarse[j] - source[j] for j in range(2)])
        result.append(dict(row=i, source_indices=[item["index"] for item in selected],
                           fine=fine, coarse=coarse, fine_loss=fine_loss, coarse_loss=coarse_loss,
                           contrast=coarse_loss - fine_loss, predicted_contrast=(2 * a if a % 2 == 0 else a) * margin))
    return result


def row(a, b):
    assert gcd(a, b) == 1
    entries = sources(a, b)
    gamma = 1 if a == 1 else a // 2 if a % 2 == 0 else a - 1
    states = sorted({(item["residual"], k, item["residual"] + a * k)
                     for item in entries for k in range(-4, 5) if (item["fine_index"] + k) % 2 == 0})
    gaps = []
    if b % 2 and a > 1:
        for (r, _, s), (u, _, v) in product(states, repeat=2):
            gaps.append(gamma * (s * s - r * r + v * v - u * u) - 2 * abs(s * v - r * u))
    cases = []
    for name, receiver in receivers(gamma).items():
        matrix = gram(receiver)
        margins = [matrix[i][i] - gamma * abs(matrix[i][1 - i]) for i in range(2)]
        data = profiles(matrix, entries)
        cases.append(dict(id=name, receiver=receiver, gram=matrix, margins=margins,
                          dd=all(value >= 0 for value in margins),
                          order=all(item[2] >= item[0] for item in data), profiles=data,
                          witnesses=witnesses(a, b, matrix, entries, gamma, margins)))
    return dict(parameters=[a, b], period=len(entries), source_table=entries, gamma=gamma,
                phase_class="even_denominator" if b % 2 == 0 else "even_numerator" if a % 2 == 0 else "odd_numerator",
                states=states, pair_gaps=gaps, cases=cases)


def safe_family():
    result = []
    for size in (3, 4, 8, 16):
        receiver = [[size, 1], [0, 1]]
        matrix = gram(receiver)
        data = []
        for n in product(range(3), repeat=2):
            u = [2 * value for value in n]
            r = [3 * nearest_index(value, 3) - value for value in u]
            fine = loss(matrix, r)
            coarse = [loss(matrix, [6 * codes[i] - u[i] for i in range(2)])
                      for codes in product(range(-4, 5), repeat=2)]
            data.append([fine, coarse, min(coarse), coarse.index(min(coarse))])
        result.append(dict(L=size, receiver=receiver, gram=matrix, profiles=data,
                           fine_nonzero_bound=size * size + 2 * size + 2,
                           coarse_nonzero_bound=2 * size * size,
                           branch_slack=size * size - 2 * size - 2, second_row_ratio=[2, size]))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(
        schema="source-scale-congruence-v1", protocol_sha256=args.protocol_sha256,
        source_hashes={path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS},
        orders="source indices lexicographic; coarse adjacent menus ascending; phase Cartesian sorted states; safe code coefficients -4..4",
        units="integer eta=delta/B; delta=1; divide receiving SSE by B squared for physical units",
        scope="Finite rational phases and adjacent joint choices; safe-family coarse window only; general proof/priority/native arithmetic/energy not established"))
    totals = dict(rows=0, receivers=0, sources=0, choices=0, phase_states=0, phase_pairs=0, witnesses=0, even_denominator_mismatches=0)
    try:
        with (args.output / "rows.jsonl").open("w") as stream:
            for a, b in PAIRS:
                value = row(a, b)
                stream.write(json.dumps(value, separators=(",", ":")) + "\n")
                totals["rows"] += 1
                totals["phase_states"] += len(value["states"])
                totals["phase_pairs"] += len(value["pair_gaps"])
                for case in value["cases"]:
                    totals["receivers"] += 1
                    totals["sources"] += len(case["profiles"])
                    totals["choices"] += sum(len(profile[1]) for profile in case["profiles"])
                    totals["witnesses"] += len(case["witnesses"])
                    totals["even_denominator_mismatches"] += b % 2 == 0 and a > 1 and case["dd"] != case["order"]
        family = safe_family()
        save(args.output / "safe.json", family)
        save(args.output / "counterexample.json", dict(receiver=[[2, 1]], source=[2, 2], fine=[3, 3], coarse=[0, 6],
                                                      fine_loss=9, coarse_loss=0, physical_squared_unit=[1, 4], ordering_holds=False))
        totals.update(safe_families=len(family), safe_sources=sum(len(item["profiles"]) for item in family),
                      safe_choices=sum(len(profile[1]) for item in family for profile in item["profiles"]), counterexamples=1)
        save(args.output / "producer.json", dict(status="recorded", **totals))
        print(json.dumps(dict(status="recorded", **totals)))
    except Exception:
        save(args.output / "producer-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
