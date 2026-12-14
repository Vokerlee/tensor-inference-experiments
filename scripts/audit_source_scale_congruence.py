"""Independent codebook/direct-product audit; imports no producer code."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from math import gcd
from pathlib import Path
import traceback


PAIRS = ((1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 3), (2, 5),
         (3, 1), (3, 2), (3, 4), (3, 5), (3, 7), (3, 8), (4, 1), (4, 3), (4, 5),
         (5, 1), (5, 2), (5, 3), (5, 4), (5, 6), (6, 1), (6, 5), (6, 7),
         (7, 1), (7, 2), (7, 3), (7, 4), (8, 1), (8, 3), (9, 1), (9, 2), (9, 4))
PATHS = ("scripts/probe_source_scale_congruence.py", "scripts/audit_source_scale_congruence.py",
         ".github/workflows/source-scale-congruence.yml")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def fine(value, step):
    # Explicit codebook search; unlike the producer, no quotient tie rounding.
    candidates = range(-2, value // step + 3)
    code = min(candidates, key=lambda index: (abs(step * index - value), index % 2))
    return code, step * code


def coarse_menu(value, step):
    candidates = [step * index for index in range(-2, value // step + 3)]
    if value in candidates:
        return [value]
    return [max(code for code in candidates if code < value), min(code for code in candidates if code > value)]


def receiving_loss(receiver, error):
    return sum(sum(coefficient * item for coefficient, item in zip(row, error, strict=True)) ** 2
               for row in receiver)


def receiver_menu(gamma):
    return [("identity", [[1, 0], [0, 1]]), ("rank_one", [[1, 1]]),
            ("equality_pos", [[gamma, 1], [0, gamma]]), ("equality_neg", [[gamma, -1], [0, gamma]]),
            ("violated", [[gamma, 2], [0, gamma]]), ("orthogonal", [[1, 1], [1, -1]])]


def source_table(a, b):
    period = 2 * a // gcd(b, 2 * a)
    result = []
    for index in range(period):
        value = b * index
        code, rounded = fine(value, a)
        result.append(dict(index=index, source_units=value, fine_index=code, fine_units=rounded,
                           residual=rounded - value, coarse_units=coarse_menu(value, 2 * a)))
    return result


def check_row(value):
    a, b = value["parameters"]
    require((a, b) in PAIRS and gcd(a, b) == 1, "parameter domain")
    entries = source_table(a, b)
    require(value["period"] == len(entries) and value["source_table"] == entries, "complete source period or fine tie/menu")
    gamma = max(1, a // 2 if a % 2 == 0 else a - 1)
    label = "even_denominator" if b % 2 == 0 else "even_numerator" if a % 2 == 0 else "odd_numerator"
    require(value["gamma"] == gamma and value["phase_class"] == label, "coefficient/parity class")
    actual = set()
    for item in entries:
        rounded, r = item["fine_units"], item["residual"]
        for z in range((rounded - 4 * a) // (2 * a) - 1, (rounded + 4 * a) // (2 * a) + 2):
            coarse = 2 * a * z
            shift = (coarse - rounded) // a
            if -4 <= shift <= 4:
                actual.add((r, shift, coarse - item["source_units"]))
    predicted = set()
    for r, k in product(range(-a, a + 1), range(-4, 5)):
        legal = abs(2 * r) <= a if a % 2 == 0 else abs(2 * r) < a
        if b % 2 == 0:
            legal = legal and (k - r) % 2 == 0
        elif a % 2 == 0 and k % 2:
            legal = legal and abs(2 * r) < a
        if legal:
            predicted.add((r, k, r + a * k))
    require(actual == predicted, "phase classification does not match actual source casts")
    states = sorted(actual)
    require(value["states"] == [list(item) for item in states], "complete phase coverage")
    gaps = []
    if b % 2 and a > 1:
        for (r, _, s), (u, _, v) in product(states, repeat=2):
            signed = [(gamma * s * s + 2 * sign * s * v + gamma * v * v)
                      - (gamma * r * r + 2 * sign * r * u + gamma * u * u) for sign in (-1, 1)]
            gaps.append(min(signed))
        require(all(gap >= 0 for gap in gaps), "pair certificate falsified")
    require(value["pair_gaps"] == gaps, "complete signed phase-gap profile")
    expected_receivers = receiver_menu(gamma)
    require([case["id"] for case in value["cases"]] == [name for name, _ in expected_receivers], "receiver coverage")
    totals = dict(rows=1, receivers=0, sources=0, choices=0, phase_states=len(states), phase_pairs=len(gaps), witnesses=0, even_denominator_mismatches=0)
    for case, (name, receiver) in zip(value["cases"], expected_receivers, strict=True):
        require(case["receiver"] == receiver, "receiver mismatch")
        g00 = receiving_loss(receiver, [1, 0])
        g11 = receiving_loss(receiver, [0, 1])
        g01 = (receiving_loss(receiver, [1, 1]) - g00 - g11) // 2
        matrix = [[g00, g01], [g01, g11]]
        require(case["gram"] == matrix, "Gram entries")
        margins = [g00 - gamma * abs(g01), g11 - gamma * abs(g01)]
        dd = all(item >= 0 for item in margins)
        require(case["margins"] == margins and case["dd"] == dd, "Gram row margins")
        expected = []
        for pair in product(entries, repeat=2):
            u = [item["source_units"] for item in pair]
            fine_loss = receiving_loss(receiver, [item["residual"] for item in pair])
            alternatives = [receiving_loss(receiver, [codes[i] - u[i] for i in range(2)])
                            for codes in product(*(item["coarse_units"] for item in pair))]
            expected.append([fine_loss, alternatives, min(alternatives), alternatives.index(min(alternatives))])
        require(case["profiles"] == expected, "full fine/coarse oracle profile")
        order = all(item[2] >= item[0] for item in expected)
        require(case["order"] == order, "order label")
        if a == 1:
            require(order and all(item[0] == 0 for item in expected), "A1 identity")
        elif b % 2:
            require(dd == order, "odd-denominator order criterion falsified")
        expected_witnesses = []
        if b % 2 and a > 1:
            for i, margin in enumerate(margins):
                if margin >= 0:
                    continue
                selected = []
                for j in range(2):
                    radius = a // 2
                    target = radius - (a % 2 == 0) if j == i else radius * ((g01 > 0) - (g01 < 0))
                    selected.append(min((item for item in entries if item["residual"] == target
                                         and item["fine_index"] % 2 == (j == i)), key=lambda item: item["index"]))
                fine_codes = [item["fine_units"] for item in selected]
                coarse_codes = [code - a if j == i else code for j, code in enumerate(fine_codes)]
                require(all(code in item["coarse_units"] for code, item in zip(coarse_codes, selected, strict=True)), "witness admissibility")
                lf = receiving_loss(receiver, [item["residual"] for item in selected])
                lc = receiving_loss(receiver, [code - item["source_units"] for code, item in zip(coarse_codes, selected, strict=True)])
                predicted_contrast = (2 * a if a % 2 == 0 else a) * margin
                require(lc - lf == predicted_contrast < 0, "sharp witness contrast falsified")
                expected_witnesses.append(dict(row=i, source_indices=[item["index"] for item in selected],
                                               fine=fine_codes, coarse=coarse_codes, fine_loss=lf, coarse_loss=lc,
                                               contrast=lc - lf, predicted_contrast=predicted_contrast))
        require(case["witnesses"] == expected_witnesses, "complete sharp witnesses")
        totals["receivers"] += 1
        totals["sources"] += len(expected)
        totals["choices"] += sum(len(profile[1]) for profile in expected)
        totals["witnesses"] += len(expected_witnesses)
        totals["even_denominator_mismatches"] += b % 2 == 0 and a > 1 and dd != order
    return totals


def check_safe(item):
    size = item["L"]
    require(size in (3, 4, 8, 16), "safe-family parameter")
    receiver = [[size, 1], [0, 1]]
    require(item["receiver"] == receiver and item["gram"] == [[size * size, size], [size, 2]], "safe-family receiver")
    expected = []
    for n in product(range(3), repeat=2):
        source = [2 * value for value in n]
        residual = [fine(value, 3)[1] - value for value in source]
        lf = receiving_loss(receiver, residual)
        coarse_losses = []
        for coefficients in product(range(-4, 5), repeat=2):
            error = [6 * coefficients[i] - source[i] for i in range(2)]
            lc = receiving_loss(receiver, error)
            # Twice the completed-square identity, with no division.
            require(2 * lc == (2 * error[1] + size * error[0]) ** 2 + size * size * error[0] ** 2, "square identity")
            if residual[0]:
                require(abs(error[0]) >= 2 and lf <= size * size + 2 * size + 2 and lc >= 2 * size * size, "nonzero residual branch")
            elif error[0]:
                require(abs(error[0]) >= 6 and lf <= 2 and lc >= 18 * size * size, "zero source residual correction branch")
            else:
                require(lc >= lf, "zero first-coordinate branch")
            coarse_losses.append(lc)
        require(min(coarse_losses) >= lf, "safe family falsified in coarse window")
        expected.append([lf, coarse_losses, min(coarse_losses), coarse_losses.index(min(coarse_losses))])
    require(item["profiles"] == expected, "complete safe-family window profile")
    require(item["fine_nonzero_bound"] == size * size + 2 * size + 2, "fine branch bound")
    require(item["coarse_nonzero_bound"] == 2 * size * size, "coarse branch bound")
    require(item["branch_slack"] == size * size - 2 * size - 2 >= 0, "algebraic branch slack")
    require(item["second_row_ratio"] == [2, size], "DD ratio")


def check_counter(item):
    expected = dict(receiver=[[2, 1]], source=[2, 2], fine=[3, 3], coarse=[0, 6], fine_loss=9,
                    coarse_loss=0, physical_squared_unit=[1, 4], ordering_holds=False)
    require(item == expected, "counterexample contract or label")
    require([fine(value, 3)[1] for value in item["source"]] == item["fine"], "counterexample fine cast")
    for codes, key in ((item["fine"], "fine_loss"), (item["coarse"], "coarse_loss")):
        require(receiving_loss(item["receiver"], [codes[i] - item["source"][i] for i in range(2)]) == item[key], "counterexample direct loss")
    require(all(code in coarse_menu(value, 6) for code, value in zip(item["coarse"], item["source"], strict=True)), "counterexample adjacent coarse codes")
    require(item["coarse_loss"] < item["fine_loss"], "zero-coefficient counterexample falsified")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    totals = dict(rows=0, receivers=0, sources=0, choices=0, phase_states=0, phase_pairs=0, witnesses=0, even_denominator_mismatches=0)
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["protocol_sha256"] == args.protocol_sha256, "protocol hash")
        require(provenance["source_hashes"] == {path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS}, "three-source hashes")
        rows = [json.loads(line) for line in (args.directory / "rows.jsonl").read_text().splitlines()]
        require([tuple(row["parameters"]) for row in rows] == list(PAIRS), "pair coverage")
        for row in rows:
            for key, value in check_row(row).items():
                totals[key] += value
        family = json.loads((args.directory / "safe.json").read_text())
        require([item["L"] for item in family] == [3, 4, 8, 16], "safe-family coverage")
        for item in family:
            check_safe(item)
        counter = json.loads((args.directory / "counterexample.json").read_text())
        check_counter(counter)
        totals.update(safe_families=len(family), safe_sources=sum(len(item["profiles"]) for item in family),
                      safe_choices=sum(len(profile[1]) for item in family for profile in item["profiles"]), counterexamples=1)
        require(json.loads((args.directory / "producer.json").read_text()) == dict(status="recorded", **totals), "producer summary")
        faults = []

        def reject(name, source, mutate, checker):
            damaged = deepcopy(source)
            mutate(damaged)
            try:
                checker(damaged)
            except ValueError as error:
                faults.append(dict(id=name, unit=damaged, rejected=True, message=str(error)))
                return
            raise ValueError("accepted damaged unit: " + name)

        by_pair = {tuple(row["parameters"]): row for row in rows}
        reject("source_period", by_pair[(2, 1)], lambda unit: unit["source_table"].pop(), check_row)
        reject("fine_tie", by_pair[(2, 1)], lambda unit: unit["source_table"][1].update(fine_index=1, fine_units=2, residual=1), check_row)
        reject("phase_omission", by_pair[(3, 1)], lambda unit: unit["states"].pop(), check_row)
        reject("parity_class", by_pair[(3, 2)], lambda unit: unit.update(phase_class="odd_numerator"), check_row)
        reject("coarse_loss", by_pair[(3, 1)], lambda unit: unit["cases"][0]["profiles"][0][1].__setitem__(0, 1), check_row)
        reject("sharp_witness", by_pair[(3, 1)], lambda unit: unit["cases"][1]["witnesses"][0].update(contrast=0), check_row)
        reject("safe_family_loss", family[0], lambda unit: unit["profiles"][0][1].__setitem__(0, 1), check_safe)
        reject("counterexample_label", counter, lambda unit: unit.update(ordering_holds=True), check_counter)
        save(args.directory / "faults.json", faults)
        save(args.directory / "audit.json", dict(status="passed", **totals, fault_rejections=len(faults)))
        print(json.dumps(dict(status="passed", **totals, fault_rejections=len(faults))))
    except Exception:
        save(args.directory / "audit-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
