"""Independent direct-square phase checks and exhaustive receiving-product oracle."""

import argparse
from copy import deepcopy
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


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def scalar_states(h):
    return [[r, shift, r + 2 * h * shift] for r in range(-h, h + 1) for shift in range(-4, 5)
            if shift % 2 == 0 or r not in (-h, h)]


def verify_states(row):
    require(row["h"] in HS and row["states"] == scalar_states(row["h"]), "Complete parity-restricted phase states")


def signed_energy(h, left, right, sign):
    r, _, s = left
    u, _, v = right
    return (h - 1) * (s * s + v * v - r * r - u * u) + (s + sign * v) ** 2 - (r + sign * u) ** 2


def verify_phase(row, h):
    require(row["h"] == h, "Phase parameter order")
    verify_states(row)
    require(len(row["comparisons"]) == len(row["states"]) ** 2, "Complete phase Cartesian profile")
    for record, (left, right) in zip(row["comparisons"], product(row["states"], repeat=2), strict=True):
        r, _, s = left
        u, _, v = right
        positive, negative = signed_energy(h, left, right, 1), signed_energy(h, left, right, -1)
        expected = [s ** 2 - r ** 2, v ** 2 - u ** 2, (positive - negative) // 4, min(positive, negative)]
        require(record == expected, "Direct signed-square phase identity")
        require(record[0] >= 0 and record[1] >= 0 and record[3] >= 0, "Phase certificate violated")
    return len(row["comparisons"])


def verify_proof(row, expected=None):
    h, a, b = (row[key] for key in ("h", "a", "b"))
    if expected is not None:
        require((h, a, b) == expected, "Integer proof row identity")
    radius_a, radius_b = h - a % 2, h - b % 2
    energies = [signed_energy(h, [r, a, r + 2 * h * a], [u, b, u + 2 * h * b], 1)
                for r in range(-radius_a, radius_a + 1) for u in range(-radius_b, radius_b + 1)]
    minimum = min(energies)
    require(minimum % (4 * h) == 0 and row["H"] == minimum // (4 * h) >= 0, "Independent interval minimum for H")
    f = h * (a ** 2 + b ** 2) + 2 * a * b - abs(h * a + b) - abs(h * b + a)
    f2 = 2 * (a ** 2 + b ** 2) + 2 * a * b - abs(2 * a + b) - abs(2 * b + a)
    require(row["f"] == f and row["f2"] == f2 and row["parity_correction"] == row["H"] - h * f,
            "Retained proof terms")
    require(row["unit_exception"] is (a * a + b * b == 1), "Unit-exception identity")
    if h >= 2:
        require(f >= f2 + (h - 2) * (a * a + b * b - abs(a) - abs(b)), "Integer monotonicity bound")
        require(f2 >= 0 or row["unit_exception"], "All negative f2 cases must be the stated exceptions")


def rounded(value, b, bits, away=False):
    step = 2 ** (b - bits)
    quotient, remainder = divmod(value, step)
    increment = 2 * remainder > step or (2 * remainder == step and (away or quotient % 2))
    return (quotient + int(bool(increment))) * step


def adjacent(value, b, bits):
    step = 2 ** (b - bits)
    quotient, remainder = divmod(value, step)
    return [value] if remainder == 0 else [quotient * step, (quotient + 1) * step]


def verify_tables(row, spec):
    b, p, q, k = spec
    values = list(range(2 ** (b - 1), 2 ** b))
    require(row["parameters"] == list(spec) and row["source_units"] == values, "Complete choice source class")
    require(row["fine_units"] == [rounded(value, b, p) for value in values], "Fine nearest-even table")
    require(row["adjacent_units"] == [adjacent(value, b, q) for value in values], "Every adjacent coarse alternative")
    return values


def receivers(k, h):
    if k == 2:
        return [("identity", [[1, 0], [0, 1]]), ("rank_one", [[1, 1]]),
                ("equality_pos", [[h, 1], [0, h]]), ("equality_neg", [[h, -1], [0, h]]),
                ("violated", [[h, 2], [0, h]]), ("orthogonal", [[1, 1], [1, -1]])]
    a = h + 1
    return [("identity", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]), ("rank_one", [[1, 1, 1]]),
            ("pair_plus_single", [[1, 1, 0], [0, 0, 1]]), ("chain", [[a, 1, 0], [0, a, 1], [0, 0, a]]),
            ("correlated", [[2, 2, 2], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            ("orthogonal", [[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]])]


def direct(receiver, source, reconstructed):
    output = [sum(weight * value for weight, value in zip(row, reconstructed, strict=True))
              - sum(weight * value for weight, value in zip(row, source, strict=True)) for row in receiver]
    return output, sum(value ** 2 for value in output)


def verify_case(case, spec, name):
    b, p, q, k = spec
    h, base = 2 ** (b - p - 1), 2 ** (b - 1)
    receiver = dict(receivers(k, h))[name]
    require(case["id"] == name and case["receiver"] == receiver, "Receiving matrix identity")
    matrix = [[sum(row[i] * row[j] for row in receiver) for j in range(k)] for i in range(k)]
    margins = [matrix[i][i] - h * sum(abs(matrix[i][j]) for j in range(k) if j != i) for i in range(k)]
    require(case["gram"] == matrix and case["margins"] == margins, "Gram and sharp row margins")
    criterion = min(margins) >= 0
    require(case["criterion"] is criterion, "Universal coordinated-choice criterion")
    values = range(base, 2 * base)
    fine_losses, coarse_losses, minima, argmins = [], [], [], []
    for source in product(values, repeat=k):
        fine = [rounded(value, b, p) for value in source]
        fine_losses.append(direct(receiver, source, fine)[1])
        losses = [direct(receiver, source, codes)[1] for codes in product(*(adjacent(value, b, q) for value in source))]
        coarse_losses.extend(losses)
        minima.append(min(losses))
        argmins.append(losses.index(min(losses)))
    require(case["fine_losses"] == fine_losses and case["coarse_losses"] == coarse_losses, "Complete fine and joint coarse SSE profiles")
    require(case["minimum_coarse"] == minima and case["first_argmin"] == argmins, "Every exact joint oracle and first argmin")
    contrast = min(coarse - fine for coarse, fine in zip(minima, fine_losses, strict=True))
    require(case["minimum_contrast"] == contrast and criterion is (contrast >= 0), "Criterion versus every joint coarse choice")
    witnesses = []
    for i, margin in enumerate(margins):
        if margin >= 0:
            continue
        source = [3 * base // 2 - h * ((matrix[i][j] > 0) - (matrix[i][j] < 0)) for j in range(k)]
        source[i] = base + h + 1
        require(all(value in values for value in source), "Common attainer must be an actual source")
        fine = [rounded(value, b, p) for value in source]
        ef, lf = direct(receiver, source, fine)
        alternatives = []
        for bits in range(2, p):
            codes = [rounded(value, b, bits) for value in source]
            errors, loss = direct(receiver, source, codes)
            require(loss - lf == 4 * h * margin < 0, "Sharp common counterexample for every coarser precision")
            alternatives.append(dict(precision=bits, codes=codes, errors=errors, loss=loss))
        require(all(item["codes"] == alternatives[0]["codes"] for item in alternatives), "Same coarse reconstruction across the menu")
        witnesses.append(dict(row=i, source=source, fine=fine, fine_errors=ef, fine_loss=lf, all_nearest=alternatives))
    require(case["witnesses"] == witnesses, "Complete common-attainer records")
    return len(fine_losses), len(coarse_losses), len(witnesses)


def fraction(value):
    require(isinstance(value, list) and len(value) == 2 and all(type(item) is int for item in value) and value[1] > 0, "Rational encoding")
    result = Fraction(*value)
    require([result.numerator, result.denominator] == value, "Canonical rational")
    return result


def verify_control(row):
    require(row["within_contract"] is False, "Expected counterexample must remain outside its claimed contract")
    if row["id"].startswith("deleted_parity/"):
        h = int(row["id"].split("/")[1])
        require(h in HS and row["h"] == h and row["fine_residuals"] == [-h, h]
                and row["coarse_residuals"] == [h, h] and row["k"] == [1, 0], "Deleted-parity counterexample identity")
        left, right = [-h, 1, h], [h, 0, h]
        require(row["gap"] == min(signed_energy(h, left, right, 1), signed_energy(h, left, right, -1)) < 0
                and row["violated"] == "odd_k_endpoint", "Deleted parity must actually break the inequality")
        return
    source, fine, coarse, weights = ([fraction(value) for value in row[key]] for key in ("source", "fine", "coarse", "weights"))
    reference = sum(a * b for a, b in zip(source, weights, strict=True))
    yf, yc = (sum(a * b for a, b in zip(codes, weights, strict=True)) for codes in (fine, coarse))
    for key, value in (("reference", reference), ("fine_output", yf), ("coarse_output", yc),
                       ("fine_loss", (yf - reference) ** 2), ("coarse_loss", (yc - reference) ** 2)):
        require(fraction(row[key]) == value, "Exact receiving counterexample outputs and SSE")
    require((yc - reference) ** 2 < (yf - reference) ** 2, "Expected broader guarantee must actually fail")
    if row["id"] == "half_away_tie":
        require(source == [Fraction(9, 8), Fraction(11, 8)] and weights == [1, 1], "Tie counterexample identity")
        require(fine == [Fraction(rounded(int(value * 8), 4, 3, away=True), 8) for value in source]
                and coarse == [Fraction(rounded(int(value * 8), 4, 2), 8) for value in source], "Actual half-away and coarse rules")
        require(row["violated"] == "fine_not_nearest_even", "Fine tie premise")
    elif row["id"] == "whole_floating_book":
        require(source == [Fraction(9, 8)] * 2 and fine == [1, 1] and coarse == [Fraction(1, 4), 2]
                and weights == [1, 1], "Whole floating-book identity")
        require((coarse[0] / Fraction(1, 2)).denominator != 1 and row["violated"] == "outside_local_coarse_lattice", "Local coarse lattice premise")
    else:
        require(row["id"] == "inactive_correction" and source == [Fraction(9, 8), 0]
                and fine == [1, 0] and coarse == [1, Fraction(1, 2)] and weights == [1, Fraction(1, 4)], "Inactive-coordinate identity")
        require(row["violated"] == "nonzero_on_inactive_coordinate", "Forced zero premise")


def faults(phase, proof, choices, controls):
    spec = (4, 3, 2, 2)
    records = []
    unit = {key: deepcopy(value) for key, value in choices.items() if key != "cases"}
    unit["fine_units"][1] = 10
    records.append(("fine_tie", unit, lambda value: verify_tables(value, spec)))
    unit = dict(h=1, states=deepcopy(phase["states"]) + [[-1, 1, 1]])
    records.append(("parity_membership", unit, verify_states))
    unit = deepcopy(phase)
    unit["comparisons"][0][3] += 1
    records.append(("phase_gap", unit, lambda value: verify_phase(value, 1)))
    unit = deepcopy(proof)
    unit["H"] += 1
    records.append(("H_identity", unit, verify_proof))
    unit = {key: deepcopy(value) for key, value in choices.items() if key != "cases"}
    unit["adjacent_units"][1] = unit["adjacent_units"][1][:1]
    records.append(("missing_coarse_choice", unit, lambda value: verify_tables(value, spec)))
    unit = deepcopy(choices["cases"][0])
    unit["coarse_losses"][0] += 1
    records.append(("joint_oracle", unit, lambda value: verify_case(value, spec, "identity")))
    unit = deepcopy(next(case for case in choices["cases"] if case["id"] == "violated"))
    unit["witnesses"][0]["source"][0] += 1
    records.append(("common_attainer", unit, lambda value: verify_case(value, spec, "violated")))
    unit = deepcopy(next(row for row in controls if row["id"] == "whole_floating_book"))
    unit["within_contract"] = True
    records.append(("counterexample_mislabel", unit, verify_control))
    result = []
    for name, record, verifier in records:
        rejection = None
        try:
            verifier(record)
        except ValueError as error:
            rejection = str(error)
        require(rejection is not None, "Undetected corruption: " + name)
        result.append(dict(kind=name, damaged_unit=record, rejection=rejection))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    totals = dict(phase_pairs=0, proof_rows=0, rows=0, receivers=0, sources=0, choices=0, witnesses=0)
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["schema"] == "coarse-choice-parity-v1" and provenance["protocol_sha256"] == args.protocol_sha256, "Protocol binding")
        require(provenance["source_hashes"] == {path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS}, "All frozen source files")
        require(provenance["phase_columns"] == ["left_square_change", "right_square_change", "cross_change", "gap"], "Phase field schema")
        phase = None
        with (args.directory / "phase.jsonl").open() as stream:
            for h in HS:
                row = json.loads(stream.readline())
                totals["phase_pairs"] += verify_phase(row, h)
                if h == 1:
                    phase = row
            require(not stream.readline(), "Extra phase row")
        proof = None
        with (args.directory / "proof.jsonl").open() as stream:
            for expected in product(HS, range(-4, 5), range(-4, 5)):
                row = json.loads(stream.readline())
                verify_proof(row, expected)
                totals["proof_rows"] += 1
                if proof is None:
                    proof = row
            require(not stream.readline(), "Extra proof row")
        choices = None
        with (args.directory / "choices.jsonl").open() as stream:
            for b, p, q in TRIPLES:
                for k in ((2, 3) if b <= 5 else (2,)):
                    spec = b, p, q, k
                    row = json.loads(stream.readline())
                    verify_tables(row, spec)
                    expected = receivers(k, 2 ** (b - p - 1))
                    require([case["id"] for case in row["cases"]] == [name for name, _ in expected], "Complete receiver family")
                    for case, (name, _) in zip(row["cases"], expected, strict=True):
                        ns, nc, nw = verify_case(case, spec, name)
                        totals["sources"] += ns
                        totals["choices"] += nc
                        totals["witnesses"] += nw
                        totals["receivers"] += 1
                    totals["rows"] += 1
                    if spec == (4, 3, 2, 2):
                        choices = row
            require(not stream.readline(), "Extra choice row")
        require((totals["phase_pairs"], totals["proof_rows"], totals["rows"], totals["receivers"], totals["sources"], totals["choices"])
                == (114630, 486, 11, 66, 362880, 1521336), "Frozen complete corpus counts")
        controls = json.loads((args.directory / "counterexamples.json").read_text())
        require([row["id"] for row in controls] == [f"deleted_parity/{h}" for h in HS]
                + ["half_away_tie", "whole_floating_book", "inactive_correction"], "All expected contract-boundary counterexamples")
        for row in controls:
            verify_control(row)
        damaged = faults(phase, proof, choices, controls)
        save(args.directory / "faults.json", damaged)
        save(args.directory / "audit.json", dict(status="passed", **totals, counterexamples=len(controls), fault_rejections=len(damaged)))
        print(json.dumps(dict(status="passed", **totals, counterexamples=len(controls), fault_rejections=len(damaged))))
    except Exception:
        save(args.directory / "audit-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
