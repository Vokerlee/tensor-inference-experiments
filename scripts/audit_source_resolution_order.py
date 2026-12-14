"""Independent integer-rounding and direct-product precision-order audit."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback


PATHS = ("scripts/probe_source_resolution_order.py", "scripts/audit_source_resolution_order.py",
         ".github/workflows/source-resolution-order.yml")
NAMES = ("identity", "null_column", "rank_one", "equality_pos", "equality_neg", "violated", "orthogonal", "zero")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n")


def rounded(value, b, p):
    step = 2 ** (b - p)
    quotient, remainder = divmod(value, step)
    if remainder * 2 > step or (remainder * 2 == step and quotient % 2):
        quotient += 1
    return quotient * step


def verify_tables(row, b, p):
    source = list(range(2 ** (b - 1), 2 ** b))
    h = 2 ** (b - p - 1)
    require((row["source_bits"], row["fine_bits"], row["h"], row["source_unit_exponent"]) == (b, p, h, 1 - b),
            "Parameter identity or h")
    require(row["source_units"] == source, "Complete source alphabet")
    fine, coarse = [rounded(value, b, p) for value in source], [rounded(value, b, p - 1) for value in source]
    require(row["fine_units"] == fine and row["coarse_units"] == coarse, "Complete scalar nearest-even tables")
    alphabet = {(a - x, c - x) for x, a, c in zip(source, fine, coarse, strict=True)}
    theoretical = {(t, t) for t in range(-h, h + 1)}
    theoretical.update((-t, 2 * h - t) for t in range(h))
    theoretical.update((t, t - 2 * h) for t in range(h))
    require(alphabet == theoretical and len(alphabet) == 4 * h + 1, "Sharp scalar pair alphabet")
    require(row["pair_alphabet"] == [list(pair) for pair in sorted(alphabet)], "Retained scalar pair alphabet")
    return source, h


def receiver_for(name, h):
    choices = (
        [[1, 0], [0, 1]], [[1, 0], [0, 0]], [[1, 1], [0, 0]],
        [[h, 1], [0, h]], [[h, -1], [0, h]], [[h, 2], [0, h]],
        [[1, 1], [1, -1]], [[0, 0], [0, 0]],
    )
    return choices[NAMES.index(name)]


def direct_loss(receiver, source, b, p):
    residual = [rounded(value, b, p) - value for value in source]
    output = [sum(weight * value for weight, value in zip(row, residual, strict=True)) for row in receiver]
    return sum(value ** 2 for value in output)


def verify_case(case, b, p, name):
    h = 2 ** (b - p - 1)
    receiver = receiver_for(name, h)
    require(case["id"] == name and case["receiver"] == receiver, "Receiver identity")
    g00 = sum(row[0] ** 2 for row in receiver)
    g11 = sum(row[1] ** 2 for row in receiver)
    cross = sum(row[0] * row[1] for row in receiver)
    margins = [g00 - h * abs(cross), g11 - h * abs(cross)]
    require(case["gram"] == [[g00, cross], [cross, g11]] and case["margins"] == margins,
            "Gram and sharp h-dependent margins")
    criterion = min(margins) >= 0
    require(case["criterion"] is criterion, "Universal criterion label")
    sources = range(2 ** (b - 1), 2 ** b)
    profile = [direct_loss(receiver, source, b, p - 1) - direct_loss(receiver, source, b, p)
               for source in product(sources, repeat=2)]
    require(case["contrasts"] == profile and case["minimum"] == min(profile), "Complete direct-product contrast profile")
    require(criterion is (min(profile) >= 0), "Criterion must agree with all attainable sources")
    first = next((dict(source=list(source), contrast=value)
                  for source, value in zip(product(sources, repeat=2), profile, strict=True) if value < 0), None)
    require(case["first_negative"] == first, "First negative source")
    expected_witnesses = []
    base, step = 2 ** (b - 1), 2 ** (b - p)
    for row, margin in enumerate(margins):
        if margin >= 0:
            continue
        source = [3 * base // 2 + h * ((cross > 0) - (cross < 0))] * 2
        source[row] = base + 3 * step + h - 1
        require(all(value in sources for value in source), "Witness must use actual source values")
        fine, coarse = ([rounded(value, b, bits) for value in source] for bits in (p, p - 1))
        ef, ec = (direct_loss(receiver, source, b, bits) for bits in (p, p - 1))
        require(ec - ef == 4 * h * margin and ec < ef, "Sharp constructive witness identity")
        expected_witnesses.append(dict(row=row, source=source, fine=fine, coarse=coarse,
                                       fine_loss=ef, coarse_loss=ec, contrast=ec - ef))
    require(case["witnesses"] == expected_witnesses, "Every failing row's complete sharp witness")
    return len(profile), len(expected_witnesses)


def verify_rank(fixture, b, p):
    h = 2 ** (b - p - 1)
    base, step = 2 ** (b - 1), 2 ** (b - p)
    source = [3 * base // 2] * 256
    source[0], source[1] = base + 3 * step + h - 1, 3 * base // 2 + h
    require(fixture["receiver"] == "disjoint_pair_sums_128x256" and fixture["source"] == source, "Rank fixture identity")
    fine, coarse = ([rounded(value, b, bits) for value in source] for bits in (p, p - 1))
    outputs = []
    for reconstructed in (fine, coarse):
        outputs.append([sum(reconstructed[index:index + 2]) - sum(source[index:index + 2]) for index in range(0, 256, 2)])
    ef, ec = (sum(value ** 2 for value in output) for output in outputs)
    require(fixture["fine"] == fine and fixture["coarse"] == coarse
            and fixture["fine_errors"] == outputs[0] and fixture["coarse_errors"] == outputs[1]
            and fixture["fine_loss"] == ef and fixture["coarse_loss"] == ec, "Complete 128-output rank fixture")
    require(fixture["criterion"] is (h == 1) and fixture["rank_obstruction_applies"] is (h > 1), "Rank obstruction excludes h=1")
    require(ec - ef == 4 * h * (1 - h), "Rank fixture sharp contrast")
    require((ec < ef) is (h > 1), "Rank exception or genuine reversal")


def verify_names(cases):
    require([case["id"] for case in cases] == list(NAMES), "All eight receivers in frozen order")


def fault_records(selected):
    b, p = 8, 4
    full = selected[(b, p)]
    faults = []
    damaged = {key: deepcopy(value) for key, value in full.items() if key not in ("cases", "rank_fixture")}
    damaged["fine_units"][8] += 1
    faults.append(("wrong_tie", damaged, lambda value: verify_tables(value, b, p)))
    equality = next(case for case in full["cases"] if case["id"] == "equality_pos")
    damaged = deepcopy(equality)
    damaged["margins"][0] += 1
    faults.append(("wrong_h_margin", damaged, lambda value: verify_case(value, b, p, "equality_pos")))
    damaged = deepcopy(equality)
    damaged["contrasts"][0] += 1
    faults.append(("wrong_profile", damaged, lambda value: verify_case(value, b, p, "equality_pos")))
    violated = next(case for case in full["cases"] if case["id"] == "violated")
    damaged = deepcopy(violated)
    damaged["witnesses"][0]["source"][0] += 1
    faults.append(("false_witness", damaged, lambda value: verify_case(value, b, p, "violated")))
    damaged = deepcopy(selected[(8, 7)]["rank_fixture"])
    damaged["rank_obstruction_applies"] = True
    faults.append(("false_rank_obstruction", damaged, lambda value: verify_rank(value, 8, 7)))
    damaged = [{"id": case["id"]} for case in full["cases"][:-1]]
    faults.append(("missing_receiver", damaged, verify_names))
    result = []
    for name, record, verifier in faults:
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
    totals = dict(parameter_pairs=0, receivers=0, contrasts=0, failing_row_witnesses=0, rank_exceptions=0)
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["schema"] == "source-resolution-order-v1" and provenance["protocol_sha256"] == args.protocol_sha256, "Protocol binding")
        require(provenance["source_hashes"] == {path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS}, "All three frozen sources")
        selected = {}
        with (args.directory / "records.jsonl").open() as stream:
            for b in range(4, 9):
                for p in range(3, b):
                    line = stream.readline()
                    require(bool(line), "Missing parameter row")
                    row = json.loads(line)
                    verify_tables(row, b, p)
                    verify_names(row["cases"])
                    for case, name in zip(row["cases"], NAMES, strict=True):
                        contrasts, witnesses = verify_case(case, b, p, name)
                        totals["receivers"] += 1
                        totals["contrasts"] += contrasts
                        totals["failing_row_witnesses"] += witnesses
                    verify_rank(row["rank_fixture"], b, p)
                    totals["rank_exceptions"] += b == p + 1
                    totals["parameter_pairs"] += 1
                    if (b, p) in ((8, 4), (8, 7)):
                        selected[(b, p)] = row
            require(not stream.readline(), "Extra parameter row")
        require(totals["parameter_pairs"] == 15 and totals["receivers"] == 120 and totals["contrasts"] == 815616,
                "Frozen complete corpus counts")
        faults = fault_records(selected)
        save(args.directory / "faults.json", faults)
        save(args.directory / "audit.json", dict(status="passed", **totals, fault_rejections=len(faults)))
        print(json.dumps(dict(status="passed", **totals, fault_rejections=len(faults))))
    except Exception:
        save(args.directory / "audit-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
