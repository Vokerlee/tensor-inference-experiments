"""Independent native-grid rounding/direct-product audit; H2 is falsifiable."""

import argparse
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback


PATHS = ("scripts/probe_sparse_binade_order.py", "scripts/audit_sparse_binade_order.py",
         ".github/workflows/sparse-binade-order.yml")
PAIRS = ((4, 3), (5, 3), (5, 4), (6, 4), (8, 4))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


@lru_cache(maxsize=8192)
def rounded(value, b, precision):
    if value == 0:
        return 0
    exponent = value.bit_length() - b
    require(exponent in (0, 1), "Source must be normal in a declared binade")
    step = 2 ** (b - precision + exponent)
    quotient, remainder = divmod(value, step)
    increment = 2 * remainder > step or (2 * remainder == step and quotient % 2 == 1)
    return (quotient + int(increment)) * step


def verify_tables(row, spec):
    b, p, q, depth, k = spec
    values = [0] + [coefficient * 2 ** exponent for exponent in range(depth + 1)
                    for coefficient in range(2 ** (b - 1), 2 ** b)]
    require([row[key] for key in ("source_bits", "fine_bits", "coarse_bits", "depth", "k")] == list(spec), "Parameter identity")
    require(row["source_units"] == values and row["source_unit_exponent"] == 1 - b, "Complete zero/nonzero source alphabet")
    require(row["hypothesis"] == ("H1" if q == p - 1 else "H2"), "Hypothesis identity")
    require(row["fine_units"] == [rounded(value, b, p) for value in values]
            and row["coarse_units"] == [rounded(value, b, q) for value in values], "Scalar precision/binade/tie tables")
    require(row["signature_columns"] == ["support_mask", "upper_binade_mask", "minimum", "argmin", "criterion", "actual"], "Signature schema")
    return values


def expected_receivers(k, t):
    if k == 2:
        return [("identity", [[1, 0], [0, 1]]), ("rank_one", [[1, 1]]),
                ("equality_pos", [[t, 1], [0, t]]), ("equality_neg", [[t, -1], [0, t]]),
                ("violated", [[t, 2], [0, t]]), ("orthogonal", [[1, 1], [1, -1]])]
    a = t + 1
    return [("identity", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]), ("rank_one", [[1, 1, 1]]),
            ("pair_plus_single", [[1, 1, 0], [0, 0, 1]]),
            ("chain", [[a, 1, 0], [0, a, 1], [0, 0, a]]),
            ("correlated", [[2, 2, 2], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            ("orthogonal", [[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]])]


def verify_names(cases, k, t):
    require([case["id"] for case in cases] == [name for name, _ in expected_receivers(k, t)], "Complete frozen receiver order")


def errors(receiver, source, reconstructed):
    return [sum(weight * (value - original) for weight, value, original in zip(row, reconstructed, source, strict=True))
            for row in receiver]


def direct(receiver, source, b, bits):
    reconstruction = [rounded(value, b, bits) for value in source]
    output = errors(receiver, source, reconstruction)
    return reconstruction, output, sum(value ** 2 for value in output)


def source_signature(source, b):
    support = upper = 0
    for i, value in enumerate(source):
        if value:
            support |= 2 ** i
            if value.bit_length() > b:
                upper |= 2 ** i
    return support, upper


def verify_case(case, spec, name):
    b, p, q, depth, k = spec
    h, t = 2 ** (b - p - 1), 2 ** (b - p - 1 + depth)
    receiver = dict(expected_receivers(k, t))[name]
    require(case["id"] == name and case["receiver"] == receiver, "Receiving matrix identity")
    columns = list(zip(*receiver, strict=True))
    matrix = [[sum(a * c for a, c in zip(left, right, strict=True)) for right in columns] for left in columns]
    require(case["gram"] == matrix, "Independently reconstructed Gram")
    values = [0] + [coefficient * 2 ** exponent for exponent in range(depth + 1)
                    for coefficient in range(2 ** (b - 1), 2 ** b)]
    minimum_by_count, argmin_by_count, by_signature = [None] * (k + 1), [None] * (k + 1), {}
    profile = []
    for source in product(values, repeat=k):
        contrast = direct(receiver, source, b, q)[2] - direct(receiver, source, b, p)[2]
        profile.append(contrast)
        signature = source_signature(source, b)
        count = sum(value != 0 for value in source)
        if minimum_by_count[count] is None or contrast < minimum_by_count[count]:
            minimum_by_count[count], argmin_by_count[count] = contrast, list(source)
        if signature not in by_signature or contrast < by_signature[signature][0]:
            by_signature[signature] = contrast, list(source)
    require(case["contrasts"] == profile, "Every direct-product contrast")
    require(case["minimum_by_count"] == minimum_by_count and case["argmin_by_count"] == argmin_by_count, "Complete count minima and argmins")
    signatures, mismatches = [], []
    for (support, upper), (minimum, source) in sorted(by_signature.items()):
        active = [i for i in range(k) if support & (2 ** i)]
        scales = [1 + int(bool(upper & (2 ** i))) for i in range(k)]
        label = all(scales[i] * matrix[i][i] - h * sum(scales[j] * abs(matrix[i][j]) for j in active if j != i) >= 0
                    for i in active)
        actual = minimum >= 0
        signatures.append([support, upper, minimum, source, label, actual])
        if label != actual:
            mismatches.append(dict(kind="fixed_signature", support=support, upper=upper, minimum=minimum,
                                   source=source, criterion=label, actual=actual))
    require(case["signature_minima"] == signatures, "Fixed support/binade minima and criteria")
    expected_signature_count = (3 if depth else 2) ** k
    require(len(signatures) == expected_signature_count, "All support/binade fibres")
    margins = []
    for limit in range(1, k + 1):
        margins.append([matrix[i][i] - t * sum(sorted([abs(matrix[i][j]) for j in range(k) if j != i], reverse=True)[:limit - 1])
                        for i in range(k)])
    labels = [True] + [all(value >= 0 for value in row) for row in margins]
    actual = [min(minimum_by_count[:limit + 1]) >= 0 for limit in range(k + 1)]
    require(case["margins"] == margins and case["global_labels"] == labels, "Sparse prefix and binade-penalty criteria")
    require(case["actual_by_limit"] == actual, "Actual complete sparse-domain labels")
    for limit, (label, truth) in enumerate(zip(labels, actual, strict=True)):
        if label != truth:
            count = min(range(limit + 1), key=lambda count: minimum_by_count[count])
            mismatches.append(dict(kind="at_most", limit=limit, minimum=minimum_by_count[count],
                                   source=argmin_by_count[count], criterion=label, actual=truth))
    expected_witnesses = []
    base = 2 ** (b - 1)
    for limit, row_margins in enumerate(margins, 1):
        for i, margin in enumerate(row_margins):
            if margin >= 0:
                continue
            chosen = sorted([j for j in range(k) if j != i], key=lambda j: (-abs(matrix[i][j]), j))[:limit - 1]
            source = [0] * k
            source[i] = base + h + 1
            for j in chosen:
                source[j] = (3 * base // 2 - h * ((matrix[i][j] > 0) - (matrix[i][j] < 0))) * 2 ** depth
            require(all(value in values for value in source) and sum(value != 0 for value in source) <= limit,
                    "Attainer must use the declared sparse source domain")
            fine, ef, lf = direct(receiver, source, b, p)
            coarse, ec, lc = direct(receiver, source, b, q)
            require(lc - lf == 4 * h * margin and lc < lf, "Attaining witness contrast")
            expected_witnesses.append(dict(limit=limit, row=i, margin=margin, source=source, fine=fine, coarse=coarse,
                                            fine_errors=ef, coarse_errors=ec, fine_loss=lf, coarse_loss=lc, contrast=lc - lf))
    require(case["witnesses"] == expected_witnesses, "Every failing sparse row's complete attainer")
    if q == p - 1:
        require(not mismatches, "H1 sparse/binade characterization falsified")
    return dict(contrasts=len(profile), signatures=len(signatures), witnesses=len(expected_witnesses), mismatches=mismatches)


def fault_records(selected):
    spec = (4, 3, 2, 1, 3)
    row = selected[spec]
    faults = []
    damaged = {key: deepcopy(value) for key, value in row.items() if key != "cases"}
    damaged["source_units"] = damaged["source_units"][1:]
    faults.append(("lost_zero", damaged, lambda value: verify_tables(value, spec)))
    rank_one = next(case for case in row["cases"] if case["id"] == "rank_one")
    damaged = deepcopy(rank_one)
    entry = next(entry for entry in damaged["signature_minima"] if entry[0:2] == [3, 1])
    require(entry[4] is False, "Mixed-binade fault fixture")
    entry[4] = True
    faults.append(("wrong_known_binades", damaged, lambda value: verify_case(value, spec, "rank_one")))
    chain = next(case for case in row["cases"] if case["id"] == "chain")
    damaged = deepcopy(chain)
    require(damaged["global_labels"][2] is True and damaged["global_labels"][3] is False, "Sparse prefix fault fixture")
    damaged["global_labels"][2] = False
    faults.append(("full_row_for_sparse_prefix", damaged, lambda value: verify_case(value, spec, "chain")))
    damaged = deepcopy(rank_one)
    damaged["margins"][1] = [value + 1 for value in damaged["margins"][1]]
    faults.append(("omitted_binade_penalty", damaged, lambda value: verify_case(value, spec, "rank_one")))
    gap_spec = (5, 4, 2, 1, 2)
    damaged = {key: deepcopy(value) for key, value in selected[gap_spec].items() if key != "cases"}
    damaged["coarse_units"] = [rounded(value, 5, 3) for value in damaged["source_units"]]
    faults.append(("wrong_coarse_precision", damaged, lambda value: verify_tables(value, gap_spec)))
    damaged = deepcopy(chain)
    damaged["contrasts"][0] += 1
    faults.append(("altered_profile", damaged, lambda value: verify_case(value, spec, "chain")))
    damaged = deepcopy(chain)
    damaged["witnesses"][0]["source"][0] += 1
    faults.append(("false_attainer", damaged, lambda value: verify_case(value, spec, "chain")))
    damaged = [{"id": case["id"]} for case in row["cases"][:-1]]
    faults.append(("missing_receiver", damaged, lambda value: verify_names(value, 3, 2)))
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
    totals = dict(rows=0, receivers=0, contrasts=0, signatures=0, witnesses=0, H1_mismatches=0, H2_mismatches=0)
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["schema"] == "sparse-binade-order-v1" and provenance["protocol_sha256"] == args.protocol_sha256, "Protocol binding")
        require(provenance["source_hashes"] == {path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS}, "All frozen source hashes")
        selected, mismatches = {}, []
        with (args.directory / "records.jsonl").open() as stream:
            for b, p in PAIRS:
                for q in sorted({p - 1, 2}):
                    for depth in (0, 1):
                        for k in ((2, 3) if b <= 5 else (2,)):
                            spec = b, p, q, depth, k
                            line = stream.readline()
                            require(bool(line), "Missing frozen parameter row")
                            row = json.loads(line)
                            verify_tables(row, spec)
                            verify_names(row["cases"], k, 2 ** (b - p - 1 + depth))
                            for case in row["cases"]:
                                result = verify_case(case, spec, case["id"])
                                for key in ("contrasts", "signatures", "witnesses"):
                                    totals[key] += result[key]
                                totals["receivers"] += 1
                                totals[row["hypothesis"] + "_mismatches"] += len(result["mismatches"])
                                mismatches += [dict(parameters=list(spec), receiver=case["id"], **entry) for entry in result["mismatches"]]
                            totals["rows"] += 1
                            if spec in ((4, 3, 2, 1, 3), (5, 4, 2, 1, 2)):
                                selected[spec] = row
            require(not stream.readline(), "Extra source row")
        require((totals["rows"], totals["receivers"], totals["contrasts"]) == (24, 144, 1852224), "Complete frozen corpus counts")
        faults = fault_records(selected)
        save(args.directory / "mismatches.json", mismatches)
        save(args.directory / "faults.json", faults)
        save(args.directory / "audit.json", dict(status="passed", **totals, fault_rejections=len(faults)))
        print(json.dumps(dict(status="passed", **totals, fault_rejections=len(faults))))
    except Exception:
        save(args.directory / "audit-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
