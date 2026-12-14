"""Independent integer audit of finite directed-precision contrasts and carriers."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback


PATHS = ("scripts/probe_directed_precision_order.py", "scripts/audit_directed_precision_order.py",
         ".github/workflows/directed-precision-order.yml")
TWO = [[[0, 0], [0, 0]], [[1, 0], [0, 1]], [[1, 1], [1, -1]], [[1, 1], [0, 1]],
       [[1, -1], [0, 0]], [[1, -2], [0, 0]], [[1, 0], [0, 2]], [[1, -1], [0, 1]]]
THREE = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, -1, 0], [0, 1, -1], [0, 0, 1]],
         [[1, -1, 1], [0, 1, 1], [0, 0, 1]], [[1, -1, 0], [0, 1, -1], [1, 0, 1]]]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n")


def expected_specs():
    for b in range(3, 8):
        for p in range(3, b):
            a = 1 << (b - p)
            matrices = TWO + [[[2 * a - 2 + offset, -a], [0, 2 * a - 2]] for offset in (-1, 0, 1)]
            for q in range(2, p):
                for base, matrix in enumerate(matrices):
                    yield b, p, q, "positive2", base, 0, matrix
    for b in range(3, 6):
        for p in range(3, b):
            for q in range(2, p):
                for base, matrix in enumerate(THREE):
                    for mask in range(8):
                        signed = [[-value if (mask >> j) % 2 else value for j, value in enumerate(row)] for row in matrix]
                        yield b, p, q, "signed3", base, mask, signed


def gram(matrix):
    columns = list(zip(*matrix, strict=True))
    return [[sum(a * b for a, b in zip(left, right, strict=True)) for right in columns] for left in columns]


def quadratic(g, vector):
    return sum(vector[i] * g[i][j] * vector[j] for i in range(len(vector)) for j in range(len(vector)))


def contrast(g, source, b, p, q):
    fine = [divmod(value, 2 ** (b - p))[1] for value in source]
    coarse = [divmod(value, 2 ** (b - q))[1] for value in source]
    return quadratic(g, coarse) - quadratic(g, fine)


def check_small(row):
    b, p, q, width = (row[key] for key in ("b", "p", "q", "K"))
    require(3 <= b <= 7 and 2 <= q < p < b and width in (2, 3), "finite parameter/coarser-gap domain")
    require(len(row["matrix"]) == width and all(len(line) == width for line in row["matrix"]), "receiver dimensions")
    g = gram(row["matrix"])
    require(row["gram"] == g, "independent Gram entries")
    negative = [sum(abs(g[i][j]) for j in range(width) if i != j and g[i][j] < 0) for i in range(width)]
    a, base = 2 ** (b - p), 2 ** (b - 1)
    margins = [a * g[i][i] - (2 * a - 2) * negative[i] for i in range(width)]
    require(row["negative_sums"] == negative and row["margins"] == margins, "negative correlation sums and margins")
    predicted = all(value >= 0 for value in margins)
    require(row["criterion"] == predicted, "boundary prediction")
    require(len(row["contrasts"]) == base ** width, "complete Cartesian contrasts")
    minimum, first, count = None, None, 0
    for index, source in enumerate(product(range(base, base * 2), repeat=width)):
        expected = contrast(g, source, b, p, q)
        require(row["contrasts"][index] == expected, "direct products versus independent quadratic contrast")
        minimum = expected if minimum is None else min(minimum, expected)
        if first is None and expected < 0:
            first = index
        count += 1
    require(row["minimum"] == minimum and row["counterexample_index"] == first, "minimum and first counterexample")
    require(predicted == (minimum >= 0), "sharp criterion versus ALL finite inputs")
    failed = [i for i, margin in enumerate(margins) if margin < 0]
    require([item["row"] for item in row["attainers"]] == failed, "all failed rows have attainers")
    attainer_queries = 0
    for item in row["attainers"]:
        i = item["row"]
        source = [base + (a if j == i else a - 1 if g[i][j] < 0 else 0) for j in range(width)]
        require(item["source_units"] == source and all(base <= value < 2 * base for value in source), "attaining source")
        expected = [dict(q=coarser, contrast=contrast(g, source, b, p, coarser)) for coarser in range(2, p)]
        require(item["coarser"] == expected and all(value["contrast"] < 0 for value in expected), "SAME source defeats every coarser precision")
        attainer_queries += len(expected)
    return dict(contrasts=count, failed_row_attainers=len(failed), attainer_queries=attainer_queries)


def check_sign_group(rows):
    require(len(rows) == 8 and [row["signs"] for row in rows] == list(range(8)), "complete eight-sign family")
    first = rows[0]
    require(all((row["b"], row["p"], row["q"], row["base"]) == (first["b"], first["p"], first["q"], first["base"]) for row in rows), "fixed sign-group context")
    g, p, b = gram(first["matrix"]), first["p"], first["b"]
    a = 2 ** (b - p)
    margins = [a * g[i][i] - 2 * (a - 1) * sum(abs(value) for j, value in enumerate(line) if i != j) for i, line in enumerate(g)]
    require(all(row["minimum"] >= 0 for row in rows) == all(value >= 0 for value in margins), "all signs versus absolute-row criterion")
    return dict(b=b, p=p, q=first["q"], base=first["base"], absolute_margins=margins,
                all_signs_ordered=all(value >= 0 for value in margins))


def check_pair(row):
    b, p, q = (row[key] for key in ("b", "p", "q"))
    a, limit = 2 ** (b - p), 2 ** (p - q)
    require(row["A"] == a and row["shifts"] == limit, "integer-pair parameters")
    require(len(row["gaps"]) == a * a * limit * limit, "complete integer pairs")

    def objective(left, right):
        return (2 * a - 2) * left * left - 2 * a * left * right + (2 * a - 2) * right * right

    for index, (u, v, s, t) in enumerate(product(range(a), range(a), range(limit), range(limit))):
        expected = objective(u + a * s, v + a * t) - objective(u, v)
        require(row["gaps"][index] == expected and expected >= 0, "direct quadratic integer-pair gap")
    return len(row["gaps"])


def decode16(word, bits):
    require(type(word) is int and 0 <= word < 65536, "BF16 word")
    exponent = (word >> 7) & 255
    require(0 < exponent < 255, "normal nonzero BF16")
    integer = 128 + (word & 127)
    shift = exponent - 134 + bits
    if shift >= 0:
        integer *= 2 ** shift
    else:
        require(integer % (2 ** -shift) == 0, "dyadic source grid")
        integer //= 2 ** -shift
    return -integer if word >> 15 else integer


def ieee32(integer, bits):
    if integer == 0:
        return 0
    value = abs(integer)
    trailing = (value & -value).bit_length() - 1
    significand = value >> trailing
    width = significand.bit_length()
    exponent = value.bit_length() - 1 - bits
    require(width <= 24 and -126 <= exponent <= 127, "exact normal FP32 encoding")
    return ((integer < 0) << 31) | ((exponent + 127) << 23) | ((significand << (24 - width)) - 2 ** 23)


def dense(matrix, source):
    outputs, bounds = [], []
    for row in matrix:
        products = [coefficient * value for coefficient, value in zip(row, source, strict=True)]
        total, bound = sum(products), sum(map(abs, products))
        require(bound < 2 ** 24, "sufficient any-order normal FP32 certificate")
        outputs.append(total)
        bounds.append(bound)
    words = [ieee32(value, 23) for value in outputs]
    return outputs, dict(forward32=words, reverse32=words), bounds


def check_near(value):
    require(value["N"] == value["K"] == 128, "128-wide BF16 geometry")
    require([value[key] for key in ("weight_unit_bits", "source_unit_bits", "product_unit_bits", "source_sse_unit_bits", "receiving_sse_unit_bits")] == [16, 7, 23, 14, 46], "declared dyadic units")
    require(len(value["matrix16"]) == 128 and all(len(row) == 128 for row in value["matrix16"]), "complete dense matrix")
    matrix = [[decode16(word, 16) for word in row] for row in value["matrix16"]]
    expected = [[65536 if i == j else -256 if i * j == 0 else 1 for j in range(128)] for i in range(128)]
    require(matrix == expected, "fixed dense near-isometry matrix")
    require(12 * 12 > 127 and 20 * (12 * 256 + 126) < 65536, "strict rational spectral perturbation bound")
    require(value["perturbation_upper"] == [1599, 32768] and value["condition_upper"] == [21, 19], "conditioning metadata")
    g = gram(matrix)
    decisions = []
    for p in range(3, 8):
        a = 2 ** (8 - p)
        margins = [a * g[i][i] - 2 * (a - 1) * sum(-item for j, item in enumerate(row) if i != j and item < 0) for i, row in enumerate(g)]
        require(all(item >= 0 for item in margins) == (p == 7), "near-isometry predicted precision boundary")
        decisions.append(dict(p=p, margins=margins))
    require(value["universal_floor_margins"] == decisions, "large Gram margins")
    require([case["p"] for case in value["cases"]] == [3, 4, 5, 6], "all near-isometry witnesses")
    profiles, pairs, certificates = 0, 0, []
    for case in value["cases"]:
        p, a = case["p"], 2 ** (8 - case["p"])
        source = [decode16(word, 7) for word in case["source16"]]
        require(source == [128 + a] + [127 + a] * 127, "explicit positive BF16 attaining source")
        reference, words, bounds = dense(matrix, source)
        require(case["reference"] == words and case["reference_absolute_product_units"] == bounds, "full reference trace and certificates")
        require(case["reference_norm_units"] == sum(item * item for item in reference) > 0, "nonzero reference norm")
        require([profile["precision"] for profile in case["profiles"]] == list(range(2, p + 1)), "every coarse and fine precision")
        checked = []
        for profile in case["profiles"]:
            precision = profile["precision"]
            step = 2 ** (8 - precision)
            quantized = [value - value % step for value in source]
            require([decode16(word, 7) for word in profile["quantized16"]] == quantized, "BF16 reconstructed words")
            outputs, words, bounds = dense(matrix, quantized)
            require(profile["outputs"] == words, "full forward/reverse FP32 trace")
            require(profile["absolute_product_units"] == bounds, "complete any-order accumulation certificate")
            source_sse = sum((left - right) ** 2 for left, right in zip(quantized, source, strict=True))
            receiving_sse = sum((left - right) ** 2 for left, right in zip(outputs, reference, strict=True))
            require(profile["source_sse_units"] == source_sse and profile["receiving_sse_units"] == receiving_sse, "source and receiving losses")
            checked.append((precision, source_sse, receiving_sse))
            profiles += 1
        fine = checked[-1]
        require(all(coarse[1] > fine[1] and coarse[2] < fine[2] for coarse in checked[:-1]), "SAME source reverses every coarser receiving comparison")
        pairs += len(checked) - 1
        certificates.append(dict(p=p, reference_bounds=case["reference_absolute_product_units"],
                                 profile_bounds=[dict(precision=item["precision"], bounds=item["absolute_product_units"]) for item in case["profiles"]]))
    return dict(near_cases=4, near_profiles=profiles, near_pairs=pairs, near_dot_products=128 * (profiles + 4)), certificates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    totals = dict(small_rows=0, contrasts=0, failed_row_attainers=0, attainer_queries=0,
                  sign_groups=0, pair_rows=0, pair_cases=0, near_cases=0, near_profiles=0, near_pairs=0, near_dot_products=0)
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["protocol_sha256"] == args.protocol_sha256, "protocol hash")
        require(provenance["source_hashes"] == {path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS}, "three-source hashes")
        rows = [json.loads(line) for line in (args.directory / "small.jsonl").read_text().splitlines()]
        specs = list(expected_specs())
        require(len(rows) == len(specs), "full small-configuration coverage")
        groups = {}
        for identifier, (row, spec) in enumerate(zip(rows, specs, strict=True)):
            require(row["id"] == identifier and tuple(row[key] for key in ("b", "p", "q", "family", "base", "signs", "matrix")) == spec, "fixed ordered corpus")
            counts = check_small(row)
            for key, count in counts.items():
                totals[key] += count
            totals["small_rows"] += 1
            if row["family"] == "signed3":
                groups.setdefault(tuple(row[key] for key in ("b", "p", "q", "base")), []).append(row)
        save(args.directory / "sign-certificates.json", [check_sign_group(group) for group in groups.values()])
        totals["sign_groups"] = len(groups)
        pairs = [json.loads(line) for line in (args.directory / "pairs.jsonl").read_text().splitlines()]
        require([(row["b"], row["p"], row["q"]) for row in pairs] == [(b, p, q) for b in range(3, 9) for p in range(3, b) for q in range(2, p)], "full pair-lemma coverage")
        for row in pairs:
            totals["pair_cases"] += check_pair(row)
            totals["pair_rows"] += 1
        near = json.loads((args.directory / "near-isometry.json").read_text())
        counts, certificates = check_near(near)
        totals.update(counts)
        save(args.directory / "near-certificates.json", certificates)
        producer_keys = ("small_rows", "contrasts", "pair_rows", "pair_cases", "near_cases", "near_profiles")
        require(json.loads((args.directory / "producer.json").read_text()) == dict(status="recorded", **{key: totals[key] for key in producer_keys}), "producer summary")
        faults = []

        def reject(name, unit, mutate, check):
            damaged = deepcopy(unit)
            mutate(damaged)
            try:
                check(damaged)
            except ValueError as error:
                faults.append(dict(id=name, unit=damaged, rejected=True, message=str(error)))
                return
            raise ValueError("accepted damaged unit: " + name)

        failed = next(row for row in rows if row["attainers"])
        boundary = next(row for row in rows if row["family"] == "positive2" and row["base"] == 9)
        reject("missing_cartesian_case", rows[0], lambda unit: unit["contrasts"].pop(), check_small)
        reject("wrong_coarse_gap", rows[0], lambda unit: unit.update(q=unit["p"]), check_small)
        reject("gram_entry", failed, lambda unit: unit["gram"][0].__setitem__(0, unit["gram"][0][0] + 1), check_small)
        reject("boundary_prediction", boundary, lambda unit: unit.update(criterion=not unit["criterion"]), check_small)
        reject("attaining_source", failed, lambda unit: unit["attainers"][0].__setitem__("source_units", [2 ** (unit["b"] - 1)] * unit["K"]), check_small)
        reject("missing_sign", next(iter(groups.values())), lambda unit: unit.pop(), check_sign_group)
        reject("large_matrix_word", near, lambda unit: unit["matrix16"][0].__setitem__(1, 16256), check_near)
        reject("large_output_word", near, lambda unit: unit["cases"][0]["profiles"][0]["outputs"]["forward32"].__setitem__(0, 1), check_near)
        reject("exactness_certificate", near, lambda unit: unit["cases"][0]["profiles"][0]["absolute_product_units"].__setitem__(0, 1), check_near)
        save(args.directory / "faults.json", faults)
        save(args.directory / "audit.json", dict(status="passed", **totals, fault_rejections=len(faults)))
        print(json.dumps(dict(status="passed", **totals, fault_rejections=len(faults))))
    except Exception:
        save(args.directory / "audit-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
