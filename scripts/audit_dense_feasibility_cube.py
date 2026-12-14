"""Independent integer dense products, modular rank and exact IEEE-word audit."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import traceback


PATHS = ("scripts/probe_dense_feasibility_cube.py", "scripts/audit_dense_feasibility_cube.py",
         ".github/workflows/dense-feasibility-cube.yml")
SPECS = (("row_diagonal", (2, 3, 4, 5, 6, 7)), ("spd", (2, 3, 4, 5, 6, 7)), ("spd", (3, 5, 7)))
N, SCALE, PRIME = 128, 32768, 1000000007
PRODUCT_BITS = 22


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ratio(numerator, denominator):
    divisor = gcd(numerator, denominator)
    return [numerator // divisor, denominator // divisor]


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def word32(integer, denominator_bits):
    if integer == 0:
        return 0
    magnitude = abs(integer)
    trailing = (magnitude & -magnitude).bit_length() - 1
    significand = magnitude >> trailing
    width = significand.bit_length()
    require(width <= 24, "exact binary32 significand")
    exponent = magnitude.bit_length() - 1 - denominator_bits
    require(-126 <= exponent <= 127, "normal binary32 range")
    return (int(integer < 0) << 31) | ((exponent + 127) << 23) | ((significand << (24 - width)) - (1 << 23))


def word16(integer, denominator_bits):
    word = word32(integer, denominator_bits)
    require(word & 65535 == 0, "exact BF16 carrier")
    return word >> 16


def units(word, denominator_bits):
    require(type(word) is int and 0 <= word < 65536, "BF16 word domain")
    if word & 32767 == 0:
        return 0
    exponent = (word >> 7) & 255
    require(0 < exponent < 255, "normal finite BF16 word")
    significand = 128 + (word & 127)
    shift = exponent - 127 - 7 + denominator_bits
    if shift < 0:
        require(significand % (1 << -shift) == 0, "integer-unit decoding")
        significand //= 1 << -shift
    else:
        significand <<= shift
    return -significand if word >> 15 else significand


def modular_rank(matrix):
    work = [[value % PRIME for value in row] for row in matrix]
    rank, determinant, swaps, pivots = 0, 1, [], []
    for column in range(N):
        pivot = next((i for i in range(rank, N) if work[i][column]), None)
        if pivot is None:
            continue
        if pivot != rank:
            work[rank], work[pivot] = work[pivot], work[rank]
            determinant = -determinant % PRIME
            swaps.append([rank, pivot])
        value = work[rank][column]
        pivots.append([column, pivot, value])
        determinant = determinant * value % PRIME
        inverse = pow(value, PRIME - 2, PRIME)
        work[rank] = [(item * inverse) % PRIME for item in work[rank]]
        for i in range(rank + 1, N):
            multiplier = work[i][column]
            if multiplier:
                for j in range(column, N):
                    work[i][j] = (work[i][j] - multiplier * work[rank][j]) % PRIME
        rank += 1
    return dict(prime=PRIME, rank=rank, determinant=determinant if rank == N else 0, pivots=pivots, swaps=swaps)


def quantize(integer, precision, rule):
    if precision >= 8:
        return integer
    step = 1 << (8 - precision)
    quotient, remainder = divmod(integer, step)
    if rule == "rne" and (2 * remainder > step or (2 * remainder == step and quotient % 2)):
        quotient += 1
    return quotient * step


def dense_product(matrix, source):
    outputs, certificates = [], []
    for row in matrix:
        products = [coefficient * value for coefficient, value in zip(row, source, strict=True)]
        total, absolute, common = sum(products), sum(abs(value) for value in products), 0
        for value in products:
            common = gcd(common, value)
        require(common > 0, "nonempty exact product unit")
        power = common & -common
        trailing = power.bit_length() - 1
        bound = absolute // power
        width = bound.bit_length()
        require(width <= 24 and trailing - PRODUCT_BITS >= -126 and width - 1 + trailing - PRODUCT_BITS <= 127,
                "any-order exact-accumulation bound")
        outputs.append(total)
        certificates.append([trailing, bound, width])
    return outputs, certificates


def check_configuration(value):
    identifier = value["id"]
    require(0 <= identifier < len(SPECS), "configuration id")
    kind, precisions = SPECS[identifier]
    length = len(precisions)
    require(value["family"] == kind and value["precisions"] == list(precisions) and value["N"] == value["K"] == N, "family/catalog/shape")
    vector = []
    for precision in precisions:
        half = 1 << (precision + 7)
        vector.extend((half, half, -half, -half))
    padding = 256 if kind == "row_diagonal" else 512
    count = (N - len(vector)) // 2
    vector.extend([padding] * count + [-padding] * count)
    require(value["vector16"] == [word16(item, 15) for item in vector], "fixed base vector")
    require(len(value["matrix16"]) == N and all(len(row) == N for row in value["matrix16"]), "full dense matrix")
    matrix = [[units(word, 15) for word in row] for row in value["matrix16"]]
    require(all(item != 0 for row in matrix for item in row), "all matrix entries nonzero")
    rank = modular_rank(matrix)
    require(rank["rank"] == value["rank_claim"] == N and rank["determinant"] != 0, "actual modular full rank")
    if kind == "row_diagonal":
        expected = [[vector[j] + (abs(vector[i]) // 128 if i == j else 0) for j in range(N)] for i in range(N)]
        require(value["eigenvalues"] is None and value["absolute_budget"] == [1, 256], "row-diagonal claim scope")
    else:
        expected = [[64 * vector[i] * vector[j] // SCALE + (SCALE if i == j else 0) for j in range(N)] for i in range(N)]
        norm = sum(item * item for item in vector)
        require(value["eigenvalues"] == dict(minimum=[1, 1], maximum=ratio(SCALE * SCALE + 64 * norm, SCALE * SCALE)), "SPD condition metadata")
        require(SCALE * SCALE + 64 * norm < 89 * SCALE * SCALE, "SPD condition bound")
        require(value["absolute_budget"] == [1, 4], "SPD absolute budget")
    require(matrix == expected, "exact structured matrix words")
    require([case["id"] for case in value["cases"]] == list(range(1 << length)), "complete pattern coverage")
    norm_vector = sum(item * item for item in vector)
    amplitude_term = 128 * SCALE * SCALE + 4096 * norm_vector
    denominator = 1 << (2 * PRODUCT_BITS)
    common_histogram, error_histograms, states, certificates = None, {}, set(), []
    totals = dict(configurations=1, patterns=0, profiles=0, matrix_entries=N * N, dot_products=0, query_pairs=0,
                  spd_configurations=int(kind == "spd"), relative_profiles=0)
    for case in value["cases"]:
        labels = [(case["id"] >> j) & 1 for j in range(length)] + [0]
        expected_source = []
        for j, precision in enumerate(precisions):
            delta = labels[j + 1] - labels[j]
            pulse = (0, 1) if delta > 0 else (2, 3) if delta < 0 else (0, 2)
            block = [128] * 4
            for position in pulse:
                block[position] += 1 << (7 - precision)
            expected_source.extend(block)
        expected_source.extend([128] * (N - len(expected_source)))
        require(case["source16"] == [word16(item, 7) for item in expected_source], "canonical positive source/histogram")
        source = [units(word, 7) for word in case["source16"]]
        require(all(item > 0 for item in source), "dense positive source")
        histogram = [[word, count] for word, count in sorted(Counter(case["source16"]).items())]
        require(case["source_histogram"] == histogram, "source histogram record")
        if common_histogram is None:
            common_histogram = histogram
        require(histogram == common_histogram, "common full source histogram")
        target, reference_certificate = dense_product(matrix, source)
        words = [word32(item, PRODUCT_BITS) for item in target]
        require(case["reference"] == dict(forward32=words, reverse32=words), "direct reference IEEE outputs")
        reference_norm = sum(item * item for item in target)
        source_norm = sum(item * item for item in source)
        require(case["reference_norm"] == ratio(reference_norm, denominator) and case["source_norm"] == ratio(source_norm, 128 ** 2), "reference/source norm")
        if kind == "spd":
            require(reference_norm == source_norm * SCALE * SCALE + amplitude_term * labels[0], "SPD reference identity")
            require(min(target) >= 3 * (1 << 20) and 128 * denominator <= reference_norm < 131 * denominator, "positive nonzero reference bounds")
        h = [int(source[4 * j] == source[4 * j + 1]) for j in range(length)]
        require(case["h"] == h, "source-derived transition bits")
        recovered, parity = [0] * length, 0
        for j in range(length - 1, -1, -1):
            parity ^= h[j]
            recovered[j] = parity
        stored = case["retained"]
        require(0 <= stored < 1 << length and stored not in states, "retained alphabet")
        states.add(stored)
        global_bit = (stored >> (length - 1)) & 1
        decoded = [global_bit if j == 0 else ((stored >> (j - 1)) & 1) ^ global_bit for j in range(length)]
        require(decoded == recovered == case["early"] == labels[:-1], "early/late codec")
        menu = [(rule, precision) for rule in ("rne", "trunc") for precision in (*precisions, 8)]
        require([(item["rule"], item["precision"]) for item in case["profiles"]] == menu, "complete rounding/menu coverage")
        case_certificates = []
        for profile in case["profiles"]:
            rule, precision = profile["rule"], profile["precision"]
            reconstructed = [quantize(item, precision, rule) for item in source]
            require(profile["quantized16"] == [word16(item, 7) for item in reconstructed], "quantized words")
            if precision == precisions[0]:
                require(reconstructed == [128] * N, "common ordered coarsest reconstruction")
            residual = [item - original for item, original in zip(reconstructed, source, strict=True)]
            histogram = [[ratio(item, 128), count] for item, count in sorted(Counter(residual).items())]
            require(profile["source_error_histogram"] == histogram, "source residual histogram")
            key = (rule, precision)
            error_histograms.setdefault(key, histogram)
            require(error_histograms[key] == histogram, "common per-mode residual histogram")
            source_sse = sum(item * item for item in residual)
            require(profile["source_sse"] == ratio(source_sse, 128 ** 2), "source SSE")
            outputs, certificate = dense_product(matrix, reconstructed)
            words = [word32(item, PRODUCT_BITS) for item in outputs]
            require(profile["outputs"] == dict(forward32=words, reverse32=words), "full dense forward/reverse outputs")
            error = sum((item - original) ** 2 for item, original in zip(outputs, target, strict=True))
            require(profile["receiving_sse"] == ratio(error, denominator), "direct receiving SSE")
            index = precisions.index(precision) if precision in precisions else length
            bit = labels[index] if index < length else 0
            remaining = 2 * (length - index)
            if kind == "row_diagonal":
                predicted = (((N * 65536 - remaining * 512) * bit + remaining) << 14)
                accept = error <= denominator // 256
                require(profile["accept_relative"] is None, "no inherited relative claim")
            else:
                predicted = source_sse * SCALE * SCALE + amplitude_term * bit
                accept = 4 * error <= denominator
                require(profile["accept_relative"] == (576 * error <= reference_norm) == (not bit), "fixed relative feasibility")
                totals["relative_profiles"] += 1
            require(error == predicted, "closed-form error identity")
            require(profile["accept_absolute"] == accept == (not bit), "absolute budget/query answer")
            if index < length:
                require(decoded[index] == int(not accept), "retained answer versus actual dense budget")
            case_certificates.append(dict(rule=rule, precision=precision, exact_accumulation=certificate))
            totals["profiles"] += 1
            totals["dot_products"] += N
        certificates.append(dict(case=case["id"], reference=reference_certificate, profiles=case_certificates))
        totals["patterns"] += 1
        totals["dot_products"] += N
        totals["query_pairs"] += length
    require(len(states) == 1 << length, "all retained states distinct")
    return totals, dict(configuration=identifier, rank=rank, eigenvalues=value["eigenvalues"], accumulation=certificates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    totals = dict(configurations=0, patterns=0, profiles=0, matrix_entries=0, dot_products=0, query_pairs=0, spd_configurations=0, relative_profiles=0)
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["protocol_sha256"] == args.protocol_sha256, "protocol hash")
        require(provenance["source_hashes"] == {path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS}, "three-source hashes")
        rows = [json.loads(line) for line in (args.directory / "configurations.jsonl").read_text().splitlines()]
        require([row["id"] for row in rows] == list(range(len(SPECS))), "configuration coverage")
        with (args.directory / "audit-certificates.jsonl").open("w") as stream:
            for row in rows:
                counts, certificate = check_configuration(row)
                stream.write(json.dumps(certificate, separators=(",", ":")) + "\n")
                for key, value in counts.items():
                    totals[key] += value
        producer_keys = ("configurations", "patterns", "profiles", "matrix_entries")
        require(json.loads((args.directory / "producer.json").read_text()) == dict(status="recorded", **{key: totals[key] for key in producer_keys}), "producer summary")
        faults = []

        def reject(name, mutate):
            damaged = deepcopy(rows[2])
            mutate(damaged)
            try:
                check_configuration(damaged)
            except ValueError as error:
                faults.append(dict(id=name, unit=damaged, rejected=True, message=str(error)))
                return
            raise ValueError("accepted damaged unit: " + name)

        def remove_stabilizer(unit):
            for i in range(N):
                value = units(unit["matrix16"][i][i], 15) - SCALE
                unit["matrix16"][i][i] = word16(value, 15)

        reject("zero_matrix_entry", lambda unit: unit["matrix16"][0].__setitem__(1, 0))
        reject("rank_one_without_stabilizer", remove_stabilizer)
        reject("source_histogram", lambda unit: unit["cases"][0]["source16"].__setitem__(0, 16256))
        reject("forward_output_word", lambda unit: unit["cases"][0]["profiles"][0]["outputs"]["forward32"].__setitem__(0, 1))
        reject("reverse_output_word", lambda unit: unit["cases"][0]["profiles"][0]["outputs"]["reverse32"].__setitem__(0, 1))
        reject("relative_flag", lambda unit: unit["cases"][1]["profiles"][0].update(accept_relative=True))
        reject("late_code", lambda unit: unit["cases"][1].update(retained=0))
        reject("condition_metadata", lambda unit: unit["eigenvalues"].update(maximum=[1, 1]))
        save(args.directory / "faults.json", faults)
        save(args.directory / "audit.json", dict(status="passed", **totals, fault_rejections=len(faults)))
        print(json.dumps(dict(status="passed", **totals, fault_rejections=len(faults))))
    except Exception:
        save(args.directory / "audit-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
