"""Independent integer/IEEE-word audit of the full feasibility construction."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import traceback


PATHS = ("scripts/probe_precision_feasibility_cube.py", "scripts/audit_precision_feasibility_cube.py",
         ".github/workflows/precision-feasibility-cube.yml")
CATALOGS = tuple(tuple(range(2, length + 2)) for length in range(1, 7)) + ((3, 4, 5),)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def ratio(numerator, denominator):
    divisor = gcd(numerator, denominator)
    return [numerator // divisor, denominator // divisor]


def word32(integer, denominator_bits):
    if integer == 0:
        return 0
    sign = int(integer < 0)
    magnitude = abs(integer)
    leading = magnitude.bit_length() - 1
    require(leading <= 23, "exact binary32 significand bound")
    exponent = leading - denominator_bits
    require(-126 <= exponent <= 127, "normal binary32 range")
    significand = magnitude << (23 - leading)
    return (sign << 31) | ((exponent + 127) << 23) | (significand - (1 << 23))


def word16(integer, denominator_bits):
    word = word32(integer, denominator_bits)
    require(word & 65535 == 0, "exact BF16 carrier")
    return word >> 16


def units(word, denominator_bits):
    if word & 32767 == 0:
        return 0
    exponent = (word >> 7) & 255
    require(0 < exponent < 255, "normal finite BF16 source/weight")
    significand = 128 + (word & 127)
    shift = exponent - 127 - 7 + denominator_bits
    if shift < 0:
        require(significand % (1 << -shift) == 0, "integer-unit decoding")
        significand //= 1 << -shift
    else:
        significand <<= shift
    return -significand if word >> 15 else significand


def quantize(integer, denominator_bits, precision, rule):
    exponent = denominator_bits + 1 - precision
    if exponent <= 0:
        return integer
    step = 1 << exponent
    index, remainder = divmod(integer, step)
    if rule == "rne":
        twice = 2 * remainder
        if twice > step or (twice == step and index & 1):
            index += 1
    return index * step


def arithmetic(weights, values, denominator_bits):
    products = [weight * value for weight, value in zip(weights, values, strict=True)]
    traces = []
    for order in (products, products[::-1]):
        total, trace = 0, [0]
        for item in order:
            total += item
            trace.append(word32(total, 2 * denominator_bits))
        traces.append(trace)
    total = sum(products)
    return dict(products32=[word32(value, 2 * denominator_bits) for value in products],
                forward32=traces[0], reverse32=traces[1], outputs32=[word32(total, 2 * denominator_bits)] * 128,
                exact=ratio(total, 1 << (2 * denominator_bits))), total


def check_configuration(value):
    identifier = value["id"]
    require(0 <= identifier < len(CATALOGS), "configuration id")
    precisions = CATALOGS[identifier]
    length, bits = len(precisions), precisions[-1]
    base = 1 << bits
    require(value["precisions"] == list(precisions) and value["K"] == value["N"] == 128, "catalog/array embedding")
    require(value["amplitude"] == [1, base], "amplitude")
    expected_weights = []
    for precision in precisions:
        expected_weights.extend((1 << precision, -(1 << precision), 0))
    expected_weights.extend([0] * (128 - len(expected_weights)))
    require(value["weights16"] == [word16(item, bits) for item in expected_weights], "fixed receiver")
    weights = [units(word, bits) for word in value["weights16"]]
    require([case["id"] for case in value["cases"]] == list(range(1 << length)), "complete pattern coverage")
    common_histogram, error_histograms, states, safe = None, {}, set(), {}
    for case in value["cases"]:
        mask = case["id"]
        labels = [(mask >> j) & 1 for j in range(length)] + [0]
        expected_source = []
        for j, precision in enumerate(precisions):
            delta = labels[j + 1] - labels[j]
            index = 0 if delta > 0 else 1 if delta < 0 else 2
            block = [base, base, base]
            block[index] += 1 << (bits - precision)
            expected_source.extend(block)
        expected_source.extend([0] * (128 - len(expected_source)))
        require(case["source16"] == [word16(item, bits) for item in expected_source], "canonical source/histogram")
        source = [units(word, bits) for word in case["source16"]]
        histogram = [[word, count] for word, count in sorted(Counter(case["source16"]).items())]
        require(case["source_histogram"] == histogram, "source histogram record")
        if common_histogram is None:
            common_histogram = histogram
        require(histogram == common_histogram, "common full histogram")
        reference, target = arithmetic(weights, source, bits)
        require(case["reference"] == reference and target == -base * labels[0], "reference/FP32 traces")
        orientations, h = [], []
        for j in range(length):
            block = source[3 * j:3 * j + 3]
            require(sorted(block) == [base, base, base + (1 << (bits - precisions[j]))], "block histogram")
            pulse = block.index(max(block))
            orientations.append((1, -1, 0)[pulse])
            h.append(int(pulse != 2))
        require(case["orientations"] == orientations, "orientation evidence")
        recovered, parity = [0] * length, 0
        for j in range(length - 1, -1, -1):
            parity ^= h[j]
            recovered[j] = parity
        stored = case["retained"]
        require(0 <= stored < 1 << length, "retained width")
        global_bit = (stored >> (length - 1)) & 1
        decoded = [global_bit if j == 0 else ((stored >> (j - 1)) & 1) ^ global_bit for j in range(length)]
        require(decoded == recovered == case["late"] == case["early"] == labels[:-1], "early/late query answers")
        require(stored not in states, "distinct retained messages")
        states.add(stored)
        expected_menu = [(rule, precision) for rule in ("rne", "trunc") for precision in (*precisions, 8)]
        require([(item["rule"], item["precision"]) for item in case["profiles"]] == expected_menu, "full mode/rule coverage")
        feasible = []
        for profile in case["profiles"]:
            rule, precision = profile["rule"], profile["precision"]
            reconstructed = [quantize(item, bits, precision, rule) for item in source]
            require(profile["quantized16"] == [word16(item, bits) for item in reconstructed], "quantized words/coarsest code")
            if precision == precisions[0]:
                require(reconstructed == [base] * (3 * length) + [0] * (128 - 3 * length), "common ordered coarsest reconstruction")
            residual = [item - original for item, original in zip(reconstructed, source, strict=True)]
            histogram = [[ratio(item, base), count] for item, count in sorted(Counter(residual).items())]
            require(profile["error_histogram"] == histogram, "error histogram")
            key = (rule, precision)
            if key not in error_histograms:
                error_histograms[key] = histogram
            require(histogram == error_histograms[key], "common per-mode error histogram")
            require(profile["source_sse"] == ratio(sum(item * item for item in residual), base * base), "source SSE")
            result, output = arithmetic(weights, reconstructed, bits)
            require(profile["arithmetic"] == result, "candidate arithmetic/FP32 traces")
            error = output - target
            expected_bit = labels[precisions.index(precision)] if precision in precisions else 0
            require(error == base * expected_bit, "receiving-error cube")
            require(profile["signed_error"] == ratio(error, base * base), "signed receiving error")
            require(profile["receiving_sse"] == ratio(128 * error * error, base ** 4), "receiving SSE")
            actual_flag = int(16 * abs(error) > abs(target))
            require(profile["output_flags"] == [actual_flag] * 128 and actual_flag == expected_bit, "relative output flags")
            if rule == "rne" and precision in precisions and 2 * error * error <= base * base:
                feasible.append(precisions.index(precision))
        require(feasible == [j for j in range(length) if not labels[j]], "actual budget feasibility")
        safe[mask] = feasible
    require(len(states) == 1 << length, "full retained message alphabet")
    intersections = []
    for subset in range(1 << length):
        common = set(range(length))
        for j in range(length):
            if subset >> j & 1:
                common &= set(safe[1 << j])
        require(bool(common) == (subset != (1 << length) - 1), "joint compatibility obstruction")
        intersections.append(dict(subset=subset, intersection=sorted(common)))
    require(value["compatibility"] == intersections, "complete compatibility subfamilies")
    witnesses, all_bad = [], (1 << length) - 1
    for j in range(length):
        alternative = all_bad ^ ((1 << (j + 1)) - 1)
        before, after = value["cases"][all_bad]["source16"], value["cases"][alternative]["source16"]
        changed = [i for i in range(128) if before[i] != after[i]]
        require(len(changed) == 2 and all(i // 3 == j for i in changed), "single unseen-block witness")
        require(not safe[all_bad] and safe[alternative], "different optimality answers")
        witnesses.append(dict(block=j, original=all_bad, alternative=alternative, changed_coordinates=changed,
                              original_safe=safe[all_bad], alternative_safe=safe[alternative]))
    require(value["query_witnesses"] == witnesses, "complete query witnesses")
    return dict(configurations=1, patterns=len(value["cases"]), profiles=sum(len(case["profiles"]) for case in value["cases"]),
                query_pairs=length * len(value["cases"]), compatibility_subfamilies=len(intersections), query_witnesses=len(witnesses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    totals = dict(configurations=0, patterns=0, profiles=0, query_pairs=0, compatibility_subfamilies=0, query_witnesses=0)
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["protocol_sha256"] == args.protocol_sha256, "protocol hash")
        require(provenance["source_hashes"] == {path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS}, "three-source hashes")
        rows = [json.loads(line) for line in (args.directory / "configurations.jsonl").read_text().splitlines()]
        require([row["id"] for row in rows] == list(range(len(CATALOGS))), "configuration coverage")
        for row in rows:
            for key, value in check_configuration(row).items():
                totals[key] += value
        require(json.loads((args.directory / "producer.json").read_text()) == dict(status="recorded", **totals), "producer summary")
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

        reject("missing_pattern", lambda unit: unit["cases"].pop())
        reject("fixed_weight", lambda unit: unit["weights16"].__setitem__(0, 0))
        reject("source_histogram", lambda unit: unit["cases"][0]["source16"].__setitem__(2, 16256))
        reject("coarsest_code", lambda unit: unit["cases"][0]["profiles"][0]["quantized16"].__setitem__(0, 0))
        reject("truncation_output", lambda unit: unit["cases"][1]["profiles"][4]["arithmetic"]["outputs32"].__setitem__(0, 1))
        reject("late_code", lambda unit: unit["cases"][1].update(retained=0))
        reject("compatibility_intersection", lambda unit: unit["compatibility"][-1].update(intersection=[0]))
        reject("reference_fp32_trace", lambda unit: unit["cases"][1]["reference"]["forward32"].__setitem__(1, 1))
        save(args.directory / "faults.json", faults)
        save(args.directory / "audit.json", dict(status="passed", **totals, fault_rejections=len(faults)))
        print(json.dumps(dict(status="passed", **totals, fault_rejections=len(faults))))
    except Exception:
        save(args.directory / "audit-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
