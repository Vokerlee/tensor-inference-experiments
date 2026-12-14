"""Record fixed-receiver feasibility cubes with complete finite-word evidence."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import struct
import traceback


PATHS = ("scripts/probe_precision_feasibility_cube.py", "scripts/audit_precision_feasibility_cube.py",
         ".github/workflows/precision-feasibility-cube.yml")
CATALOGS = tuple(tuple(range(2, length + 2)) for length in range(1, 7)) + ((3, 4, 5),)
K, N = 128, 128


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


def word32(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def float32(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def word16(value):
    word = word32(value)
    assert word & 65535 == 0
    return word >> 16


def rounded(value, precision, rule):
    step = Fraction(1, 2 ** (precision - 1))
    index, remainder = divmod(value, step)
    if rule == "rne" and (2 * remainder > step or (2 * remainder == step and index % 2)):
        index += 1
    return index * step


def histogram(values):
    return [[value, count] for value, count in sorted(Counter(values).items())]


def arithmetic(weights, values):
    products = [word32(weight * value) for weight, value in zip(weights, values, strict=True)]
    traces = []
    for order in (products, list(reversed(products))):
        trace = [word32(0)]
        for product in order:
            trace.append(word32(float32(trace[-1]) + float32(product)))
        traces.append(trace)
    exact = sum((weight * value for weight, value in zip(weights, values, strict=True)), Fraction(0))
    return dict(products32=products, forward32=traces[0], reverse32=traces[1],
                outputs32=[traces[0][-1]] * N, exact=exact)


def configuration(identifier, precisions):
    length, last = len(precisions), precisions[-1]
    amplitude = Fraction(1, 2 ** last)
    weights = []
    for precision in precisions:
        weight = Fraction(2 ** precision, 2 ** last)
        weights.extend((weight, -weight, Fraction(0)))
    weights.extend([Fraction(0)] * (K - len(weights)))
    cases = []
    for mask in range(1 << length):
        pattern = [(mask >> j) & 1 for j in range(length)] + [0]
        source, orientations = [], []
        for j, precision in enumerate(precisions):
            difference = pattern[j + 1] - pattern[j]
            pulse = {1: 0, -1: 1, 0: 2}[difference]
            block = [Fraction(1)] * 3
            block[pulse] += Fraction(1, 2 ** precision)
            source.extend(block)
            orientations.append((1, -1, 0)[block.index(max(block))])
        source.extend([Fraction(0)] * (K - len(source)))
        reference = arithmetic(weights, source)
        parity, relative = 0, []
        for j, orientation in enumerate(orientations):
            if j:
                relative.append(parity)
            parity ^= orientation != 0
        retained = sum(bit << j for j, bit in enumerate(relative)) | (parity << (length - 1))
        late = [(((retained >> (j - 1)) & 1) if j else 0) ^ ((retained >> (length - 1)) & 1)
                for j in range(length)]
        early = []
        for j in range(length):
            answer = 0
            for orientation in orientations[j:]:
                answer ^= orientation != 0
            early.append(answer)
        profiles = []
        for rule in ("rne", "trunc"):
            for precision in (*precisions, 8):
                values = [rounded(value, precision, rule) for value in source]
                errors = [value - original for value, original in zip(values, source, strict=True)]
                result = arithmetic(weights, values)
                error = result["exact"] - reference["exact"]
                flag = 16 * abs(error) > abs(reference["exact"])
                profiles.append(dict(rule=rule, precision=precision, quantized16=[word16(value) for value in values],
                                     error_histogram=histogram(errors), source_sse=sum(value * value for value in errors),
                                     arithmetic=result, signed_error=error, receiving_sse=N * error * error,
                                     output_flags=[int(flag)] * N))
        cases.append(dict(id=mask, source16=[word16(value) for value in source], source_histogram=histogram([word16(value) for value in source]),
                          reference=reference, orientations=orientations, retained=retained, late=late, early=early, profiles=profiles))
    safe = {case["id"]: [i for i in range(length) if case["profiles"][i]["receiving_sse"] <= N * amplitude * amplitude / 2]
            for case in cases}
    compatibility = []
    for subset in range(1 << length):
        intersection = set(range(length))
        for i in range(length):
            if subset >> i & 1:
                intersection.intersection_update(safe[1 << i])
        compatibility.append(dict(subset=subset, intersection=sorted(intersection)))
    all_bad = (1 << length) - 1
    witnesses = []
    for j in range(length):
        alternative = all_bad ^ ((1 << (j + 1)) - 1)
        changed = [i for i, (left, right) in enumerate(zip(cases[all_bad]["source16"], cases[alternative]["source16"], strict=True)) if left != right]
        witnesses.append(dict(block=j, original=all_bad, alternative=alternative, changed_coordinates=changed,
                              original_safe=safe[all_bad], alternative_safe=safe[alternative]))
    return dict(id=identifier, precisions=precisions, K=K, N=N, amplitude=amplitude,
                weights16=[word16(value) for value in weights], cases=cases,
                compatibility=compatibility, query_witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(schema="precision-feasibility-cube-v1", protocol_sha256=args.protocol_sha256,
                                              source_hashes={path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS},
                                              scope="Finite exact-carrier construction, not a general proof, real workload, native low-bit mode or energy result"))
    totals = dict(configurations=0, patterns=0, profiles=0, query_pairs=0, compatibility_subfamilies=0, query_witnesses=0)
    try:
        with (args.output / "configurations.jsonl").open("w") as stream:
            for identifier, precisions in enumerate(CATALOGS):
                value = configuration(identifier, precisions)
                stream.write(json.dumps(encoded(value), separators=(",", ":")) + "\n")
                totals["configurations"] += 1
                totals["patterns"] += len(value["cases"])
                totals["profiles"] += sum(len(case["profiles"]) for case in value["cases"])
                totals["query_pairs"] += len(precisions) * len(value["cases"])
                totals["compatibility_subfamilies"] += len(value["compatibility"])
                totals["query_witnesses"] += len(value["query_witnesses"])
        save(args.output / "producer.json", dict(status="recorded", **totals))
        print(json.dumps(dict(status="recorded", **totals)))
    except Exception:
        save(args.output / "producer-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
