"""Independently verify exact-source boundaries, native witness and core traces."""

import argparse
import copy
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import traceback


PARTITIONS = ((1, 2, 4), (3, 4), (1, 6), (5, 2), (7,))
FILES = ("scripts/probe_mixed_exact_boundary.py", "scripts/audit_mixed_exact_boundary.py",
         ".github/workflows/mixed-exact-boundary.yml")


def encoded(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def write(path, value):
    path.write_bytes(encoded(value) + b"\n")


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def gram_of(matrix):
    columns = list(zip(*matrix, strict=True))
    return [[sum(a * b for a, b in zip(left, right, strict=True)) for right in columns] for left in columns]


def check_metadata(metadata):
    declarations = [
        ("A", 8, 2, [[8, 4], [2, 3], [2, 2], [8, 8]],
         [(str(a), [[32 * a, 32], [0, 1]]) for a in (15, 16, 17, 32)]),
        ("B", 5, 2, [[4, 5], [3, 5], [5, 5]], [("unchanged", [[32, 96], [0, 32]])]),
        ("C", 5, 3, [[4 if m & (1 << i) else 3 for i in range(3)] for m in range(8)],
         [("core", [[32, 32, 0], [0, 32, 32], [0, 32, 0]])]),
    ]
    expected_cases = []
    for name, bits, width, modes, matrices in declarations:
        receivers = []
        for label, matrix in matrices:
            bounds = [256 * sum(map(abs, row)) for row in matrix]
            assert all(bound < (1 << 24) for bound in bounds)
            receivers.append({"name": label, "matrix_units": matrix, "gram_units": gram_of(matrix),
                              "exact_fp32_bounds": bounds, "version": "mixed-exact-v1",
                              "matrix_sha256": sha256(encoded(matrix)).hexdigest(),
                              "preparation": {"word_reads": len(matrix) * width, "gram_products": len(matrix) * width ** 2,
                                              "bound_word_reads": len(matrix) * width, "hash_bytes": len(encoded(matrix))}})
        expected_cases.append({"id": name, "bits": bits, "width": width, "modes": modes, "receivers": receivers})
    assert metadata == {"cases": expected_cases, "source_unit": "1/128", "weight_unit": "1/32",
                         "output_unit": "1/4096", "squared_loss_unit": "2^-24"}
    return expected_cases


def rounded(value, precision):
    spacing = 1 << (8 - precision)
    base, tail = divmod(value, spacing)
    if tail * 2 > spacing or (tail * 2 == spacing and base & 1):
        base += 1
    return base * spacing


def codes_for(vector, modes):
    return [[rounded(value, precision) for value, precision in zip(vector, mode, strict=True)] for mode in modes]


def check_source(record, case, sid, vector):
    assert record == {"case": case["id"], "source": sid, "units": list(vector),
                      "codes": codes_for(vector, case["modes"])}


def dot(matrix, vector):
    output = [0] * len(matrix)
    for i, weights in enumerate(matrix):
        for j in range(len(vector)):
            output[i] += weights[j] * vector[j]
    return output


def check_row(record, case, receiver, sid, vector):
    reference = dot(receiver["matrix_units"], vector)
    outputs = [dot(receiver["matrix_units"], code) for code in codes_for(vector, case["modes"])]
    errors = [sum((out - ref) ** 2 for out, ref in zip(output, reference, strict=True)) for output in outputs]
    assert record == {"case": case["id"], "receiver": receiver["name"], "source": sid,
                      "reference_units": reference, "outputs_units": outputs, "loss_units": errors}
    return errors


def ieee_word(ticks):
    if ticks == 0:
        return 0
    magnitude = abs(ticks)
    length = magnitude.bit_length()
    assert length <= 24
    exponent = length - 1 - 12 + 127
    assert 0 < exponent < 255
    return ((ticks < 0) << 31) | (exponent << 23) | ((magnitude << (24 - length)) & 0x7fffff)


def check_witness(witness, case, receiver, expected_record):
    source = [193, 175]
    assert witness["source_units"] == source and witness["codes"] == codes_for(source, case["modes"])
    assert witness["record"] == expected_record
    assert expected_record["loss_units"] == [1025, 1048801, 289, 0]
    expected_reference = [ieee_word(value) for value in dot(receiver["matrix_units"], source)]
    expected_modes = [[ieee_word(value) for value in dot(receiver["matrix_units"], code)]
                      for code in witness["codes"]]
    assert witness["native_reference"] == {"forward": expected_reference, "reverse": expected_reference}
    assert witness["native_modes"] == [{"forward": vector, "reverse": vector} for vector in expected_modes]


def coordinate_mask(groups, selection):
    result = 0
    for i, group in enumerate(groups):
        if selection & (1 << i):
            result |= group
    return result


def check_core(core, receiver, safe):
    gram = gram_of(receiver["matrix_units"])
    gains = [[16 * abs(gram[i][j]) if i != j else 0 for j in range(3)] for i in range(3)]
    deficits = [32 * sum(abs(gram[i][j]) for j in range(3) if j != i) - 16 * gram[i][i] for i in range(3)]
    context = {"case": "C", "matrix_sha256": receiver["matrix_sha256"], "bits": 5,
               "baseline": [3, 3, 3], "offered": [4, 4, 4], "contract": "exact_decoded"}
    cache = {"context": context, "gains": gains, "deficits": deficits}
    assert core["context"] == context and core["gains"] == gains and core["deficits"] == deficits
    assert core["cache_bytes"] == len(encoded(cache)) and core["safe_masks"] == safe
    assert core["partitions"] == list(map(list, PARTITIONS))
    nonempty = [mask.bit_count() for mask in range(1, 8) if safe[mask]]
    assert core["minimum_nonempty"] == min(nonempty) == 2 and core["maximum"] == max(nonempty) == 3
    assert safe[3] and safe[6] and not safe[3 & 6]
    iterator = iter(core["traces"])
    for groups in PARTITIONS:
        for candidate in range(1 << len(groups)):
            for priority in permutations(range(len(groups))):
                trace = next(iterator)
                assert (trace["groups"], trace["candidate"], trace["priority"]) == (list(groups), candidate, list(priority))
                active, tests, updates = candidate, 0, 0
                steps = []
                while True:
                    mask = coordinate_mask(groups, active)
                    scores = [sum(gains[i][j] for j in range(3) if mask & (1 << j)) - deficits[i] for i in range(3)]
                    bad = []
                    for g, members in enumerate(groups):
                        if active & (1 << g):
                            tests += members.bit_count()
                            if any(scores[i] < 0 for i in range(3) if members & (1 << i)):
                                bad.append(g)
                    if not bad:
                        break
                    chosen = min(bad, key=priority.index)
                    steps.append({"before": active, "removed": chosen, "scores": scores})
                    active &= ~(1 << chosen)
                    updates += 3 * groups[chosen].bit_count()
                expected_union = 0
                for subset in range(1 << len(groups)):
                    if subset & ~candidate == 0 and safe[coordinate_mask(groups, subset)]:
                        expected_union |= coordinate_mask(groups, subset)
                assert trace["steps"] == steps
                assert trace["final_groups"] == active and trace["final_coordinates"] == expected_union == coordinate_mask(groups, active)
                assert trace["row_tests"] == tests and trace["score_updates"] == updates
                assert trace["initial_gain_reads"] == 3 * coordinate_mask(groups, candidate).bit_count()
    assert next(iterator, None) is None


def run(directory, protocol):
    cases = check_metadata(read(directory / "metadata.json"))
    source_iterator, row_iterator = iter(lines(directory / "sources.jsonl")), iter(lines(directory / "rows.jsonl"))
    summaries, witness_record, tie_record, first_output = [], None, None, None
    source_count = row_count = profiles = source_reads = quantizer_reads = 0
    for case in cases:
        statistics = {receiver["name"]: [{"min": None, "max": None, "negative": 0} for _ in case["modes"]]
                      for receiver in case["receivers"]}
        for sid, source in enumerate(product(range(128, 256, 1 << (8 - case["bits"])), repeat=case["width"])):
            record = next(source_iterator)
            check_source(record, case, sid, source)
            if case["id"] == "A" and source == (128, 136):
                tie_record = record
            source_count += 1
            source_reads += len(source)
            quantizer_reads += len(source) * len(case["modes"])
            for receiver in case["receivers"]:
                output = next(row_iterator)
                errors = check_row(output, case, receiver, sid, source)
                first_output = output if first_output is None else first_output
                row_count += 1
                profiles += len(errors)
                for i, error in enumerate(errors):
                    gap = errors[0] - error if case["id"] == "C" else error - errors[0]
                    item = statistics[receiver["name"]][i]
                    item["min"] = gap if item["min"] is None else min(item["min"], gap)
                    item["max"] = gap if item["max"] is None else max(item["max"], gap)
                    item["negative"] += gap < 0
                if case["id"] == "A" and receiver["name"] == "17" and source == (193, 175):
                    witness_record = output
                if case["id"] in ("A", "B"):
                    assert errors[-1] == 0
        for receiver in case["receivers"]:
            stats = statistics[receiver["name"]]
            summaries.append({"case": case["id"], "receiver": receiver["name"], "statistics": stats,
                              "safe": [item["min"] >= 0 for item in stats]})
    assert next(source_iterator, None) is None and next(row_iterator, None) is None
    assert read(directory / "comparisons.json") == summaries
    a_cases = summaries[:4]
    assert [item["safe"][1] for item in a_cases] == [False, True, True, True]
    assert [item["safe"][2] for item in a_cases] == [False, True, False, True]
    witness = read(directory / "witness.json")
    check_witness(witness, cases[0], cases[0]["receivers"][2], witness_record)
    core = read(directory / "core.json")
    core_safe = summaries[-1]["safe"]
    assert core_safe == [mask in (0, 3, 6, 7) for mask in range(8)]
    check_core(core, cases[2]["receivers"][0], core_safe)
    scope = read(directory / "scope.json")
    g = gram_of(cases[1]["receivers"][0]["matrix_units"])
    assert scope["B_unmodified_row"] == (16 * g[0][0] >= 8 * abs(g[0][1])) is False
    assert scope["B_restricted_support_row"] is True and scope["B_nonidentity_request_rejected"] is True
    assert summaries[4]["safe"][1] is True
    invalid = scope["invalid_tie"]
    assert invalid["r"] == [1, 1] and invalid["k"] == [-1, 0] and invalid["h"] == [1, 1]
    shifted = [r + 2 * h * k for r, h, k in zip(invalid["r"], invalid["h"], invalid["k"], strict=True)]
    difference = [s * s - r * r for s, r in zip(shifted, invalid["r"], strict=True)]
    actual_gap = sum(difference) - 2 * abs(shifted[0] * shifted[1] - invalid["r"][0] * invalid["r"][1])
    assert invalid["s"] == shifted and invalid["gap"] == actual_gap == -4
    assert abs(invalid["r"][0]) > invalid["h"][0] - (invalid["k"][0] & 1)
    expected_naive = []
    for summary, receiver in zip(a_cases, cases[0]["receivers"], strict=True):
        gram = gram_of(receiver["matrix_units"])
        expected_naive.append({"a": int(receiver["name"]), "unmodified_pass": gram[0][0] >= 8 * abs(gram[0][1]),
                               "stronger_identity_row_pass": gram[0][0] >= 16 * abs(gram[0][1]),
                               "actual_skipped": summary["safe"][2]})
    assert scope["A_zero_radius_extension"] == expected_naive
    assert expected_naive[2]["stronger_identity_row_pass"] and not expected_naive[2]["actual_skipped"]
    accounting = read(directory / "accounting.json")
    assert accounting == {"preparation": [r["preparation"] for c in cases for r in c["receivers"]],
                           "source_word_reads": source_reads, "validation_quantizer_reads": quantizer_reads,
                           "metadata_receiving_products": 0,
                           "core_trace_counts": [{key: trace[key] for key in ("initial_gain_reads", "row_tests", "score_updates")}
                                                 for trace in core["traces"]], "core_cache_bytes": core["cache_bytes"],
                           "interpretation": "Logical preparation/synthesis counts; no optimal action, native cycles or energy"}
    summary = {"cases": 3, "receivers": 6, "sources": source_count, "rows": row_count,
               "profiles": profiles, "core_traces": len(core["traces"])}
    assert summary == read(directory / "producer.json")
    assert (source_count, row_count, profiles, len(core["traces"])) == (20736, 69888, 295680, 74)
    assert read(directory / "provenance.json") == {"protocol_sha256": protocol,
                                                   "sources_sha256": {name: sha256(Path(name).read_bytes()).hexdigest() for name in FILES}}

    damaged_metadata = copy.deepcopy(read(directory / "metadata.json"))
    damaged_metadata["cases"][0]["receivers"].pop()
    damaged_tie = copy.deepcopy(tie_record)
    damaged_tie["codes"][0][1] = 144
    damaged_gram = copy.deepcopy(read(directory / "metadata.json"))
    damaged_gram["cases"][0]["receivers"][0]["gram_units"][0][0] += 1
    damaged_output, damaged_loss = copy.deepcopy(first_output), copy.deepcopy(first_output)
    damaged_output["outputs_units"][0][0] += 1
    damaged_loss["loss_units"][0] += 1
    damaged_comparison = copy.deepcopy(summaries[2])
    damaged_comparison["safe"][1] = False
    damaged_witness = copy.deepcopy(witness)
    damaged_witness["native_modes"][0]["forward"][0] ^= 1
    damaged_core = copy.deepcopy(core)
    damaged_core["traces"][0]["final_coordinates"] = 1

    def comparison(unit):
        assert unit == summaries[2]

    validators = [("missing_receiver", damaged_metadata, check_metadata),
                  ("RNE_tie", damaged_tie, lambda unit: check_source(unit, cases[0], tie_record["source"], [128, 136])),
                  ("Gram", damaged_gram, check_metadata),
                  ("output", damaged_output, lambda unit: check_row(unit, cases[0], cases[0]["receivers"][0], 0, [128, 128])),
                  ("loss", damaged_loss, lambda unit: check_row(unit, cases[0], cases[0]["receivers"][0], 0, [128, 128])),
                  ("universal_flag", damaged_comparison, comparison),
                  ("native_word", damaged_witness, lambda unit: check_witness(unit, cases[0], cases[0]["receivers"][2], witness_record)),
                  ("core_final", damaged_core, lambda unit: check_core(unit, cases[2]["receivers"][0], core_safe))]
    faults = [{"name": name, "unit": unit, "rejected": None} for name, unit, _ in validators]
    write(directory / "faults.json", faults)
    for fault, (_, unit, validator) in zip(faults, validators, strict=True):
        try:
            validator(unit)
        except (AssertionError, KeyError, ValueError, IndexError, StopIteration):
            fault["rejected"] = True
        else:
            fault["rejected"] = False
        write(directory / "faults.json", faults)
        assert fault["rejected"], fault["name"]
    result = {"status": "PASSED", **summary, "fault_rejections": len(faults), "partitions": len(PARTITIONS),
              "computed_invalid_tie_gap": actual_gap, "source_word_reads": source_reads,
              "producer_imports": False, "core_hardness_construction_tested": False}
    write(directory / "audit.json", result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    arguments = parser.parse_args()
    try:
        run(arguments.directory, arguments.protocol_sha256)
    except BaseException:
        (arguments.directory / "audit-failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
