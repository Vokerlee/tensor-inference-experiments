"""Record source-exact precision boundaries and a restricted core synthesis."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import struct
import traceback


PATHS = ("scripts/probe_mixed_exact_boundary.py", "scripts/audit_mixed_exact_boundary.py",
         ".github/workflows/mixed-exact-boundary.yml")
PARTITIONS = ((1, 2, 4), (3, 4), (1, 6), (5, 2), (7,))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def save(path, value):
    path.write_bytes(canonical(value) + b"\n")


def integer(value):
    assert value.denominator == 1
    return value.numerator


def quantize(source, mode):
    return [integer(round(Fraction(x, 1 << (8 - p))) * Fraction(1 << (8 - p)))
            for x, p in zip(source, mode, strict=True)]


def matvec(matrix, source):
    return [integer(4096 * sum((Fraction(w, 32) * Fraction(x, 128)
                               for w, x in zip(row, source, strict=True)), Fraction(0))) for row in matrix]


def loss(left, right):
    return sum((x - y) ** 2 for x, y in zip(left, right, strict=True))


def native_words(matrix, source):
    def rounded(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]
    result = {}
    for order in ("forward", "reverse"):
        words = []
        for row in matrix:
            products = [rounded((w / 32) * (x / 128)) for w, x in zip(row, source, strict=True)]
            total = 0.0
            for value in (products if order == "forward" else reversed(products)):
                total = rounded(total + value)
            words.append(struct.unpack("<I", struct.pack("<f", total))[0])
        result[order] = words
    return result


def prepare(name, matrix):
    width = len(matrix[0])
    gram = [[sum(row[i] * row[j] for row in matrix) for j in range(width)] for i in range(width)]
    bounds = [sum(abs(w) for w in row) * 256 for row in matrix]
    assert all(value < 2 ** 24 for value in bounds)
    return {"name": name, "matrix_units": matrix, "gram_units": gram, "exact_fp32_bounds": bounds,
            "version": "mixed-exact-v1", "matrix_sha256": sha256(canonical(matrix)).hexdigest(),
            "preparation": {"word_reads": len(matrix) * width, "gram_products": len(matrix) * width ** 2,
                            "bound_word_reads": len(matrix) * width, "hash_bytes": len(canonical(matrix))}}


def cases():
    return [
        {"id": "A", "bits": 8, "width": 2, "modes": [[8, 4], [2, 3], [2, 2], [8, 8]],
         "receivers": [prepare(str(a), [[32 * a, 32], [0, 1]]) for a in (15, 16, 17, 32)]},
        {"id": "B", "bits": 5, "width": 2, "modes": [[4, 5], [3, 5], [5, 5]],
         "receivers": [prepare("unchanged", [[32, 96], [0, 32]])]},
        {"id": "C", "bits": 5, "width": 3,
         "modes": [[4 if mask & (1 << i) else 3 for i in range(3)] for mask in range(8)],
         "receivers": [prepare("core", [[32, 32, 0], [0, 32, 32], [0, 32, 0]])]},
    ]


def coordinates(groups, active):
    return sum(group for i, group in enumerate(groups) if active & (1 << i))


def peel(gains, deficits, groups, candidate, priority):
    active = candidate
    mask = coordinates(groups, active)
    scores = [sum(row[j] for j in range(3) if mask & (1 << j)) - deficits[i]
              for i, row in enumerate(gains)]
    initial_reads = 3 * mask.bit_count()
    steps, row_tests, updates = [], 0, 0
    while True:
        bad = []
        for g, members in enumerate(groups):
            if active & (1 << g):
                indices = [i for i in range(3) if members & (1 << i)]
                row_tests += len(indices)
                if any(scores[i] < 0 for i in indices):
                    bad.append(g)
        if not bad:
            break
        chosen = next(g for g in priority if g in bad)
        steps.append({"before": active, "removed": chosen, "scores": list(scores)})
        active &= ~(1 << chosen)
        for i in range(3):
            for j in range(3):
                if groups[chosen] & (1 << j):
                    scores[i] -= gains[i][j]
                    updates += 1
    return {"groups": groups, "candidate": candidate, "priority": priority, "steps": steps,
            "final_groups": active, "final_coordinates": coordinates(groups, active),
            "initial_gain_reads": initial_reads, "row_tests": row_tests, "score_updates": updates}


def nonidentity_scope(bits, mode):
    if any(p >= bits for p in mode):
        raise ValueError("source-exact coordinate outside nonidentity theorem")


def run(directory, protocol):
    declared = cases()
    save(directory / "metadata.json", {"cases": declared, "source_unit": "1/128", "weight_unit": "1/32",
                                        "output_unit": "1/4096", "squared_loss_unit": "2^-24"})
    summaries, witness = [], None
    sources_count = rows_count = profiles = source_reads = quantizer_reads = 0
    with (directory / "sources.jsonl").open("wb") as sources, (directory / "rows.jsonl").open("wb") as rows:
        for case in declared:
            statistics = {r["name"]: [{"min": None, "max": None, "negative": 0} for _ in case["modes"]]
                          for r in case["receivers"]}
            step = 1 << (8 - case["bits"])
            for sid, source in enumerate(product(range(128, 256, step), repeat=case["width"])):
                codes = [quantize(source, mode) for mode in case["modes"]]
                sources.write(canonical({"case": case["id"], "source": sid, "units": source, "codes": codes}) + b"\n")
                sources_count += 1
                source_reads += len(source)
                quantizer_reads += len(source) * len(codes)
                for receiver in case["receivers"]:
                    matrix = receiver["matrix_units"]
                    reference = matvec(matrix, source)
                    outputs = [matvec(matrix, code) for code in codes]
                    errors = [loss(output, reference) for output in outputs]
                    record = {"case": case["id"], "receiver": receiver["name"], "source": sid,
                              "reference_units": reference, "outputs_units": outputs, "loss_units": errors}
                    rows.write(canonical(record) + b"\n")
                    rows_count += 1
                    profiles += len(codes)
                    for i, error in enumerate(errors):
                        contrast = errors[0] - error if case["id"] == "C" else error - errors[0]
                        stats = statistics[receiver["name"]][i]
                        stats["min"] = contrast if stats["min"] is None else min(stats["min"], contrast)
                        stats["max"] = contrast if stats["max"] is None else max(stats["max"], contrast)
                        stats["negative"] += contrast < 0
                    if case["id"] == "A" and receiver["name"] == "17" and source == (193, 175):
                        witness = {"source_units": source, "codes": codes, "record": record,
                                   "native_reference": native_words(matrix, source),
                                   "native_modes": [native_words(matrix, code) for code in codes]}
                        assert errors == [1025, 1048801, 289, 0]
            for receiver in case["receivers"]:
                stats = statistics[receiver["name"]]
                summaries.append({"case": case["id"], "receiver": receiver["name"], "statistics": stats,
                                  "safe": [s["min"] >= 0 for s in stats]})
    assert witness is not None
    save(directory / "witness.json", witness)
    save(directory / "comparisons.json", summaries)
    a_cases = [item for item in summaries if item["case"] == "A"]
    assert [item["safe"][1] for item in a_cases] == [False, True, True, True]
    assert [item["safe"][2] for item in a_cases] == [False, True, False, True]
    core_safe = next(item["safe"] for item in summaries if item["case"] == "C")
    assert core_safe == [mask in (0, 3, 6, 7) for mask in range(8)]
    core = declared[2]["receivers"][0]
    gram = core["gram_units"]
    gains = [[0 if i == j else 16 * abs(gram[i][j]) for j in range(3)] for i in range(3)]
    deficits = [sum(32 * abs(gram[i][j]) for j in range(3) if i != j) - 16 * gram[i][i] for i in range(3)]
    traces = []
    for groups in PARTITIONS:
        for candidate in range(1 << len(groups)):
            for order in permutations(range(len(groups))):
                trace = peel(gains, deficits, groups, candidate, order)
                expected = 0
                for subset in range(1 << len(groups)):
                    if subset & ~candidate == 0 and core_safe[coordinates(groups, subset)]:
                        expected |= coordinates(groups, subset)
                assert trace["final_coordinates"] == expected
                traces.append(trace)
    cache = {"gains": gains, "deficits": deficits,
             "context": {"case": "C", "matrix_sha256": core["matrix_sha256"], "bits": 5,
                         "baseline": [3, 3, 3], "offered": [4, 4, 4], "contract": "exact_decoded"}}
    save(directory / "core.json", {**cache, "safe_masks": core_safe,
                                    "partitions": PARTITIONS, "traces": traces, "minimum_nonempty": 2,
                                    "maximum": 3, "cache_bytes": len(canonical(cache))})
    rejected = False
    try:
        nonidentity_scope(5, (4, 5))
    except ValueError:
        rejected = True
    b_gram = declared[1]["receivers"][0]["gram_units"]
    old_b = 2 * 8 * b_gram[0][0] >= 8 * abs(b_gram[0][1])
    assert rejected and not old_b
    r, k, h = (1, 1), (-1, 0), (1, 1)
    s = [r[i] + 2 * h[i] * k[i] for i in range(2)]
    differences = [s[i] ** 2 - r[i] ** 2 for i in range(2)]
    invalid_gap = h[1] * differences[0] + h[0] * differences[1] - 2 * abs(s[0] * s[1] - r[0] * r[1])
    assert invalid_gap == -4
    naive = []
    for item, receiver in zip(a_cases, declared[0]["receivers"], strict=True):
        g = receiver["gram_units"]
        naive.append({"a": int(item["receiver"]),
                      "unmodified_pass": g[0][0] >= 8 * abs(g[0][1]) and g[1][1] >= 0,
                      "stronger_identity_row_pass": g[0][0] >= 16 * abs(g[0][1]) and g[1][1] >= 0,
                      "actual_skipped": item["safe"][2]})
    save(directory / "scope.json", {"B_nonidentity_request_rejected": rejected, "B_unmodified_row": old_b,
                                     "B_restricted_support_row": b_gram[0][0] >= 0,
                                     "invalid_tie": {"r": r, "k": k, "h": h, "s": s, "gap": invalid_gap},
                                     "A_zero_radius_extension": naive})
    save(directory / "accounting.json", {"preparation": [r["preparation"] for c in declared for r in c["receivers"]],
                                          "source_word_reads": source_reads, "validation_quantizer_reads": quantizer_reads,
                                          "metadata_receiving_products": 0,
                                          "core_trace_counts": [{key: trace[key] for key in ("initial_gain_reads", "row_tests", "score_updates")}
                                                                for trace in traces],
                                          "core_cache_bytes": len(canonical(cache)),
                                          "interpretation": "Logical preparation/synthesis counts; no optimal action, native cycles or energy"})
    summary = {"cases": 3, "receivers": 6, "sources": sources_count, "rows": rows_count,
               "profiles": profiles, "core_traces": len(traces)}
    assert (sources_count, rows_count, profiles, len(traces)) == (20736, 69888, 295680, 74)
    save(directory / "producer.json", summary)
    save(directory / "provenance.json", {"protocol_sha256": protocol,
                                          "sources_sha256": {path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS}})
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=False)
    try:
        run(arguments.output, arguments.protocol_sha256)
    except BaseException:
        (arguments.output / "producer-failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
