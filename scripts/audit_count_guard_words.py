"""Independent integer audit of count alphabets and native word evidence."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import traceback

from audit_binary_filter_observer import IntegerNative, require, stable_partition
from audit_filter_words import audit_word, canonical_text
from ratio_native_reference import RatioNative, rational_in_preimage


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "scripts/filter_word_certificate.py", "scripts/guard_word_paths.py",
    "scripts/probe_count_guard_words.py", "scripts/audit_count_guard_words.py",
    "scripts/audit_filter_words.py", "scripts/ratio_native_reference.py",
    "scripts/filter_fraction_reference.py", "scripts/filter_interval_observer.py",
    "scripts/audit_binary_filter_observer.py", "scripts/research_log_capsule.py",
    "tests/test_count_guard_words.py", ".github/workflows/count-guard-words.yml",
)
TARGET = [1, 1, 0, 1, 1, 0]


def audit_count_block(block):
    count = block["count"]
    rows = block["rows"]
    require(len(rows) == count + 1 and [row[0] for row in rows] == list(range(count + 1)),
            "Missing or reordered count letters")
    source = RatioNative(8, 127, 3)
    eligible = {8: [], 24: []}
    for row in rows:
        require(len(row) == 8, "Wrong count letter record width")
        index = row[0]
        encoded = source.ratio(index, count)
        require(row[1] == encoded, "Wrong direct source encoding")
        for precision, offset in ((8, 2), (24, 5)):
            native = IntegerNative(precision, 127, 3)
            actual = native.step(native.lower, 0, source.decode(encoded))
            require(row[offset:offset + 2] == list(actual), "Count-grid native transition mismatch")
            predicted = rational_in_preimage(index, count, precision, 8, 3)
            require(row[offset + 2] == int(predicted) == int(actual[0] == native.upper),
                    "Critical membership or upper-tie ownership mismatch")
            if predicted:
                eligible[precision].append(index)
    expected_bounds = []
    for precision in (8, 24):
        denominator, low, high = 512, 447, 451 if precision == 8 else 449
        first = max(0, (count * low + denominator - 1) // denominator)
        last = min(count, (count * high - 1) // denominator if precision == 8 else (count * high) // denominator)
        require(eligible[precision] == list(range(first, last + 1)), "Integer source preimage bounds disagree")
        expected_bounds.append([precision, first, last, first <= last])
    require(block["integer_bounds"] == expected_bounds, "Wrong declared integer count bounds")
    return dict(count=count, eligible_p8=eligible[8], eligible_p24=eligible[24])


def audit_tie_letter(item):
    index, count, encoded, out8, out24 = item
    require(count == 512 and index in (447, 449, 451), "Undeclared scalar boundary fixture")
    source = RatioNative(8, 127, 3)
    require(encoded == source.ratio(index, count), "Wrong boundary source encoding")
    membership = []
    for precision, claimed in ((8, out8), (24, out24)):
        native = IntegerNative(precision, 127, 3)
        actual = native.step(native.lower, 0, source.decode(encoded))
        require(claimed == list(actual), "Wrong boundary native transition")
        predicted = rational_in_preimage(index, count, precision, 8, 3)
        require(predicted == (actual[0] == native.upper), "Source preimage tie mismatch")
        membership.append(predicted)
    return membership


def audit_forward(record):
    require((record["bias"], record["source_precision"], record["source_bias"]) == (127, 8, 127),
            "Wrong forward arithmetic metadata")
    source = RatioNative(8, 127, 3)
    native = IntegerNative(record["precision"], 127, 3)
    expected_source = [source.source(record["count"], index, record["encoder"])
                       for index in range(record["count"] + 1)]
    require(record["source_words"] == expected_source, "Forward source alphabet mismatch")
    expected_initial = [0, 0] if record["count"] == 25 else [native.rounded((7, -4)), 1]
    expected_counts = [25, 0, 0, 22, 0, 0] if record["count"] == 25 else [0, 0, 8, 0, 0]
    require(record["initial"] == expected_initial, "Wrong disclosed initial state")
    require(record["counts"] == expected_counts, "Wrong declared forward count sequence")
    path = record["path"]
    require(len(path) == len(expected_counts) + 1 and path[0] == expected_initial, "Wrong forward initial/path length")
    state = tuple(expected_initial)
    for index, claimed in zip(expected_counts, path[1:]):
        state = native.step(*state, source.decode(expected_source[index]))
        require(claimed == list(state), "Wrong native forward control")
    modes = [state[1] for state in path]
    if record["count"] == 9:
        require(modes == TARGET, "High-initial unanchored-factor counter failed")
    else:
        expected = [0, *TARGET] if record["precision"] == 8 and record["encoder"] == "division" else [0, 1, 1, 0, 1, 1, 1]
        require(modes == expected, "Count/controller/encoder contrast failed")
    return modes


def audit_canonical(record):
    precision, h = record["precision"], record["lower_power"]
    require(record["bias"] == 127, "Wrong canonical arithmetic metadata")
    native, source = IntegerNative(precision, 127, h), RatioNative(8, 127, h)
    states = [[0, 0], [native.rounded((1, -h)), 0]]
    states.extend([native.rounded((1, -age)), 1] for age in range(1, h))
    require(record["states"] == states, "Wrong canonical native states")
    recipes = [(0, 0, (0, 0), 0), (0, 1, (1, 0), 2),
               (1, 0, (1, -h), 1), (1, 1, ((1 << h) - 1, -h), 2)]
    recipes.extend((age + 1, 1, (0, 0), age + 2) for age in range(1, h - 1))
    recipes.extend([(h, 1, (1, 1 - h), h), (h, 0, (0, 0), 1)])
    require(len(record["edges"]) == len(recipes), "Missing canonical edges")
    alphabet = {source.ratio(index, 256) for index in range(257)}
    for row, (start, mode, value, target) in zip(record["edges"], recipes):
        encoded = source.rounded(value)
        require(encoded in alphabet, "Canonical source is not an n256 count letter")
        actual = native.step(*states[start], source.decode(encoded))
        require(row == [start, mode, encoded, target, *actual] and list(actual) == states[target],
                "Canonical edge realization mismatch")
    graph = [[0, 1]] + [[h, age + 1] for age in range(1, h - 1)] + [[0, h - 1], [h, h]]
    require(record["recognizer"] == graph, "Wrong full dwell recognizer")
    partition, rounds = stable_partition([1] * h + [0], graph)
    require(len(set(partition)) == h + 1, "Dwell recognizer is not minimum")
    return dict(precision=precision, lower_power=h, native_edges=len(recipes),
                recognizer_minimum=h + 1, partition=partition, refinement_rounds=rounds)


def dwell_legal(word):
    high = 0
    for bit in word:
        if bit:
            high += 1
        else:
            if high == 1:
                return False
            high = 0
    return True


def audit_diagnostic(record):
    require(record["metric_kind"] == "Hamming diagnostic", "Diagnostic metric is not device energy")
    require(record["target"] == TARGET and record["initial_mode"] == 0, "Wrong diagnostic query")
    forbidden = record["forbidden"]
    require(forbidden in (None, [0, *TARGET]), "Wrong forbidden factor or missing leading zero")
    candidates = []
    for word in product((0, 1), repeat=6):
        if not dwell_legal(word):
            continue
        text = "0" + "".join(map(str, word))
        if forbidden and "".join(map(str, forbidden)) in text:
            continue
        candidates.append((sum(a != b for a, b in zip(word, TARGET)), list(word)))
    costs = [cost for cost, _ in candidates]
    require(record["minimum"] == min(costs) and record["maximum"] == max(costs), "Wrong complete diagnostic bounds")
    require((record["minimum"], record["minimum_word"]) in candidates and
            (record["maximum"], record["maximum_word"]) in candidates, "Wrong attaining diagnostic words")
    return dict(minimum=min(costs), maximum=max(costs), all_64_words_checked=True)


def audit_small_graph(graph, proofs):
    precision, bias, count = graph["precision"], graph["bias"], graph["count"]
    native, source = IntegerNative(precision, bias, 3), RatioNative(3, 6, 3)
    sources = sorted({source.ratio(index, count) for index in range(count + 1)})
    require((graph["source_precision"], graph["source_bias"]) == (3, 6) and
            graph["alphabet"] == [canonical_text(source, word) for word in sources], "Wrong small graph source metadata")
    expected = [(word, mode) for word in range(native.unit + 1)
                for mode in (0, 1) if native.proper(word, mode)]
    require([(row[0], row[1]) for row in graph["rows"]] == expected, "Incomplete small native graph")
    edges = {}
    for row in graph["rows"]:
        require(len(row) == len(sources) + 2, "Wrong small graph row width")
        actual = [list(native.step(row[0], row[1], source.decode(encoded))) for encoded in sources]
        require(row[2:] == actual, "Small graph native transition mismatch")
        edges[(row[0], row[1])] = [tuple(state) for state in actual]
    require(len(proofs) == 64, "Missing complete small-word comparators")
    outcomes = []
    for proof, modes in zip(proofs, product((0, 1), repeat=6)):
        require(proof["modes"] == list(modes), "Reordered small-word comparator")
        reachable = {(0, 0)}
        for mode in modes:
            reachable = {target for state in reachable for target in edges[state] if target[1] == mode}
        if proof["status"] == "complete":
            require(proof["feasible"] == bool(reachable), "Symbolic/full graph feasibility disagreement")
        outcomes.append(dict(modes=list(modes), final_states=sorted(map(list, reachable))))
    return dict(precision=precision, count=count, states=len(expected), all_word_outcomes=outcomes)


def malformed_controls(grid, proofs, controls):
    faults = []

    def reject(name, operation, expected, payload):
        try:
            operation()
        except ValueError as error:
            require(expected in str(error), f"Unrelated fault rejection for {name}: {error}")
            faults.append(dict(name=name, rejection=str(error), full_fault_input=payload))
        else:
            raise ValueError(f"False claim accepted: {name}")

    bad = deepcopy(grid[24])
    bad["rows"][22][4] = 0
    reject("strict-critical-upper-tie", lambda: audit_count_block(bad), "Critical membership", bad)
    fixture = controls["tie_letters"][-1]

    def closed_source_tie():
        require(audit_tie_letter(fixture)[0], "Wrong half-open source preimage endpoint")

    reject("closed-right-source-preimage", closed_source_tie, "half-open", dict(letter=fixture, claimed_membership=True))
    bad = deepcopy(grid[24])
    bad["rows"].pop(22)
    reject("missing-count-letter", lambda: audit_count_block(bad), "Missing", bad)
    bad = deepcopy(grid[24])
    bad["rows"][22][1] = controls["encoders"][0]["reciprocal"][22]
    reject("reciprocal-masquerades-as-division", lambda: audit_count_block(bad), "source encoding", bad)
    complete = next((proof for proof in proofs if proof["status"] == "complete" and proof.get("feasible")), None)
    if complete is not None:
        bad = deepcopy(complete)
        changed = False
        for rows in bad["steps"]:
            for index, row in enumerate(rows):
                if row[4] is not None and row[4] < row[5]:
                    rows.pop(index)
                    changed = True
                    break
            if changed:
                break
        require(changed, "No nonempty preimage fault fixture")
        reject("omitted-nonempty-preimage", lambda: audit_word(bad), "Missing preimage", bad)
    bad = deepcopy(controls["forwards"][3])
    bad["initial"] = [0, 0]
    reject("invented-zero-start", lambda: audit_forward(bad), "initial state", bad)

    def unanchored_ban():
        modes = audit_forward(controls["forwards"][3])
        require(modes != TARGET, "Unanchored forbidden factor contradicted by native high-initial counter")

    reject("unanchored-word-ban", unanchored_ban, "Unanchored", controls["forwards"][3])
    bad = deepcopy(controls["diagnostics"][1])
    bad["metric_kind"] = "device energy"
    reject("hamming-as-device-energy", lambda: audit_diagnostic(bad), "not device energy", bad)
    return faults


def audit(destination, protocol):
    source = json.loads((destination / "sources.json").read_text())
    require(source["protocol_sha256"] == protocol, "Wrong frozen protocol")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    require(source["revision"] == revision and set(source["source_files"]) == set(SOURCE_FILES), "Wrong source binding")
    for name, digest in source["source_files"].items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, "Changed frozen source: " + name)
    grid, proofs, graphs, controls = [json.loads((destination / name).read_text()) for name in
                                     ("count-grid.json", "words.json", "small-graphs.json", "controls.json")]
    complete = controls.get("status") != "inconclusive"
    require([block["count"] for block in grid] == list(range(1, len(grid) + 1)) and len(grid) <= 256,
            "Missing/reordered count domains")
    if complete:
        require(len(grid) == 256 and len(proofs) == 133 and len(graphs) == 2, "Missing declared evidence")
    require(controls["total_native_queries"] <= 1_000_000, "Total candidate query cap exceeded")
    count_results = [audit_count_block(block) for block in grid]
    expected = []
    for precision in (8, 24):
        for count in (9, 25):
            expected.append((f"p{precision}-n{count}-division", precision, 127, 8, 127, count, "division", TARGET))
    expected.append(("p8-n25-reciprocal", 8, 127, 8, 127, 25, "reciprocal", TARGET))
    for precision, bias, count in ((3, 6, 1), (4, 7, 3)):
        for modes in product((0, 1), repeat=6):
            expected.append((f"small-p{precision}-" + "".join(map(str, modes)), precision, bias, 3, 6, count, "division", list(modes)))
    word_results = []
    for proof, fields in zip(proofs, expected):
        require(tuple(proof[key] for key in ("name", "precision", "bias", "source_precision", "source_bias", "count", "encoder", "modes")) == fields,
                "Undeclared or reordered word contract")
        require(proof["initial"] == [0, 0] and proof["lower_power"] == 3, "Wrong declared word initialization")
        word_results.append(dict(name=proof["name"], **audit_word(proof)))
    graph_results = []
    for index, graph in enumerate(graphs):
        require((graph["precision"], graph["bias"], graph["count"]) == ((3, 6, 1), (4, 7, 3))[index], "Wrong small graph contract")
        selected = proofs[5 + 64 * index:5 + 64 * (index + 1)]
        if len(selected) == 64:
            graph_results.append(audit_small_graph(graph, selected))
    extra = {}
    if complete:
        require([record["count"] for record in controls["encoders"]] == [25, 128, 256], "Missing encoder controls")
        reference = RatioNative(8, 127, 3)
        for record in controls["encoders"]:
            count = record["count"]
            for encoder in ("division", "reciprocal"):
                require(record[encoder] == [reference.source(count, k, encoder) for k in range(count + 1)], "Encoder control mismatch")
            if count != 25:
                require(record["division"] == record["reciprocal"], "POT encoder mismatch")
        require([(row["precision"], row["count"], row["encoder"]) for row in controls["forwards"]] ==
                [(8, 25, "division"), (24, 25, "division"), (8, 25, "reciprocal"), (8, 9, "division"), (24, 9, "division")], "Wrong forward control family")
        extra["forward_modes"] = [audit_forward(row) for row in controls["forwards"]]
        require([(row["precision"], row["lower_power"]) for row in controls["canonical"]] ==
                [(p, h) for p in (8, 24) for h in range(3, 9)], "Wrong canonical family")
        extra["canonical"] = [audit_canonical(row) for row in controls["canonical"]]
        require([row[:2] for row in controls["tie_letters"]] == [[447, 512], [449, 512], [451, 512]], "Missing source tie fixtures")
        extra["tie_membership"] = [audit_tie_letter(row) for row in controls["tie_letters"]]
        extra["diagnostics"] = [audit_diagnostic(row) for row in controls["diagnostics"]]
        require([row["minimum"] for row in extra["diagnostics"]] == [0, 1], "Missing strict diagnostic refinement")
        verdicts = [row.get("feasible") for row in word_results[:5]]
        require(all(a == b for a, b in zip(verdicts, [False, True, False, False, False]) if a is not None), "Critical word prediction failed")
        require(controls["conditional_work"] == dict(prefix=TARGET[:5], matrix=[1, 128, 256], issues=[1, 2],
                metric_kind="ideal row/panel work; not cycles/energy"), "Wrong conditional work scope")
        extra["faults"] = malformed_controls(grid, proofs, controls)
    status = "complete" if complete and all(row["status"] == "complete" for row in word_results) else "inconclusive"
    result = dict(status=status, source_revision=revision, protocol_sha256=protocol,
                  count_domains=count_results, words=word_results, small_graphs=graph_results,
                  controls=extra, candidate_native_queries=controls["total_native_queries"],
                  count_encoder_rounding_requests=controls["count_encoder_rounding_requests"],
                  scope="Native finite-word/count certificates and Hamming diagnostics; no energy or network measurement")
    (destination / "oracle-audit.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(json.dumps(dict(status=status, count_domains=len(count_results), word_proofs=len(word_results),
                          critical_words=word_results[:5], faults=len(extra.get("faults", [])),
                          candidate_native_queries=controls["total_native_queries"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    try:
        audit(args.destination, args.protocol_sha256)
    except Exception:
        path = args.destination / "auditor-first-failure.json"
        if not path.exists():
            path.write_text(json.dumps(dict(traceback=traceback.format_exc())) + "\n")
        raise


if __name__ == "__main__":
    main()
