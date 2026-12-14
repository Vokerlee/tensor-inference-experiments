"""Independent integer audit of native interval coverage and exact minima.

Imports neither the new builder/producer nor their Fraction implementation.
Whole-domain coverage uses the disclosed monotonicity theorem plus endpoints.
"""

import argparse
from bisect import bisect_right
from collections import deque
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import traceback

from audit_binary_filter_observer import IntegerNative, add, dyadic, require, stable_partition


ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = (
    ("custom-p3-expanded", 3, 6, ["0", "1/4", "1"], True),
    ("custom-p4-expanded", 4, 7, ["0", "1/4", "1"], True),
    ("bf16-expanded", 8, 127, ["0", "1/4", "1"], True),
    ("fp32-binary", 24, 127, ["0", "1"], False),
    ("fp32-expanded", 24, 127, ["0", "1/4", "1"], False),
)
SOURCE_FILES = (
    "scripts/filter_interval_observer.py", "scripts/probe_filter_interval_observer.py",
    "scripts/audit_filter_interval_observer.py", "scripts/filter_fraction_reference.py",
    "scripts/audit_binary_filter_observer.py", "scripts/research_log_capsule.py",
    "tests/test_filter_interval_observer.py", ".github/workflows/filter-interval-observer.yml",
)


def accessible(edges, initial):
    seen, pending = {initial}, deque([initial])
    while pending:
        for target in edges[pending.popleft()]:
            if target not in seen:
                seen.add(target)
                pending.append(target)
    return sorted(seen)


def replay(native, alphabet, initial, symbols, path):
    require(len(path) == len(symbols) + 1 and path[0] == list(initial), "Native path initial/length mismatch")
    state = tuple(initial)
    for symbol, claimed in zip(symbols, path[1:]):
        require(type(symbol) is int and 0 <= symbol < len(alphabet), "Invalid source symbol")
        state = native.step(*state, dyadic(alphabet[symbol]))
        require(list(state) == claimed, "Native path mismatch")
    return state


def certificate(record, *, check_words=True):
    require(record.get("status") == "complete", "Incomplete construction cannot certify an upper")
    native = IntegerNative(record["precision"], record["bias"], 3)
    alphabet, cells, edges = record["alphabet"], record["cells"], record["edges"]
    require(cells and len(cells) <= 2048 and len(cells) == len(edges), "Invalid certificate dimensions or cell cap")
    require(all(len(cell) == 3 and all(type(value) is int for value in cell) for cell in cells),
            "Invalid native interval record")
    starts, offsets, expected_order = [], [], []
    for mode, (first, last) in enumerate(((0, native.upper - 1), (native.lower + 1, native.unit))):
        lane = [(index, cell) for index, cell in enumerate(cells) if cell[0] == mode]
        require(lane, "Missing mode lane")
        offsets.append(len(expected_order))
        starts.append([cell[1] for _, cell in lane])
        cursor = first
        for index, (_, low, high) in lane:
            require(low == cursor and low <= high <= last, "Interval coverage gap, overlap or domain violation")
            cursor = high + 1
            expected_order.append(index)
        require(cursor == last + 1, "Incomplete mode-lane coverage")
    require(expected_order == list(range(len(cells))), "Mode lanes are reordered or invalid")

    def locate(word, mode):
        require(mode in (0, 1) and native.proper(word, mode), "Improper transition state")
        index = offsets[mode] + bisect_right(starts[mode], word) - 1
        q, low, high = cells[index]
        require(q == mode and low <= word <= high, "Uncovered native transition")
        return index

    for index, (mode, low, high) in enumerate(cells):
        require(len(edges[index]) == len(alphabet), "Wrong transition alphabet")
        for symbol, target in enumerate(edges[index]):
            require(type(target) is int and 0 <= target < len(cells), "Invalid quotient target")
            for word in (low, high):
                actual = locate(*native.step(word, mode, dyadic(alphabet[symbol])))
                require(actual == target, f"Endpoint transition mismatch: cell{index}/symbol{symbol}/word{word}")
    outputs = [cell[0] for cell in cells]
    labels, rounds = stable_partition(outputs, edges)
    require(len(set(labels)) == len(cells), "Stable certificate is over-refined, not minimum")
    initial = locate(0, 0)
    reachable = accessible(edges, initial)
    require(record["initial"] == initial and record["reachable"] == reachable, "Wrong initial/reachable quotient")
    if check_words:
        expected = [(index - 1, index) for index in range(1, len(cells))
                    if cells[index - 1][0] == cells[index][0]]
        words = record["boundary_words"]
        require([(word["left"], word["right"]) for word in words] == expected, "Missing/reordered boundary words")
        for word in words:
            left, right = cells[word["left"]], cells[word["right"]]
            a = replay(native, alphabet, (left[2], left[0]), word["symbols"], word["left_path"])
            b = replay(native, alphabet, (right[1], right[0]), word["symbols"], word["right_path"])
            require(a[1] != b[1], "Boundary word does not distinguish its adjacent values")
    return dict(proper_minimum=len(cells), zero_minimum=len(reachable),
                quotient_partition=labels, refinement_rounds=rounds,
                endpoint_updates=2 * len(cells) * len(alphabet), reachable=reachable)


def full_graph(record, rows):
    native = IntegerNative(record["precision"], record["bias"], 3)
    alphabet = record["alphabet"]
    expected = [(word, mode) for word in range(native.unit + 1)
                for mode in (0, 1) if native.proper(word, mode)]
    require([(row[0], row[1]) for row in rows] == expected, "Expanded scalar graph is incomplete/reordered")
    indices = {state: index for index, state in enumerate(expected)}
    edges = []
    for row in rows:
        require(len(row) == len(alphabet) + 3, "Wrong full graph row width")
        word, mode, cell = row[:3]
        require(type(cell) is int and 0 <= cell < len(record["cells"]), "Invalid full graph cell")
        q, low, high = record["cells"][cell]
        require(q == mode and low <= word <= high, "Full graph source belongs to a different cell")
        targets = []
        for symbol, claimed in enumerate(row[3:]):
            actual = native.step(word, mode, dyadic(alphabet[symbol]))
            require(claimed == list(actual), "Expanded full graph native transition mismatch")
            targets.append(indices[actual])
        edges.append(targets)
    labels, rounds = stable_partition([mode for _, mode in expected], edges)
    by_cell, by_label = {}, {}
    for row, label in zip(rows, labels):
        require(by_cell.setdefault(row[2], label) == label, "Cell merges full graph classes")
        require(by_label.setdefault(label, row[2]) == row[2], "Cell splits a full graph class")
    require(len(by_cell) == len(record["cells"]), "Full graph does not cover every cell")
    reachable = accessible(edges, indices[(0, 0)])
    require(sorted({rows[index][2] for index in reachable}) == record["reachable"],
            "Scalar and quotient reachability differ")
    positions = {old: new for new, old in enumerate(reachable)}
    zero_edges = [[positions[target] for target in edges[old]] for old in reachable]
    zero_labels, _ = stable_partition([expected[old][1] for old in reachable], zero_edges)
    require(len(set(zero_labels)) == len(record["reachable"]), "Accessible minimum differs")
    return dict(states=len(rows), transitions=len(rows) * len(alphabet),
                partition=labels, refinement_rounds=rounds,
                zero_reachable_rows=reachable, zero_partition=zero_labels)


def quarter_family(record, family):
    native = IntegerNative(record["precision"], record["bias"], 3)
    precision, alphabet = record["precision"], record["alphabet"]
    require(len(family) == precision, "Incomplete extinction family")
    zero, quarter = alphabet.index("0"), alphabet.index("1/4")
    base = (native.bias - 2) * native.hidden
    for extinction, item in enumerate(family, 1):
        residual = (1 << extinction) // 3 + 1
        require(item["extinction"] == extinction and item["residual"] == residual, "Wrong extinction threshold")
        word = native.rounded(add((1, -2), (residual, -precision - 1)))
        require(item["initial"] == [word, 1] and native.observation_class(word) == precision - 1,
                "Family leaves its old binary class")
        numerator = (1 << (precision - 1)) + residual
        symbols = [alphabet.index(str((numerator >> bit) & 1)) for bit in range(precision + 1)]
        require(item["acquisition_symbols"] == symbols, "Wrong reverse-bit acquisition input")
        acquired = replay(native, alphabet, (0, 0), symbols, item["acquisition"])
        require(acquired == (word, 1), "Wrong acquired state")
        require(item["quarter_symbols"] == [quarter] * extinction, "Wrong extinction input word")
        replay(native, alphabet, (word, 1), item["quarter_symbols"], item["quarters"])
        require(len(item["probes"]) == extinction + 1, "Incomplete guard probes")
        remaining = residual
        for count, (state, probe) in enumerate(zip(item["quarters"], item["probes"])):
            require(state == [base + remaining, 1], "Native residual-half recurrence mismatch")
            require(probe["quarters"] == count, "Reordered extinction guard probes")
            final = replay(native, alphabet, state, [zero], probe["zero_path"])
            require(final[1] == int(count < extinction), "Wrong extinction observation")
            require((remaining == 0) == (count == extinction), "Wrong first extinction time")
            quotient, remainder = divmod(remaining, 2)
            remaining = quotient + int(remainder and quotient % 2 == 1)
    return dict(distinct_old_class_states=precision, all_binary_acquisitions_checked=True,
                all_native_extinction_paths_checked=True)


def singleton_certificate(record, rows):
    """A stable, deliberately excessive certificate for the minimum fault."""
    states = sorted(((row[1], row[0]) for row in rows))
    indices = {state: index for index, state in enumerate(states)}
    native = IntegerNative(record["precision"], record["bias"], 3)
    edges = []
    for mode, word in states:
        targets = []
        for source in record["alphabet"]:
            target_word, target_mode = native.step(word, mode, dyadic(source))
            targets.append(indices[(target_mode, target_word)])
        edges.append(targets)
    initial = indices[(0, 0)]
    return dict(record, cells=[[q, word, word] for q, word in states], edges=edges,
                initial=initial, reachable=accessible(edges, initial), boundary_words=[])


def malformed_controls(records, graphs, families):
    small = records[0]
    failures = []

    def reject(name, operation, expected, payload):
        try:
            operation()
        except ValueError as error:
            require(expected in str(error), f"Fault {name} rejected for an unrelated reason: {error}")
            failures.append(dict(name=name, rejection=str(error), full_fault_input=payload))
        else:
            raise ValueError(f"Fault {name} was incorrectly accepted")

    for name, field, delta in [("gap", (0, 2), -1), ("overlap", (1, 1), -1)]:
        bad = deepcopy(small)
        bad["cells"][field[0]][field[1]] += delta
        reject(name, lambda bad=bad: certificate(bad), "coverage", bad)
    bad = deepcopy(small)
    bad["edges"][0][0] = (bad["edges"][0][0] + 1) % len(bad["cells"])
    reject("wrong-endpoint-target", lambda: certificate(bad), "Endpoint", bad)
    bad = singleton_certificate(small, graphs[small["name"]])
    reject("stable-overrefinement", lambda: certificate(bad, check_words=False), "over-refined", bad)
    word = small["boundary_words"][0]

    def false_merge():
        native = IntegerNative(small["precision"], small["bias"], 3)
        a = replay(native, small["alphabet"], word["left_path"][0], word["symbols"], word["left_path"])
        b = replay(native, small["alphabet"], word["right_path"][0], word["symbols"], word["right_path"])
        require(a[1] == b[1], "Claimed merged boundary has different future outputs")

    reject("false-neighbor-merge", false_merge, "merged boundary", word)
    bad_family = deepcopy(families[small["name"]])
    bad_family[0]["acquisition"][-1][0] += 1
    reject("corrupt-acquisition", lambda: quarter_family(small, bad_family), "Native path", bad_family)
    binary = next(record for record in records if record["name"] == "fp32-binary")
    if binary["status"] == "complete":
        bad = deepcopy(binary)
        bad["alphabet"] = ["0", "1/4", "1"]
        bad["edges"] = [[row[0], row[0], row[1]] for row in bad["edges"]]
        reject("binary-observer-on-expanded-inputs", lambda: certificate(bad, check_words=False), "Endpoint", bad)
    else:
        failures.append(dict(name="binary-observer-on-expanded-inputs", status="not-exercised-inconclusive-control"))
    return failures


def audit(destination, protocol):
    source = json.loads((destination / "sources.json").read_text())
    require(source["protocol_sha256"] == protocol, "Wrong frozen protocol")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    require(source["revision"] == revision, "Wrong source revision")
    require(set(source["source_files"]) == set(SOURCE_FILES), "Incomplete source binding")
    for name, digest in source["source_files"].items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, "Source hash mismatch: " + name)
    records = json.loads((destination / "certificates.json").read_text())
    graphs = json.loads((destination / "expanded-graphs.json").read_text())
    families = json.loads((destination / "quarter-families.json").read_text())
    require(len(records) == len(CONTRACTS), "Missing declared contracts")
    summaries, total = [], 0
    for record, (name, precision, bias, alphabet, exhaustive) in zip(records, CONTRACTS):
        require([record[key] for key in ("name", "precision", "bias", "alphabet", "exhaustive")]
                == [name, precision, bias, alphabet, exhaustive], "Undeclared or reordered contract")
        require(0 <= record["queries"] <= 500_000, "Per-contract query cap violated")
        total += record["queries"]
        require(record["total_queries"] == total <= 1_000_000, "Total query cap violated")
        if record["status"] == "inconclusive":
            require("cap reached" in record["reason"], "Unexplained incomplete construction")
            require(sum(map(len, record["cuts"])) <= 2048, "Incomplete construction exceeds the cell cap")
            summaries.append(dict(name=name, status="inconclusive", reason=record["reason"]))
            continue
        summary = dict(name=name, status="complete", **certificate(record))
        if exhaustive:
            summary["full_graph"] = full_graph(record, graphs[name])
        if "1/4" in alphabet:
            summary["quarter_family"] = quarter_family(record, families[name])
            require(summary["proper_minimum"] >= 2 * precision + 2 and summary["zero_minimum"] >= 2 * precision,
                    "Expanded minimum contradicts the new analytical lower bound")
        else:
            require((summary["proper_minimum"], summary["zero_minimum"]) == (27, 25), "Wrong whole-FP32 binary minimum")
        summaries.append(summary)
    if records[0]["status"] == "complete":
        faults = malformed_controls(records, graphs, families)
    else:
        faults = [dict(status="not-exercised-inconclusive-small-control")]
    result = dict(status="complete" if all(item["status"] == "complete" for item in summaries) else "inconclusive",
                  protocol_sha256=protocol, source_revision=revision, contracts=summaries,
                  total_candidate_queries=total, malformed_controls=faults,
                  scope="Native interval coverage/minima under declared monotonicity; no energy or real-continuum execution")
    (destination / "oracle-audit.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(json.dumps(dict(status=result["status"], contracts=[
        {key: value for key, value in item.items() if key in ("name", "status", "proper_minimum", "zero_minimum")}
        for item in summaries], total_candidate_queries=total, malformed_controls=len(faults))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    try:
        audit(args.destination, args.protocol_sha256)
    except Exception:
        failure = args.destination / "auditor-first-failure.json"
        if not failure.exists():
            failure.write_text(json.dumps(dict(traceback=traceback.format_exc())) + "\n")
        raise


if __name__ == "__main__":
    main()
