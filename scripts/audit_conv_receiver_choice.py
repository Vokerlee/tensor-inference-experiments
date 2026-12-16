"""Audit the periodic lift through a one-dimensional rational oracle."""

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-receiver-choice-20261216/protocol.json"
LEVELS = ("none", "phase", "receiver", "both")
FORMATS = {
    "symmetric-int4": [F(k) for k in range(8)],
    "e2m1": list(map(F, ("0", "1/2", "1", "3/2", "2", "3", "4", "6"))),
}


def nearest(value, levels):
    magnitude = abs(value)
    distance = min(abs(level - magnitude) for level in levels)
    choices = [index for index, level in enumerate(levels) if abs(level - magnitude) == distance]
    index = min(choices, key=lambda index: (index % 2, index))
    return levels[index] if value >= 0 else -levels[index]


def rows_of_tile(source, lam, mu, number_format):
    a, b, c, d = source
    gain = 1 + 2 * mu
    exact = (gain * (b + lam * (a + c)), gain * (c + lam * (b + d)))
    levels = FORMATS[number_format]
    aa, bb, cc, dd = (nearest(x, levels) for x in source)
    direct = (gain * (bb + lam * (aa + cc)), gain * (cc + lam * (bb + dd)))
    h = (a - c, b + c, c - b, b - d)
    g = (lam, F(1, 2) + lam, lam - F(1, 2), lam)
    p0, p1, p2, p3 = (gain * nearest(x, levels) * w for x, w in zip(h, g, strict=True))
    return exact, direct, (p0 + p1 + p2, p1 - p2 - p3)


def check_numeric(record, source, protocol):
    lam, mu = F(record["lambda"]), F(record["mu"])
    width = record["size"]
    fmt = record["format"]
    bias = -(1 + 2 * mu) * (source[2] + lam * (source[1] + source[3]))
    assert len(record["rows"]) == len(protocol["phases"]) * len(protocol["receivers"])
    assert {(row["phase"], row["receiver"]) for row in record["rows"]} == set(
        product(protocol["phases"], protocol["receivers"]))
    expected = {}
    for phase in protocol["phases"]:
        signal = (source * (width // 4 + 2))[phase:phase + width]
        triples = [rows_of_tile(signal[x:x + 4], lam, mu, fmt)
                   for x in range(0, width - 2, 2)]
        exact, direct, transformed = [sum(col, ()) for col in zip(*triples)]
        for receiver in protocol["receivers"]:
            positions = {"first_left_active": [0], "first_right_knee": [1]}.get(
                receiver, range(width - 2))
            side = bias if receiver in ("all_knee", "first_right_knee") else F(1)
            mse = tuple(sum(((max(0, exact[x] + side) - max(0, choice[x] + side))**2
                             for x in positions), F(0)) / len(positions)
                        for choice in (direct, transformed))
            expected[phase, receiver] = (mse, sorted(
                (str(token), width * signal.count(token)) for token in set(signal)))
    for row in record["rows"]:
        mse, histogram = expected[row["phase"], row["receiver"]]
        assert tuple(map(F, row["mse"])) == mse
        assert [tuple(entry) for entry in row["source_histogram"]] == histogram
    return {key: pair[0] for key, pair in expected.items()}


def relation(level, key, other):
    if level == "both":
        return key == other
    if level == "phase":
        return key[0] == other[0]
    if level == "receiver":
        return key[1] == other[1]
    return True


def expected_counts(combinations_numeric, settings, protocol):
    counters = Counter()
    witnesses = {}
    for record, errors in combinations_numeric:
        size = record["size"]
        # Time data are shared across arithmetic classes. The counts
        # describe a Cartesian test grid, not a population sample.
        local = [case for case in settings if case["condition"][0] == size]
        for cap in map(F, protocol["mse_budgets"]):
            legal = {key: frozenset(i for i, err in enumerate(mse) if err <= cap)
                     for key, mse in errors.items()}
            if all(legal.values()) and not frozenset.intersection(*legal.values()):
                counters["disjoint_numeric_classes"] += 1
            candidate = context_witness(record, cap, legal, errors, "phase") if size == 8 else None
            if candidate is not None:
                counters["disjoint_equal_histogram_classes"] += 1
                if "same_hist_disjoint" not in witnesses:
                    witnesses["same_hist_disjoint"] = candidate
            if "side_input_disjoint" not in witnesses:
                candidate = context_witness(record, cap, legal, errors, "receiver")
                if candidate is not None:
                    witnesses["side_input_disjoint"] = candidate
            if ("dense_side_input_disjoint" not in witnesses and
                    F(record["lambda"]) > 0 and F(record["mu"]) > 0):
                candidate = context_witness(record, cap, legal, errors, "receiver")
                if candidate is not None:
                    witnesses["dense_side_input_disjoint"] = candidate
            admitted = {
                (level, key): frozenset.intersection(*(
                    options for other, options in legal.items() if relation(level, key, other)))
                for key in legal for level in LEVELS
            }
            for case in local:
                menu = sorted((path["last"], path["mode"], min(index, 1))
                              for index, path in enumerate(case["paths"]))
                prices = {path: next(item for item in menu if item[2] == path) for path in (0, 1)}
                if size == 8:
                    for receiver in protocol["receivers"]:
                        phase_sets = [legal[phase, receiver] for phase in protocol["phases"]]
                        possible = [min((prices[path] for path in actions), default=None)
                                    for actions in phase_sets]
                        finite = {choice[0] for choice in possible if choice is not None}
                        if len(finite) > 1:
                            witnesses.setdefault("same_histogram_different_optimum", dict(
                                numeric={k: record[k] for k in ("size", "format", "lambda", "mu")},
                                budget=str(cap), receiver=receiver, service=case["condition"],
                                phase_errors=[list(map(str, errors[phase, receiver]))
                                              for phase in protocol["phases"]],
                                phase_choices=possible,
                            ))
                for key, possible in legal.items():
                    counters["decisions"] += 1
                    earliest = min((prices[path] for path in possible), default=None)
                    if menu[0][2] not in possible:
                        counters["service_only_violation"] += 1
                    if earliest is not None and earliest != menu[0]:
                        counters["full_changes_service_winner"] += 1
                    for level in LEVELS:
                        options = admitted[level, key]
                        if options:
                            chosen = min(prices[path] for path in options)
                            counters[f"{level}/admitted"] += 1
                            if chosen == earliest:
                                counters[f"{level}/matches_full"] += 1
                            else:
                                counters[f"{level}/excess_slots"] += chosen[0] - earliest[0]
                        elif earliest is not None:
                            counters[f"{level}/missed_feasible"] += 1
    return dict(counters), witnesses


def context_witness(record, cap, legal, errors, differing):
    for left, right in combinations(legal, 2):
        varies = left[0] == right[0] if differing == "receiver" else left[1] == right[1]
        if varies and legal[left] and legal[right] and not legal[left] & legal[right]:
            return dict(
                numeric={field: record[field] for field in ("size", "format", "lambda", "mu")},
                mse_budget=str(cap),
                endpoints=[dict(phase=phase, receiver=receiver, allowed=sorted(legal[phase, receiver]),
                                mse=list(map(str, errors[phase, receiver])))
                           for phase, receiver in (left, right)],
            )
    return None


def require_rejection(record, source, protocol, replacement):
    changed = dict(record, rows=[record["rows"][0] | replacement, *record["rows"][1:]])
    try:
        check_numeric(changed, source, protocol)
    except AssertionError:
        return
    raise AssertionError(f"Corrupted numeric row accepted: {tuple(replacement)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_bytes)
    inputs = {}
    for name, digest in protocol["inputs"].items():
        inputs[Path(name).parent.name] = (ROOT / name).read_bytes()
        assert sha256(inputs[Path(name).parent.name]).hexdigest() == digest
    parents = ("lowbit-convolution-vector-contract-20261216",
               "2026-12-16-lowbit-convolution-vector-contract", "2026-12-16-conv-composed-service")
    upstream = json.loads(inputs[parents[0]])
    source = tuple(map(F, upstream["source_row"]))
    with zipfile.ZipFile(BytesIO(inputs[parents[1]])) as archive:
        archived = [json.loads(line) for line in archive.read("cases.jsonl").splitlines()]
    with zipfile.ZipFile(BytesIO(inputs[parents[2]])) as archive:
        settings = json.loads(archive.read("schedule.json"))["cases"]
    numeric = json.loads((args.directory / "numeric.json").read_bytes())
    choices = json.loads((args.directory / "choices.json").read_bytes())
    assert numeric["protocol_sha256"] == sha256(protocol_bytes).hexdigest()
    rows = numeric["classes"]
    expected = {(size, tile["lambda"], tile["mu"], tile["format"])
                for size in protocol["sizes"] for tile in archived}
    assert {tuple(row[key] for key in ("size", "lambda", "mu", "format"))
            for row in rows} == expected
    assert len(rows) == len(expected)
    checked = [(row, check_numeric(row, source, protocol)) for row in rows]
    counters, witnesses = expected_counts(checked, settings, protocol)
    assert counters == choices["counts"]
    first = rows[0]
    require_rejection(first, source, protocol, {"mse": [str(F(first["rows"][0]["mse"][0]) + 1), "0"]})
    require_rejection(first, source, protocol, {"source_histogram": [["0", 1]]})
    require_rejection(first, source, protocol, {"phase": 99})
    result = dict(numeric_classes=len(checked), counters=counters, witnesses=witnesses,
                  rejected_corruptions=3)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
