"""Independent exact-dyadic IEEE32 replay, without producer or NumPy imports."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def power(exp):
    return F(2**exp) if exp >= 0 else F(1, 2**-exp)


def number(raw):
    assert type(raw) is int and 0 <= raw < 2**32
    exponent, mantissa = (raw >> 23) & 255, raw & (2**23 - 1)
    assert exponent != 255
    result = mantissa * power(-149) if exponent == 0 else (2**23 + mantissa) * power(exponent - 150)
    return -result if raw >= 2**31 else result


def binary_exponent(value):
    exp = value.numerator.bit_length() - value.denominator.bit_length()
    return exp - (value < power(exp))


def rounded_word(value):
    value = F(value)
    sign = int(value < 0) * 2**31
    if not value:
        return 0
    magnitude = abs(value)
    exp = max(binary_exponent(magnitude), -126)
    rounded = round(magnitude / power(exp - 23)) * power(exp - 23)
    if not rounded:
        return sign
    if rounded < power(-126):
        return sign + int(rounded / power(-149))
    exp = binary_exponent(rounded)
    assert exp <= 127
    return sign + (exp + 127) * 2**23 + int(rounded / power(exp - 23)) - 2**23


def rank(raw):
    return 2**32 - 1 - raw if raw >= 2**31 else 2**31 + raw


def source(index):
    return 2**32 - 1 - index if index < 2**31 else index - 2**31


LOW, HIGH = rank(0xBE800000), rank(0x3F400000)
INTERVALS = (
    ("full", 0xBE800000, 0x3F400000), ("negative", 0xBE800000, 0x80000001),
    ("middle", 0, 0x3E800000), ("high", 0x3F000000, 0x3F400000),
    ("finite-to-real", 0x3EFFFFFE, 0x3F000000),
    ("cross-finite", 0x3EFFFFFD, 0x3EFFFFFE),
)
FAMILIES = {
    "causal": ((1, F(3, 2), 3), (2, F(3, 2), 1)),
    "identical": ((1, F(3, 2), 3), (1, F(3, 2), 3)),
    "zero-feedback": ((0, F(1, 2), 3), (0, F(1, 2), 1)),
    "causal-cancellation": ((1, F(0), 3), (2, F(0), 1)),
}


def exact_run(controller, raw):
    increment, threshold, base = controller
    initial = number(raw)
    first = int(initial >= 0)
    # Exact zero plus positive zero is positive zero, including source -0.
    updated = rounded_word(initial + increment * first)
    second = int(number(updated) >= threshold)
    return {"states": [raw, updated], "guards": [first, second], "score": base + first + second}


def exact_pair(controllers, raw):
    outcomes = [exact_run(controller, raw) for controller in controllers]
    return {"source_word": raw, "controllers": outcomes,
            "gap": outcomes[0]["score"] - outcomes[1]["score"]}


def independent_cut(controller, step):
    predicate = lambda index: exact_run(controller, source(index))["guards"][step]
    if predicate(LOW):
        return LOW
    if not predicate(HIGH):
        return HIGH + 1
    last_false, first_true = LOW, HIGH
    while first_true - last_false > 1:
        middle = (last_false + first_true + 1) // 2
        if predicate(middle):
            first_true = middle
        else:
            last_false = middle
    return first_true


def check_search(item, controller, step):
    lower, upper = LOW, HIGH + 1
    for query in item["search"]:
        assert lower < upper
        middle = (lower + upper) // 2
        raw = source(middle)
        guard = exact_run(controller, raw)["guards"][step]
        assert query == {"index": middle, "word": raw, "guard": guard}
        if guard:
            upper = middle
        else:
            lower = middle + 1
    assert lower == upper == independent_cut(controller, step) == item["index"]
    assert item["word"] == (None if lower > HIGH else source(lower))
    if lower > LOW:
        assert exact_run(controller, source(lower - 1))["guards"][step] == 0
    if lower <= HIGH:
        assert exact_run(controller, source(lower))["guards"][step] == 1


def oracle_cells(controllers, cut_indices):
    starts = sorted({LOW} | {index for row in cut_indices for index in row if LOW <= index <= HIGH})
    result = []
    for position, start in enumerate(starts):
        last = starts[position + 1] - 1 if position + 1 < len(starts) else HIGH
        result.append({"first": start, "last": last, "gap": exact_pair(controllers, source(start))["gap"]})
    return result


def check_interval(row, controllers, table, definition):
    name, low_word, high_word = definition
    low, high = rank(low_word), rank(high_word)
    pieces = []
    for cell in table:
        first, last = max(low, cell["first"]), min(high, cell["last"])
        if first <= last:
            gap = exact_pair(controllers, source(first))["gap"]
            assert gap == exact_pair(controllers, source(last))["gap"] == cell["gap"]
            pieces.append({"first": first, "last": last, "gap": gap})
    gaps = [cell["gap"] for cell in pieces]
    minimum, maximum = min(gaps), max(gaps)
    cheap = exact_pair(controllers, low_word)["gap"]
    correction = [minimum - cheap, maximum - cheap]
    winner = "B" if minimum > 0 else "A" if maximum < 0 else "tie" if minimum == maximum == 0 else "undetermined"
    expected = {"name": name, "source_bounds": [low_word, high_word], "pieces": pieces,
                "gap_range": [minimum, maximum], "cheap_gap": cheap,
                "correction_range": correction, "support_flag": minimum < maximum,
                "correction_bound": max(map(abs, correction)), "winner": winner}
    assert row == expected
    if not row["support_flag"]:
        assert correction == [0, 0] and row["correction_bound"] == 0


def check_negative(row, length, index):
    current = F(2 * index + 1, 2**(length + 1))
    raw = rounded_word(current)
    states, guards = [raw], []
    for _ in range(length):
        guard = int(current >= F(1, 2))
        doubled = rounded_word(2 * current)
        raw = rounded_word(number(doubled) - guard)
        current = number(raw)
        states.append(raw)
        guards.append(guard)
    assert guards == [(index >> position) & 1 for position in range(length - 1, -1, -1)]
    assert row == {"length": length, "index": index, "source_word": states[0],
                   "states": states, "guards": guards, "gap": [2 * (index & 1) - 1, 2]}


def audit(report):
    assert report["status"] == "complete" and report["schema"] == "monotone-controller-v1"
    rows = report["families"]
    assert [row["name"] for row in rows] == list(FAMILIES)
    summary, queries, probes = [], 0, 0
    for row in rows:
        controllers = FAMILIES[row["name"]]
        cuts = row["cuts"]
        assert len(cuts) == 2 and all(len(items) == 2 for items in cuts)
        required = {rank(raw) for _, lo, hi in INTERVALS for raw in (lo, hi)} | {rank(0), rank(0x80000000)}
        for controller, items in zip(controllers, cuts):
            for step, item in enumerate(items):
                check_search(item, controller, step)
                queries += len(item["search"])
                required.update(query["index"] for query in item["search"])
                required.update(index for index in (item["index"] - 1, item["index"], item["index"] + 1)
                                if LOW <= index <= HIGH)
        expected_indices = [[independent_cut(controller, step) for step in (0, 1)] for controller in controllers]
        table = oracle_cells(controllers, expected_indices)
        assert row["cells"] == table
        assert len(row["intervals"]) == len(INTERVALS)
        for interval, definition in zip(row["intervals"], INTERVALS):
            check_interval(interval, controllers, table, definition)
        assert [rank(probe["source_word"]) for probe in row["probes"]] == sorted(required)
        for probe in row["probes"]:
            assert probe == exact_pair(controllers, probe["source_word"])
        probes += len(row["probes"])
        assert all(items[0]["word"] == 0x80000000 for items in cuts)
        if row["name"] == "causal":
            assert cuts[0][1]["word"] == 0x3EFFFFFE and cuts[1][1]["word"] == 0x80000000
            assert row["intervals"][-1]["gap_range"] == [1, 2] and row["intervals"][-1]["support_flag"]
        if row["name"] == "zero-feedback":
            assert all(items[1]["word"] == 0x3F000000 for items in cuts)
        summary.append({"name": row["name"], "cut_words": [[item["word"] for item in items] for items in cuts],
                        "intervals": [{key: value for key, value in interval.items() if key != "pieces"}
                                      for interval in row["intervals"]]})
    keys = [(length, index) for length in (1, 2, 4, 8) for index in range(2**length)]
    negative = report["negative_control"]
    assert [(row["length"], row["index"]) for row in negative] == keys
    for row, (length, index) in zip(negative, keys):
        check_negative(row, length, index)
    return {"status": "complete", "schema": "monotone-controller-audit-v1",
            "families": len(rows), "cuts": 16, "intervals": 24, "search_queries": queries,
            "source_probes": probes, "negative_trajectories": len(negative),
            "native_cut_word": 0x3EFFFFFE, "real_cut_word": 0x3F000000,
            "negative_label_cells": {str(length): 2**length for length in (1, 2, 4, 8)},
            "scope": "Fixed scalar references and exact replay; monotonicity theorem not exhaustive word enumeration",
            "all_families": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "report.json").read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert report["source"]["experiments"] == {"commit": revision, "dirty": False}
    for name, expected in report["source"]["source_sha256"].items():
        assert Path(name).name == name
        assert hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == expected
    summary = audit(report)
    (directory / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "all_families"}))


if __name__ == "__main__":
    main()
