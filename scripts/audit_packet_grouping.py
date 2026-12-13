"""Independent exhaustive-tiling audit; imports neither producer nor planner."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def feasible_counts(choices, position, end):
    if position == end:
        yield 0
    else:
        for length in choices[position]:
            if position + length <= end:
                for remainder in feasible_counts(choices, position + length, end):
                    yield 1 + remainder


def checked_plan(plan, choices, panel=None):
    cursor = 0
    for row in plan:
        require(isinstance(row, list) and len(row) == 2
                and all(type(value) is int for value in row), "invalid packet record")
        start, length = row
        require(start == cursor and cursor < len(choices) and length in choices[cursor],
                "packet does not cover the declared legal next interval")
        if panel:
            require(start // panel == (start + length - 1) // panel, "cross-panel packet")
        cursor += length
    require(cursor == len(choices), "plan does not cover the complete source")
    return len(plan)


def audit_record(item, choices, exhaustive):
    require(item["choices"] == choices, "declared source choices changed")
    greedy_count = checked_plan(item["greedy"], choices)
    optimal_count = checked_plan(item["optimal"], choices)
    cursor = 0
    greedy = []
    while cursor < len(choices):
        length = max(choices[cursor])
        greedy.append([cursor, length])
        cursor += length
    require(item["greedy"] == greedy, "greedy selection changed")
    require(item["greedy_count"] == greedy_count and item["optimal_count"] == optimal_count,
            "plan count changed")
    values = item["values"]
    require(len(values) == len(choices) + 1 and values[-1] == 0
            and all(type(value) is int and value >= 0 for value in values), "invalid suffix values")
    if exhaustive:
        minima = [min(feasible_counts(choices, start, len(choices)))
                  for start in range(len(choices) + 1)]
        require(values == minima, "suffix optimum differs from exhaustive tilings")
    else:
        for start, lengths in enumerate(choices):
            require(values[start] == 1 + min(values[start + length] for length in lengths),
                    "long-family suffix recurrence changed")
    require(optimal_count == values[0], "optimal plan does not attain the suffix value")


def reconstruct(count, mask, lengths):
    basis = [(i, length) for i in range(count) for length in lengths if i + length <= count]
    choices = [[1] for _ in range(count)]
    for bit, (start, length) in enumerate(basis):
        if (mask >> bit) & 1:
            choices[start].append(length)
    return choices, basis


def audit_fields(rows, maximum, lengths, binary):
    expected_count = sum(1 << len(reconstruct(n, 0, lengths)[1]) for n in range(maximum + 1))
    require(len(rows) == expected_count, "field table incomplete")
    position = 0
    costs = {}
    for count in range(maximum + 1):
        _, basis = reconstruct(count, 0, lengths)
        for mask in range(1 << len(basis)):
            item = rows[position]
            require(item["n"] == count and item["mask"] == mask, "field coverage/order changed")
            choices, _ = reconstruct(count, mask, lengths)
            audit_record(item, choices, True)
            if binary:
                dominoes = sum(length == 2 for _, length in item["greedy"])
                require(item["greedy_count"] == item["optimal_count"] == count - dominoes,
                        "matching/count identity changed")
            costs[count, mask] = item["optimal_count"]
            position += 1
    return costs


def summary(rows, difference_column, bound_column):
    digest = sha256()
    histogram = Counter()
    count = 0
    for row in rows:
        slack = row[bound_column] - abs(row[difference_column])
        require(slack >= 0, "independent sensitivity violation")
        digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
        histogram[str(slack)] += 1
        count += 1
    return dict(rows=count, row_sha256=digest.hexdigest(),
                slack_histogram=dict(sorted(histogram.items(), key=lambda item: int(item[0]))))


def audit_perturbations(data, binary, mixed):
    def pairs():
        for count in range(10):
            size = 2 ** max(0, count - 1)
            for left in range(size):
                for right in range(size):
                    hamming = sum(((left >> i) & 1) != ((right >> i) & 1)
                                  for i in range(max(0, count - 1)))
                    yield [count, left, right, binary[count, left] - binary[count, right], hamming]

    def edits(costs, maximum, lengths):
        for count in range(maximum + 1):
            _, basis = reconstruct(count, 0, lengths)
            for mask in range(2 ** len(basis)):
                for bit, (_, length) in enumerate(basis):
                    other = mask ^ (2 ** bit)
                    yield [count, mask, bit, other, costs[count, mask] - costs[count, other], length - 1]

    expected = dict(binary_pairs=summary(pairs(), 3, 4),
                    binary_flips=summary(edits(binary, 12, (2,)), 4, 5),
                    mixed_flips=summary(edits(mixed, 7, (2, 4)), 4, 5))
    require(data == expected, "perturbation coverage, digest or complete histogram changed")


def audit_negatives(rows):
    require(len(rows) == 32, "negative family coverage incomplete")
    for size, item in enumerate(rows, start=1):
        require(item["m"] == size, "negative family order changed")
        count = 2 * size + 1
        original = [[1, 2] if i < count - 1 else [1] for i in range(count)]
        changed = [[1], *original[1:]]
        require(len(item["binary"]) == 2, "binary negative pair missing")
        for row, choices in zip(item["binary"], (original, changed), strict=True):
            audit_record(row, choices, False)
            require(row["greedy_count"] == row["optimal_count"] == size + 1,
                    "binary phase/lower-bound control failed")
        prices = [1 if i % 2 == 0 else 2 for i in range(count)]
        charges = [sum(prices[start] for start, _ in row["greedy"]) for row in item["binary"]]
        require(item["prices"] == prices and item["charges"] == charges
                and charges == [size + 1, 2 * size + 1], "variable-price witness changed")
        count = 4 * size + 1
        original = [[1] + ([2] if i % 4 == 0 and i + 2 <= count else [])
                    + ([4] if i % 4 == 1 and i + 4 <= count else []) for i in range(count)]
        changed = [[1], *original[1:]]
        require(len(item["mixed"]) == len(item["panel_plans"]) == 2
                and item["panel_width"] == 4, "mixed negative pair or panel missing")
        for index, choices in enumerate((original, changed)):
            row = item["mixed"][index]
            audit_record(row, choices, False)
            require(row["optimal_count"] == (count + 3) // 4 == size + 1,
                    "optimal plan does not meet the maximum-length lower bound")
            require(row["greedy_count"] == (3 * size + 1 if index == 0 else size + 1),
                    "third-length amplification changed")
            panel_count = checked_plan(item["panel_plans"][index], choices, panel=4)
            minima = sum(min(feasible_counts(choices, start, min(start + 4, count)))
                         for start in range(0, count, 4))
            require(panel_count == minima == 3 * size + 1 + index, "panel optimum/tradeoff changed")


def rejected(function, value):
    try:
        function(value)
    except ValueError:
        return
    raise ValueError("corrupted evidence was accepted")


def run(folder):
    report = json.loads((folder / "report.json").read_text())
    require(report["status"] == "complete", "producer incomplete")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(report["revision"] == revision, "source revision changed")
    for name, digest in report["sources"].items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, "source file changed")
    for name, metadata in report["files"].items():
        blob = (folder / name).read_bytes()
        require(len(blob) == metadata["bytes"] and sha256(blob).hexdigest() == metadata["sha256"],
                "evidence bytes changed")
    read = lambda name: json.loads((folder / name).read_text())
    binary_rows, mixed_rows = read("binary.json"), read("mixed.json")
    binary = audit_fields(binary_rows, 12, (2,), True)
    mixed = audit_fields(mixed_rows, 7, (2, 4), False)
    perturbations = read("perturbations.json")
    audit_perturbations(perturbations, binary, mixed)
    negatives = read("negatives.json")
    audit_negatives(negatives)
    rejected(lambda rows: audit_fields(rows, 12, (2,), True), binary_rows[:-1])
    corrupt = deepcopy(binary_rows[3])
    corrupt["values"][0] += 1
    rejected(lambda row: audit_record(row, binary_rows[3]["choices"], True), corrupt)
    corrupt = deepcopy(binary_rows[3])
    corrupt["greedy"][0][1] = 1
    rejected(lambda row: audit_record(row, binary_rows[3]["choices"], True), corrupt)
    rejected(audit_negatives, negatives[:-1])
    counts = dict(binary_fields=len(binary_rows), mixed_fields=len(mixed_rows), negative_sizes=len(negatives),
                  **{name: value["rows"] for name, value in perturbations.items()})
    require(report["counts"] == counts, "producer coverage metadata changed")
    result = dict(status="passed", revision=revision, producer_imported=False, helper_imported=False,
                  counts=counts, expected_rejections=4,
                  optimum_method="exhaustive small suffix tilings; exact long-family recurrences/lower bounds",
                  general_proof_executed=False, device_implementation=False, target_energy=False)
    (folder / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder.resolve())
