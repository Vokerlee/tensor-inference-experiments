"""Frozen finite grouping-phase and optimal-value sensitivity evidence."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

from packet_grouping import greedy_plan, optimal_plan, panel_plan

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/packet_grouping.py",
    "scripts/probe_packet_grouping.py",
    "scripts/audit_packet_grouping.py",
    "scripts/research_log_capsule.py",
    "tests/test_packet_grouping.py",
    ".github/workflows/packet-grouping.yml",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def choices_from_mask(count, mask, lengths):
    choices = [[1] for _ in range(count)]
    basis = [(i, length) for i in range(count) for length in lengths if i + length <= count]
    require(0 <= mask < 1 << len(basis), "mask outside declared field")
    for bit, (position, length) in enumerate(basis):
        if mask & (1 << bit):
            choices[position].append(length)
    return choices, basis


def record(choices, **identity):
    greedy = greedy_plan(choices)
    optimal, values = optimal_plan(choices)
    return dict(**identity, choices=choices, greedy=greedy, optimal=optimal, values=values,
                greedy_count=len(greedy), optimal_count=len(optimal))


def fields(maximum, lengths, require_greedy):
    rows = []
    for count in range(maximum + 1):
        _, basis = choices_from_mask(count, 0, lengths)
        for mask in range(1 << len(basis)):
            choices, _ = choices_from_mask(count, mask, lengths)
            item = record(choices, n=count, mask=mask)
            if require_greedy:
                require(item["greedy_count"] == item["optimal_count"], "binary greedy not optimal")
                dominoes = sum(length == 2 for _, length in item["greedy"])
                require(item["greedy_count"] == count - dominoes, "binary count identity failed")
            rows.append(item)
    return rows


def summarized(rows, difference_column, bound_column):
    digest = sha256()
    histogram = Counter()
    count = 0
    for row in rows:
        slack = row[bound_column] - abs(row[difference_column])
        require(slack >= 0, f"sensitivity failed at {row}")
        digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
        histogram[str(slack)] += 1
        count += 1
    return dict(rows=count, row_sha256=digest.hexdigest(),
                slack_histogram=dict(sorted(histogram.items(), key=lambda item: int(item[0]))))


def perturbations(binary, mixed):
    binary_cost = {(row["n"], row["mask"]): row["greedy_count"] for row in binary}
    mixed_cost = {(row["n"], row["mask"]): row["optimal_count"] for row in mixed}

    def pairs():
        for count in range(10):
            size = 1 << max(0, count - 1)
            for first in range(size):
                for second in range(size):
                    delta = binary_cost[count, first] - binary_cost[count, second]
                    yield [count, first, second, delta, (first ^ second).bit_count()]

    def flips(table, maximum, lengths):
        for count in range(maximum + 1):
            _, basis = choices_from_mask(count, 0, lengths)
            for mask in range(1 << len(basis)):
                for bit, (_, length) in enumerate(basis):
                    changed = mask ^ (1 << bit)
                    delta = table[count, mask] - table[count, changed]
                    yield [count, mask, bit, changed, delta, length - 1]

    return dict(binary_pairs=summarized(pairs(), 3, 4),
                binary_flips=summarized(flips(binary_cost, 12, (2,)), 4, 5),
                mixed_flips=summarized(flips(mixed_cost, 7, (2, 4)), 4, 5))


def negatives():
    rows = []
    for size in range(1, 33):
        count = 2 * size + 1
        original = [[1, 2] if i + 2 <= count else [1] for i in range(count)]
        changed = [[1], *original[1:]]
        binary = [record(choices) for choices in (original, changed)]
        prices = [1 + (i % 2) for i in range(count)]
        charges = [sum(prices[i] for i, _ in item["greedy"]) for item in binary]
        require([item["greedy_count"] for item in binary] == [size + 1] * 2,
                "constant-price phase control failed")
        require(charges == [size + 1, 2 * size + 1], "variable-price negative failed")
        count = 4 * size + 1
        original = []
        for position in range(count):
            choice = [1]
            if position % 4 == 0 and position + 2 <= count:
                choice.append(2)
            if position % 4 == 1 and position + 4 <= count:
                choice.append(4)
            original.append(choice)
        changed = [[1], *original[1:]]
        mixed = [record(choices) for choices in (original, changed)]
        panels = [panel_plan(choices, 4) for choices in (original, changed)]
        require([item["greedy_count"] for item in mixed] == [3 * size + 1, size + 1],
                "third-length phase negative failed")
        require([item["optimal_count"] for item in mixed] == [size + 1] * 2,
                "full-lookahead control failed")
        require([len(plan) for plan in panels] == [3 * size + 1, 3 * size + 2],
                "public-panel tradeoff failed")
        rows.append(dict(m=size, binary=binary, prices=prices, charges=charges,
                         mixed=mixed, panel_width=4, panel_plans=panels))
    return rows


def run(output):
    output = output.resolve()
    output.relative_to(ROOT / "results")
    command = ["git", "-c", "index.threads=1", "-c", "core.preloadIndex=false",
               "status", "--porcelain"]
    require(not subprocess.check_output(command, cwd=ROOT), "commit source before evidence")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", python=platform.python_version(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                   text=True).strip(),
                  sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  claims=dict(general_proof_executed=False, novelty=False, neural_quality=False,
                              target_energy=False, target_cycles=False, device_implementation=False))
    try:
        binary = fields(12, (2,), True)
        mixed = fields(7, (2, 4), False)
        sensitivity = perturbations(binary, mixed)
        witnesses = negatives()
        pieces = {"binary.json": binary, "mixed.json": mixed,
                  "perturbations.json": sensitivity, "negatives.json": witnesses}
        for name, value in pieces.items():
            (output / name).write_text(json.dumps(value, separators=(",", ":")) + "\n")
        report.update(status="complete", counts=dict(binary_fields=len(binary), mixed_fields=len(mixed),
                      negative_sizes=len(witnesses), **{name: value["rows"]
                                                       for name, value in sensitivity.items()}))
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["files"] = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p.read_bytes()).hexdigest())
                           for p in sorted(output.glob("*.json")) if p.name != "report.json"}
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
