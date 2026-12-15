"""Verify late choices and exact tag cardinality without candidate imports."""

import argparse
import copy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/late-window-phase-tags-20261216/protocol.json"
DIGEST = "39b026eac6a6ce166ff91282e98f5b912d707d5747f11b241eae0af1ccda9ee9"


def legal_actions(gap, budget, phases, phase, offset):
    source = Fraction(phase * gap, phases)
    errors = (-source, gap - source) if phase else (Fraction(0),)
    return sum(1 << action for action, error in enumerate(errors)
               if -offset <= error <= budget - offset)


def conflict_graph(legal, same_side):
    neighbors = [set() for _ in legal]
    for i, first in enumerate(legal):
        for j in range(i):
            conflict = any(left and right and not left & right
                           for left, right in zip(first, legal[j]))
            if conflict or same_side and j == 0:
                neighbors[i].add(j)
                neighbors[j].add(i)
    return neighbors


def colorable(neighbors, capacity):
    assignment = {}

    def search():
        if len(assignment) == len(neighbors):
            return True
        pending = set(range(len(neighbors))) - assignment.keys()
        forbidden = {i: {assignment[j] for j in neighbors[i] if j in assignment} for i in pending}
        vertex = max(pending, key=lambda i: (len(forbidden[i]), len(neighbors[i]), -i))
        # Colored classes are interchangeable until assigned.
        next_color = min(capacity, max(assignment.values(), default=-1) + 2)
        for color in range(next_color):
            if color in forbidden[vertex]:
                continue
            assignment[vertex] = color
            if search():
                return True
            del assignment[vertex]
        return False

    return search()


def validate(row, legal):
    phases = len(legal)
    assert sorted(phase for group in row["groups"] for phase in group["phases"]) == list(range(phases))
    actual_queries = 0
    for group in row["groups"]:
        assert group["phases"] and len(group["choices"]) == len(legal[0])
        assert set(group["choices"]) <= {"0", "1"}
        for phase in group["phases"]:
            if row["mode"] == "crossing-and-same-side":
                assert group["upper_mode_choice"] == int(phase > 0)
            for offset, mask in enumerate(legal[phase]):
                if mask:
                    assert mask & (1 << int(group["choices"][offset])), (row["gap"], row["budget"], phase, offset)
                    actual_queries += 1
    assert row["payload_bits"] == 8 + (len(row["groups"]) - 1).bit_length()
    return actual_queries


def verify_words(protocol):
    phases = protocol["phase_count"]
    unit = protocol["source_unit_denominator"]
    checked = 0
    for gap, phase in product(protocol["cell_gaps"], range(phases)):
        x = Fraction(gap * (8 * phases + phase), unit * phases)
        fp32 = struct.pack(">f", float(x))
        assert fp32[-2:] == b"\x00\x00" and Fraction(struct.unpack(">f", fp32)[0]) == x
        normalized_gap = Fraction(gap * 32, unit)
        assert normalized_gap in {Fraction(2) ** power for power in range(-9, 6)}
        assert 0 < 8 * normalized_gap < 9 * normalized_gap <= 448
        checked += 1
    return checked


def controls(selected, legal_by_key):
    gap, budget = 256, 240
    key = (gap, budget, "crossing-and-same-side")
    for name in ("coalesce conflicting phases", "flip exact-mode upper choice", "flip crossing-boundary choice"):
        row = copy.deepcopy(selected[key])
        if name == "coalesce conflicting phases":
            row["groups"][1]["phases"].extend(row["groups"].pop(2)["phases"])
            row["payload_bits"] = 8 + (len(row["groups"]) - 1).bit_length()
        elif name == "flip exact-mode upper choice":
            row["groups"][0]["upper_mode_choice"] = 1
        else:
            row["groups"][1]["choices"] = "0" + row["groups"][1]["choices"][1:]
        try:
            validate(row, legal_by_key[(gap, budget)])
        except AssertionError:
            continue
        raise AssertionError("an invalid carrier was accepted: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    protocol = json.loads(raw)
    phases = protocol["phase_count"]
    query_count = cases = 0
    selected, legal_by_key = {}, {}
    with (args.directory / "cases.jsonl").open() as stream:
        for gap, budget in product(protocol["cell_gaps"], protocol["budgets"]):
            legal = [[legal_actions(gap, budget, phases, phase, a) for a in range(budget + 1)]
                     for phase in range(phases)]
            for mode in protocol["modes"]:
                row = json.loads(next(stream))
                assert (row["gap"], row["budget"], row["mode"]) == (gap, budget, mode)
                query_count += validate(row, legal)
                graph = conflict_graph(legal, mode == "crossing-and-same-side")
                tag_count = len(row["groups"])
                assert not colorable(graph, tag_count - 1), (gap, budget, mode, "not minimal")
                selected[gap, budget, mode] = row
                cases += 1
            legal_by_key[gap, budget] = legal
        assert not next(stream, "")
    for item in protocol["witnesses"]:
        assert len(selected[item["gap"], item["budget"], "crossing"]["groups"]) == item["crossing_tags"]
        assert len(selected[item["gap"], item["budget"], "crossing-and-same-side"]["groups"]) == item["full_tags"]
    controls(selected, legal_by_key)
    result = {"status": "complete", "protocol_sha256": DIGEST,
              "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "cases": cases, "legal_queries": query_count, "native_words": verify_words(protocol),
              "witnesses": protocol["witnesses"], "rejected_corruptions": protocol["controls"]}
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
