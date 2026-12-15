"""Reconstruct anchored thresholds from prefix events without candidate imports."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/anchored-threshold-broadcast-20261216/protocol.json"
PROTOCOL_SHA = "c1f66b51d8a96fc882794e800848a9828d7af121169915d34c74cb923f28f1e4"


def build_row(pivot, role, m, d, leaves):
    words = m * m * d
    boundary = pivot * m * d
    row = bytearray(words)
    previous_upper = previous_lower = 0
    intervals = []
    for leaf in leaves:
        independent = Fraction(pivot, m) * Fraction(leaf, m)
        together = min(Fraction(pivot, m), Fraction(leaf, m))
        overlap = words * (independent + Fraction(role, d) * (together - independent))
        assert overlap.denominator == 1
        upper = overlap.numerator
        lower = leaf * m * d - upper
        assert previous_upper <= upper <= boundary
        assert previous_lower <= lower <= words - boundary
        row[previous_upper:upper] = bytes([leaf]) * (upper - previous_upper)
        row[boundary + previous_lower:boundary + lower] = bytes([leaf]) * (lower - previous_lower)
        previous_upper, previous_lower = upper, lower
        intervals.append((upper, lower))
    assert previous_upper == boundary and previous_lower == words - boundary
    assert all(row)
    return row, intervals


def compare_row(actual, expected):
    assert actual == expected, "broadcast boundary differs from exact prefix reference"


def bf16(word):
    return Fraction(struct.unpack(">f", bytes.fromhex(word + "0000"))[0])


def verify_witness(protocol, rows, m, d):
    spec = protocol["frozen_witness"]
    pivot, leaves, roles = spec["pivot_count"], spec["leaf_counts"], spec["role_counts"]
    assert bf16(spec["pivot_bf16"]) == 8 + Fraction(pivot, m)
    assert all(bf16(spec["leaf_bf16"]) == 8 + Fraction(leaf, m) for leaf in leaves)
    words, boundary = m * m * d, pivot * m * d
    states = Counter((int(word < boundary), *(int(leaf >= rows[pivot, role][word])
                     for leaf, role in zip(leaves, roles))) for word in range(words))
    old_mismatches = sum((left < leaves[0]) != (right < leaves[1])
                         for left, right in product(range(m), repeat=2)) * d
    actual = {
        "anchored_disagreement_words": sum(count for (_, left, right), count in states.items() if left != right),
        "previous_selector_disagreement_words": old_mismatches,
        "left_anchor_overlap_words": sum(count for (a, left, _), count in states.items() if a and left),
        "right_anchor_overlap_words": sum(count for (a, _, right), count in states.items() if a and right),
    }
    assert all(spec[key] == value for key, value in actual.items())
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == PROTOCOL_SHA
    protocol = json.loads(raw)
    m, d = protocol["fraction_denominator"], protocol["role_denominator"]
    data = (args.directory / "thresholds.bin").read_bytes()
    report = json.loads((args.directory / "report.json").read_text())
    assert report["source"] == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert report["table_sha256"] == sha256(data).hexdigest()
    assert report["protocol_sha256"] == PROTOCOL_SHA
    assert report["table_bytes"] == len(data)
    rows = {}
    offset = 0
    records = 0
    for pivot, role in product(protocol["pivot_counts"], protocol["role_counts"]):
        size = m * m * d
        row = data[offset:offset + size]
        offset += size
        expected, intervals = build_row(pivot, role, m, d, protocol["leaf_counts"])
        compare_row(row, expected)
        boundary = pivot * m * d
        first, second = Counter(row[:boundary]), Counter(row[boundary:])
        upper = lower = 0
        for leaf, (expected_upper, expected_lower) in zip(protocol["leaf_counts"], intervals):
            upper += first[leaf]
            lower += second[leaf]
            assert (upper, lower) == (expected_upper, expected_lower)
            assert upper + lower == leaf * m * d
            records += 1
        rows[pivot, role] = row
    assert offset == len(data)
    witness = verify_witness(protocol, rows, m, d)
    row = rows[4, 0]
    reference, _ = build_row(4, 0, m, d, protocol["leaf_counts"])
    corruptions = {"first cutoff raised": (0, 1),
                   "first cutoff lowered": (0, -1),
                   "segment boundary shifted": (4 * m * d, 1)}
    for name, (position, delta) in corruptions.items():
        damaged = bytearray(row)
        damaged[position] += delta
        try:
            compare_row(damaged, reference)
        except AssertionError:
            continue
        raise AssertionError("accepted corruption: " + name)

    result = {"status": "complete", "row_count": len(rows), "checked_word_thresholds": len(data),
              "marginal_and_overlap_checks": records, "witness": witness,
              "rejected_corruptions": list(corruptions)}
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
