"""Prepare a broadcast cutoff for exact two-segment rounding decisions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/anchored-threshold-broadcast-20261216/protocol.json"
PROTOCOL_SHA = "c1f66b51d8a96fc882794e800848a9828d7af121169915d34c74cb923f28f1e4"


def prepare_threshold(pivot: int, role: int, word: int, marginal_base: int, role_base: int) -> int:
    """Return the first accepted marginal count. The consumer only compares."""
    m, d = marginal_base, role_base
    if m <= 0 or d <= 0 or not 0 <= pivot <= m or not 0 <= role <= d:
        raise ValueError("invalid fractional-count grid, pivot or role")
    if not 0 <= word < m * m * d:
        raise ValueError("word is outside the uniform alphabet")

    segment_boundary = pivot * m * d
    shared = (d - role) * pivot
    first_slope = shared + role * m
    next_slope = shared
    if word >= segment_boundary:
        word -= segment_boundary
        first_slope = m * d - first_slope
        next_slope = m * d - next_slope

    breakpoint = pivot * first_slope
    if word < breakpoint:
        return word // first_slope + 1
    # A flat final segment cannot contain an in-range word.
    return pivot + (word - breakpoint) // next_slope + 1


def resource_cases(marginal_base: int, ledger: dict) -> list[dict]:
    lanes = ledger["logical_lanes"]
    threshold_bits = marginal_base.bit_length()
    cases = []
    for leaves in ledger["leaves_per_lane"]:
        for roles in ledger["roles_per_lane"]:
            if roles > leaves:
                continue
            cases.append({
                "leaves_per_lane": leaves,
                "roles_per_lane": roles,
                "independent_lane_role_preparations": lanes * roles,
                "per_leaf_interval_evaluations_reference": lanes * leaves,
                "per_leaf_threshold_comparisons": lanes * leaves,
                "resident_cutoff_bits_if_all_roles_live": lanes * roles * threshold_bits,
            })
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    if sha256(raw).hexdigest() != PROTOCOL_SHA:
        raise ValueError("protocol changed")
    protocol = json.loads(raw)
    m, d = protocol["fraction_denominator"], protocol["role_denominator"]
    table = bytes(prepare_threshold(pivot, role, word, m, d)
                  for pivot in protocol["pivot_counts"] for role in protocol["role_counts"]
                  for word in range(m * m * d))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "thresholds.bin").write_bytes(table)
    result = {
        "protocol_sha256": PROTOCOL_SHA,
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "table_bytes": len(table),
        "table_sha256": sha256(table).hexdigest(),
        "ledger": resource_cases(m, protocol["resource_cases"]),
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
