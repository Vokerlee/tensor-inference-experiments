"""Check an independently computed service floor on archived GRN schedules."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports" / "statistics" / "2026-12-20-grn-shared-producer" / "result.json"
HEAD, TAIL, PANEL = 256, 128, 128
ENCODINGS = 6
LINK = 4


def ticks(amount, rate):
    return (amount + rate - 1) // rate


def producer_minimum(rows, issue, lanes, roots):
    prefix = rows * (2 * issue + ticks(4 * HEAD, lanes))
    suffix = rows * (issue + ticks(4 * TAIL, lanes))
    source = prefix + suffix
    head = prefix + ticks(HEAD, roots)
    scalar = max(source, head) + ticks(16, roots) + ticks(TAIL, roots) + 1
    return source, scalar


def assess(case, rows, issue, lanes, raw_finish):
    roots = case["roots_per_tick"]
    source, scalar = producer_minimum(rows, issue, lanes, roots)
    assert case["last_source_tick"] >= source and case["scalar_ready"] >= scalar
    root_interval = scalar - source
    encoded = case.get("encoded_rows", 0)
    projected = case.get("pre_issues", 0) // 4
    switch = case["switch_ticks"]

    # One normalization buffer is held through issue and, for the pair
    # representation, through its merge. These row services must serialize.
    raw_row = ticks(HEAD + TAIL, lanes) + 3 * issue
    pair_row = ticks(TAIL + PANEL, lanes) + issue + ticks(PANEL, lanes)
    with_fixed_cut = (case["scalar_ready"] + (rows - encoded) * raw_row
                      + encoded * pair_row + LINK + (switch if not projected else 0))
    assert with_fixed_cut <= case["finish"]

    attempt = ticks(HEAD, lanes) + 4 * issue
    if case["representation"] == "compact":
        attempt += ticks(PANEL * (1 + 5 * ENCODINGS), lanes)
    tail_capacity = min(case["attempt_budget"], max(0, root_interval - switch) // attempt)
    early_witness_floor = None
    if case["window"] == "tail":
        assert case["last_source_tick"] == source and case["scalar_ready"] == scalar
        assert encoded <= projected <= tail_capacity
        early_witness_floor = (scalar + (rows - tail_capacity) * raw_row + tail_capacity * pair_row
                               + LINK + (switch if not tail_capacity else 0))
        assert early_witness_floor <= case["finish"]

    return dict(block=case["block"], shared_matrix=case["shared_matrix"], switch_ticks=switch,
                priority=case["priority"], roots=roots, window=case["window"],
                budget=case["attempt_budget"], representation=case["representation"],
                root_interval=root_interval, pre_service=attempt, actual_encoded=encoded,
                shortest_scalar=scalar, observed_scalar=case["scalar_ready"], raw_finish=raw_finish,
                finish=case["finish"], fixed_cut_floor=with_fixed_cut,
                pre_schedule_floor=early_witness_floor,
                feasible_early_tail_capacity=tail_capacity if case["window"] == "tail" else None)


def run():
    payload = ARCHIVE.read_bytes()
    archived = json.loads(payload)
    rows = {item["block"]: item["rows"] for item in archived["numerical"]}

    def raw_key(case):
        return case["block"], case["shared_matrix"], case["switch_ticks"], case["roots_per_tick"]

    raw = {}
    for case in archived["cases"]:
        if case["attempt_budget"] == 0:
            key = raw_key(case)
            raw[key] = min(raw.get(key, case["finish"]), case["finish"])

    cases = [
        assess(case, rows[case["block"]], archived["issue_ticks"], archived["vector_lane_terms_per_tick"],
               raw[raw_key(case)])
        for case in archived["cases"]
    ]
    assert len(cases) == 450
    summary = Counter()
    for case in cases:
        summary["fixed_cut_tight"] += case["fixed_cut_floor"] == case["finish"]
        if case["window"] == "tail":
            summary["tail_cases"] += 1
            summary["pre_schedule_tight"] += case["pre_schedule_floor"] == case["finish"]
            summary["tail_zero_capacity"] += case["feasible_early_tail_capacity"] == 0
        elif case["budget"]:
            summary["prefix_cases"] += 1
            summary["prefix_excluded_at_observed_cut"] += case["fixed_cut_floor"] > case["raw_finish"]
    return dict(status="complete", parent_sha256=sha256(payload).hexdigest(),
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                summary=summary, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, separators=(",", ":")) + "\n")
    print(output["summary"])


if __name__ == "__main__":
    main()
