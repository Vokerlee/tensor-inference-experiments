"""Compile compact tags for a deferred two-endpoint rounding decision."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/late-window-phase-tags-20261216/protocol.json"
DIGEST = "39b026eac6a6ce166ff91282e98f5b912d707d5747f11b241eae0af1ccda9ee9"


def consecutive_groups(first, length, width, step, use_minimum):
    rows = []
    for start in range(first, first + length, width):
        stop = min(start + width, first + length)
        pivot = start if use_minimum else stop - 1
        rows.append((list(range(start, stop)), pivot * step))
    return rows


def compile_tags(gap, budget, phases, same_side):
    """Return each group's phase IDs and the offset where it switches to lower."""
    step = gap // phases
    if not step or gap % phases:
        raise ValueError("the phase lattice must divide the supplied gap")
    if gap <= budget:
        # A conflict needs an integer offset strictly between two integer boundaries.
        width = (budget - gap + 1) // step + 1
        return [([0], 0)] + consecutive_groups(1, phases - 1, width, step, False)
    if gap <= 2 * budget:
        width = (gap - budget + step - 1) // step
        exact = [([0], 0)] if same_side else []
        first = int(same_side)
        return exact + consecutive_groups(first, phases - first, width, step, True)

    positive = list(range(1, phases))
    if same_side and budget < 2 * step:
        # If both kinds of valid nonexact phases exist, their windows are disjoint.
        return [([0], 0), (positive, step)]
    upper_phases = [phase for phase in positive if gap - phase * step <= budget]
    others = [phase for phase in positive if phase not in upper_phases]
    if not same_side:
        return [([0] + others, 0)] + ([(upper_phases, budget + 1)] if upper_phases else [])
    return [([0], 0), (others, 0), (upper_phases, budget + 1)]


def record(gap, budget, phases, mode):
    groups = compile_tags(gap, budget, phases, mode == "crossing-and-same-side")
    rows = [{
        "phases": members,
        "choices": "1" * min(threshold, budget + 1) + "0" * max(0, budget + 1 - threshold),
        "upper_mode_choice": int(members[0] != 0),
    } for members, threshold in groups]
    return {"gap": gap, "budget": budget, "mode": mode, "groups": rows,
            "payload_bits": 8 + (len(rows) - 1).bit_length()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = PROTOCOL.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("protocol changed")
    protocol = json.loads(data)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "cases.jsonl").open("x") as stream:
        for gap in protocol["cell_gaps"]:
            for budget in protocol["budgets"]:
                for mode in protocol["modes"]:
                    row = record(gap, budget, protocol["phase_count"], mode)
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
