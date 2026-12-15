"""Construct crossing menus and lower-bound scopes for regular phase lattices."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/universal-window-menus-20261216/protocol.json"


def compile_case(phases, budget):
    # All serialized offsets and phases use units of one quarter phase spacing.
    if budget < phases - 1:
        offsets = list(range(1, budget))
        hole = phases - budget
        witnesses = [
            {
                "window": [4 * offset, 4 * offset],
                "sources": [
                    [4 * phases, 4 * phase]
                    for phase in range(phases)
                    if phase <= offset or phase >= offset + hole
                ],
            }
            for offset in offsets
        ]
    else:
        offsets = list(range(2, budget - 1, 2))
        coarse = 2 * phases
        witnesses = [
            {
                "window": [4 * offset, 4 * (offset + 1)],
                "sources": [[4 * coarse, 4 * offset], [4 * coarse, 4 * (coarse - budget + offset + 1)]],
            }
            for offset in offsets
        ]
    return {"phases": phases, "budget": budget, "menu": [4 * offset for offset in offsets], "witnesses": witnesses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cases.jsonl").open("x") as output:
        for phases in protocol["phase_counts"]:
            for budget in range(phases // 2, phases):
                output.write(json.dumps(compile_case(phases, budget), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
