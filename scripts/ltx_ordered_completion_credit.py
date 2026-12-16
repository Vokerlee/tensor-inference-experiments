"""Use an ordered safe-state test for late normalization payload admission."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ltx_late_vector_admission import FULL, PAYLOAD, cohorts, frozen, source_rows


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-ordered-completion-credit-20261216/protocol.json"


@dataclass
class Row:
    index: int
    panels: int = 0
    stored: int = 0
    produced: int | None = None
    released: int | None = None

    @property
    def remaining(self):
        return 256 * max(0, 7 - self.panels)


def release_profile(row, panel, name):
    if name == "warm":
        return 0
    period = 5 if row % 2 == 0 else 2
    return 2 * row + period * panel


def safe_panel(active, owner, capacity):
    suffix = 0
    for row in reversed(active):
        suffix += row.stored
        remaining = row.remaining
        if owner.panels < 7:
            if row.index == owner.index:
                suffix += 256
                remaining -= 256
        if suffix + remaining > capacity:
            return False
    return True


def schedule(rows, capacity, window, availability, codec, strategy):
    enc, dec = codec
    active, issued, completion = [], [], []
    entrant = receiver_index = producer = receiver = high = 0
    while entrant < len(rows) or any(row.produced is None for row in active):
        active = [row for row in active if row.released is None or row.released > producer]
        occupied = sum(row.stored + row.remaining for row in active)
        while entrant < len(rows) and len(active) < window:
            if strategy == "reservation" and occupied + FULL > capacity:
                break
            active.append(Row(entrant))
            occupied += FULL
            entrant += 1
        possible = [row for row in active if row.produced is None and
                    release_profile(row.index, row.panels, availability) <= producer]
        choice = next((row for row in possible if strategy == "reservation" or
                       safe_panel(active, row, capacity)), None)
        if choice is None:
            releases = [row.released for row in active if row.released is not None and row.released > producer]
            arrivals = [time for row in active if row.produced is None
                        if (time := release_profile(row.index, row.panels, availability)) > producer]
            assert releases or arrivals
            producer = min(releases + arrivals)
            continue
        position = choice.panels
        code = rows[choice.index][position] if position < 7 else 2
        encoded = code < 2
        start = producer
        producer += 1 + (enc if encoded else 0)
        choice.panels += 1
        choice.stored += PAYLOAD[code] if position < 7 else 0
        high = max(high, sum(row.stored for row in active if row.released is None or row.released > producer))
        assert high <= capacity
        issued.append([choice.index, position, start])
        if position == 7:
            choice.produced = producer
            for row in active:
                if row.index < receiver_index:
                    continue
                if row.produced is None:
                    break
                assert row.index == receiver_index
                receiver = max(receiver, row.produced) + 9 + dec * sum(c < 2 for c in rows[row.index])
                row.released = receiver
                receiver_index += 1
                completion.append(receiver)
    assert receiver_index == len(rows) and len(issued) == 8 * len(rows)
    return dict(last=receiver, peak=high, issued=issued, completion=completion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    previous = json.loads(frozen(spec, "admission_protocol"))
    groups = cohorts(source_rows(previous), spec["cohort_size"])
    result = []
    for cohort in groups:
        rows = [row["policies"][spec["tolerance"]]["prefix"]["choices"] for row in cohort]
        checked = []
        for config in product(spec["capacities"], spec["active_row_limit"], spec["ready_profiles"],
                              spec["codec_profiles"]):
            replay = {name: schedule(rows, *config, name) for name in ("reservation", "ordered_credit")}
            checked.append(dict(config=config, replay=replay))
        result.append(dict(keys=[row["labels"] for row in cohort], fixture=cohort[0]["fixture"], cases=checked))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Compared FIFO safe states over", len(result), "certified cohorts", flush=True)


if __name__ == "__main__":
    main()
