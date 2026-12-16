"""Price speculative panel sizing in the late-vector FIFO service model."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ltx_late_vector_admission import PAYLOAD, cohorts, frozen, source_rows
from ltx_ordered_completion_credit import Row, release_profile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-paid-size-observation-20261216/protocol.json"


@dataclass(frozen=True)
class Policy:
    name: str
    scratch: int = 0
    scan: int = 0
    copy: int = 0


def limits(active, capacity):
    """Thresholds for individual writes calculated against the current FIFO cuts."""
    live = sum(row.stored for row in active)
    result = {}
    suffix = live
    older_limit = 256
    for row in active:
        result[row.index] = 0 if row.panels == 7 else older_limit
        older_limit = min(older_limit, capacity - suffix - row.remaining)
        assert older_limit >= 0
        suffix -= row.stored
    return result, live


def next_event(active, now, availability):
    releases = [row.released for row in active if row.released is not None and row.released > now]
    arrivals = [time for row in active if row.produced is None
                if (time := release_profile(row.index, row.panels, availability)) > now]
    assert releases or arrivals
    return min(releases + arrivals)


def payload(rows, row):
    return PAYLOAD[rows[row.index][row.panels]] if row.panels < 7 else 0


def schedule(rows, capacity, window, availability, codec, policy):
    enc, dec = codec
    active, actions, completion, discarded = [], [], [], set()
    entrant = receiver_index = producer = receiver = high = 0
    while entrant < len(rows) or any(row.produced is None for row in active):
        active = [row for row in active if row.released is None or row.released > producer]
        while entrant < len(rows) and len(active) < window:
            active.append(Row(entrant))
            entrant += 1
        thresholds, live = limits(active, capacity)
        ready = [row for row in active if row.produced is None and
                 release_profile(row.index, row.panels, availability) <= producer]
        accepted = next((row for row in ready if row.panels == 7 or
                         (payload(rows, row) if policy.name == "oracle" else 256) <= thresholds[row.index]), None)
        staged = False
        if accepted is None:
            wake = next_event(active, producer, availability)
            if policy.name in ("probe", "bounded_idle"):
                room = capacity - live - policy.scratch
                staged_limit = {row.index: min(thresholds[row.index], room) for row in ready}
                candidate = next((row for row in ready if staged_limit[row.index] >= PAYLOAD[0]
                                  and (row.index, row.panels) not in discarded), None)
                fits = producer + 1 + policy.scan + enc + policy.copy <= wake
                if candidate is not None and (policy.name == "probe" or fits):
                    size = payload(rows, candidate)
                    success = size <= staged_limit[candidate.index]
                    end = producer + 1 + policy.scan
                    high = max(high, live + policy.scratch + (size if success else 0))
                    if success:
                        accepted = candidate
                        staged = True
                    else:
                        discarded.add((candidate.index, candidate.panels))
                        actions.append([candidate.index, candidate.panels, producer, end, "discard"])
                        producer = end
                        continue
            if accepted is None:
                producer = wake
                continue
        position = accepted.panels
        start = producer
        size = payload(rows, accepted)
        producer += 1 + (enc if 0 < size < 256 else 0)
        if staged:
            producer += policy.scan + policy.copy
        accepted.panels += 1
        accepted.stored += size
        high = max(high, sum(row.stored for row in active if row.released is None or row.released > producer))
        assert high <= capacity
        actions.append([accepted.index, position, start, producer, "staged" if staged else "direct"])
        if position == 7:
            accepted.produced = producer
            for row in active:
                if row.index < receiver_index:
                    continue
                if row.produced is None:
                    break
                assert row.index == receiver_index
                receiver = max(receiver, row.produced) + 9 + dec * sum(code < 2 for code in rows[row.index])
                row.released = receiver
                receiver_index += 1
                completion.append(receiver)
    assert receiver_index == len(rows)
    return dict(last=receiver, peak=high, actions=actions, completion=completion)


def policies(spec):
    result = [Policy("blind"), Policy("oracle")]
    for values in spec["scratch_scan_copy"]:
        result.extend(Policy(name, *values) for name in ("probe", "bounded_idle"))
    return result


def compare(group, spec):
    rows = [row["policies"][spec["tolerance"]]["prefix"]["choices"] for row in group]
    settings = []
    for capacity, window, availability in product(spec["capacities"], spec["active_row_limit"], spec["ready_profiles"]):
        replays = [schedule(rows, capacity, window, availability, spec["codec"], policy) for policy in policies(spec)]
        settings.append(dict(config=[capacity, window, availability], replays=replays))
    return dict(keys=[row["labels"] for row in group], fixture=group[0]["fixture"], cases=settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent = json.loads(frozen(spec, "admission_protocol"))
    groups = cohorts(source_rows(parent), spec["cohort_size"])
    result = [compare(group, spec) for group in groups]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Computed paid size observation on", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
