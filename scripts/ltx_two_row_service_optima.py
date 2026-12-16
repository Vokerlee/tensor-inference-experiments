"""Optimize the serial producer interleaving for a two-row FIFO receiver."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ltx_late_vector_admission import PAYLOAD, cohorts, frozen, source_rows
from ltx_ordered_completion_credit import release_profile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-two-row-service-optima-20261216/protocol.json"
WIDE = PAYLOAD[-1]
PANELS = 8


@dataclass(frozen=True)
class Pair:
    sizes: tuple
    arrivals: tuple
    takes: tuple
    vector: tuple
    stored: tuple
    waiting: tuple

    @classmethod
    def from_codes(cls, codes, readiness, encode, decode):
        sizes = tuple(tuple(PAYLOAD[c] for c in row) + (0,) for row in codes)
        arrivals = tuple(tuple(release_profile(row, p, readiness) for p in range(PANELS))
                         for row in range(2))
        takes = tuple(tuple(1 + encode*(0 < size < WIDE) for size in row) for row in sizes)
        vector = tuple(9 + decode*sum(code < 2 for code in row) for row in codes)
        stored = tuple(tuple(sum(row[:p]) for p in range(PANELS + 1)) for row in sizes)
        waiting = tuple(tuple(sum(row[p:]) for p in range(PANELS + 1)) for row in sizes)
        return cls(sizes, arrivals, takes, vector, stored, waiting)


def admissible(pair, counts, row, active, capacity, mode):
    position = counts[row]
    size = pair.sizes[row][position]
    proposed = WIDE if mode == "blind_bound" and size else size
    occupancy = sum(pair.stored[i][counts[i]] for i in active) + proposed
    for i in active:
        waiting_from = counts[i] + (i == row)
        remaining = (pair.waiting[i][waiting_from] if mode == "all_sizes"
                     else WIDE*max(0, PANELS-1-waiting_from))
        if occupancy + remaining > capacity:
            return False
        occupancy -= pair.stored[i][counts[i]] + (proposed if i == row else 0)
    return True


def request(pair, counts, row, now, first_release, capacity, mode):
    """Earliest legal producer start for this choice and fixed prefixes."""
    position = counts[row]
    start = max(now, pair.arrivals[row][position])
    active = (0, 1) if first_release is None or start < first_release else (1,)
    if admissible(pair, counts, row, active, capacity, mode):
        return start
    if first_release is not None and start < first_release:
        if admissible(pair, counts, row, (1,), capacity, mode):
            return first_release
    return None


def best_schedule(pair, capacity, mode):
    """Use earliest-prefix DP before the first row's last issue, then append the tail."""
    best = {(0, 0): (0, ())}
    answer = None
    for first in range(PANELS):
        for second in range(PANELS + 1):
            counts = first, second
            if counts not in best:
                continue
            now, history = best[counts]
            for row, position in enumerate(counts):
                if position == PANELS:
                    continue
                start = request(pair, counts, row, now, None, capacity, mode)
                if start is None:
                    continue
                finish = start + pair.takes[row][position]
                suffix = history + ((row, position, start),)
                after = (first+1, second) if row == 0 else (first, second+1)
                if after[0] < PANELS:
                    proposal = finish, suffix
                    if after not in best or proposal < best[after]:
                        best[after] = proposal
                    continue
                first_release = finish + pair.vector[0]
                for panel in range(second, PANELS):
                    start = request(pair, (PANELS, panel), 1, finish, first_release, capacity, mode)
                    assert start is not None
                    suffix += ((1, panel, start),)
                    finish = start + pair.takes[1][panel]
                proposal = max(finish, first_release) + pair.vector[1], suffix
                if answer is None or proposal < answer:
                    answer = proposal
    assert answer is not None
    return dict(last=answer[0], issues=answer[1])


def oldest_first(pair, capacity, mode):
    counts = [0, 0]
    now = 0
    release = None
    issues = []
    while counts != [PANELS, PANELS]:
        options = [(start, row) for row in range(2) if counts[row] < PANELS and
                   (start := request(pair, counts, row, now, release, capacity, mode)) is not None]
        start, row = min(options)
        panel = counts[row]
        now = start + pair.takes[row][panel]
        counts[row] += 1
        issues.append([row, panel, start])
        if row == 0 and counts[0] == PANELS:
            release = now + pair.vector[0]
    return dict(last=max(now, release) + pair.vector[1], issues=issues)


def compare(records, spec):
    codes = [row["policies"][spec["tolerance"]]["prefix"]["choices"] for row in records]
    settings = []
    for capacity, readiness in product(spec["capacities"], spec["readiness"]):
        pair = Pair.from_codes(codes, readiness, *spec["codec"])
        settings.append(dict(config=[capacity, readiness], results={
            mode: dict(optimal=best_schedule(pair, capacity, mode), oldest=oldest_first(pair, capacity, mode))
            for mode in spec["modes"]}))
    return dict(keys=[row["labels"] for row in records], fixture=records[0]["fixture"], cases=settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent = json.loads(frozen(spec, "admission_protocol"))
    groups = cohorts(source_rows(parent), spec["cohort_size"])
    result = [compare(group[offset:offset+2], spec) for group in groups
              for offset in (0, len(group)-2)]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), pairs=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Computed two-row optimal service on", len(result), "pairs", flush=True)


if __name__ == "__main__":
    main()
