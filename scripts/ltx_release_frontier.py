"""Optimize FIFO service while preserving distinct future memory-release clocks."""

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
PROTOCOL = ROOT / "data/ltx-release-frontier-20261216/protocol.json"
WIDE = PAYLOAD[-1]


@dataclass(frozen=True)
class Trace:
    sizes: tuple
    arrivals: tuple
    duration: tuple
    vector: tuple

    @classmethod
    def from_codes(cls, codes, readiness, encode, decode):
        sizes = tuple(tuple(PAYLOAD[c] for c in row)+(0,) for row in codes)
        arrivals = tuple(tuple(release_profile(row, p, readiness) for p in range(len(values)))
                         for row, values in enumerate(sizes))
        duration = tuple(tuple(1 + encode*(0 < size < WIDE) for size in row) for row in sizes)
        vector = tuple(9 + decode*sum(code < 2 for code in row) for row in codes)
        return cls(sizes, arrivals, duration, vector)


@dataclass(frozen=True)
class Label:
    clock: int
    last_release: int
    issues: tuple


def dominates(first, second):
    return (first.clock <= second.clock and
            first.last_release <= max(second.clock, second.last_release))


class Service:
    def __init__(self, trace, capacity, mode):
        self.trace = trace
        self.capacity = capacity
        self.mode = mode
        self.complete = tuple(map(len, trace.sizes))
        self.start = (0,) * len(self.complete)
        self.stored = [tuple(sum(row[:p]) for p in range(len(row)+1)) for row in trace.sizes]
        ceilings = trace.sizes if mode == "all_sizes" else [
            tuple(WIDE if size else 0 for size in row) for row in trace.sizes]
        self.remaining = [tuple(sum(row[p:]) for p in range(len(row)+1)) for row in ceilings]
        self.guards = {}
        self.prefix_lengths = {}
        self.vector_work = tuple(sum(trace.vector[:i]) for i in range(len(self.complete)+1))

    def produced_prefix(self, counts):
        if counts not in self.prefix_lengths:
            self.prefix_lengths[counts] = next(
                (i for i, count in enumerate(counts) if count < self.complete[i]), len(counts))
        return self.prefix_lengths[counts]

    def future_releases(self, counts, label):
        prefix = self.produced_prefix(counts)
        total = self.vector_work[prefix]
        return tuple(max(label.clock, label.last_release-total+self.vector_work[i+1])
                     for i in range(prefix))

    def commit_allowed(self, counts, row, first_live):
        key = counts, row, first_live
        if key in self.guards:
            return self.guards[key]
        size = self.trace.sizes[row][counts[row]]
        proposed = WIDE if size and self.mode == "blind_bound" else size
        occupancy = sum(self.stored[i][counts[i]] for i in range(first_live, len(self.complete))) + proposed
        for i in range(first_live, len(self.complete)):
            after = counts[i] + (i == row)
            if occupancy + self.remaining[i][after] > self.capacity:
                self.guards[key] = False
                return False
            occupancy -= self.stored[i][counts[i]] + (proposed if i == row else 0)
        self.guards[key] = True
        return True

    def request(self, counts, label, row):
        position = counts[row]
        earliest = max(label.clock, self.trace.arrivals[row][position])
        releases = self.future_releases(counts, label)
        for start in (earliest, *(time for time in releases if time > earliest)):
            if self.commit_allowed(counts, row, sum(finish <= start for finish in releases)):
                return start
        return None

    def extend(self, counts, label, row, start):
        position = counts[row]
        finish = start + self.trace.duration[row][position]
        after = counts[:row] + (position+1,) + counts[row+1:]
        previous = self.produced_prefix(counts)
        added_service = self.vector_work[self.produced_prefix(after)] - self.vector_work[previous]
        last_release = label.last_release
        if added_service:
            last_release = max(finish, last_release) + added_service
        return after, Label(finish, last_release, label.issues+((row, position, start),))

    def choices(self, counts, label):
        for row in range(len(counts)):
            if counts[row] < self.complete[row] and (start := self.request(counts, label, row)) is not None:
                yield start, row

    def greedy(self):
        counts, label = self.start, Label(0, 0, ())
        while counts != self.complete:
            start, row = min(self.choices(counts, label))
            counts, label = self.extend(counts, label, row, start)
        return dict(last=label.last_release, issues=label.issues)

    def optimize(self, greedy, scalar=False):
        layer = {self.start: [Label(0, 0, ())]}
        widest = expanded = 0
        for _ in range(sum(self.complete)):
            following = {}
            widest = max(widest, max(map(len, layer.values())))
            expanded += sum(map(len, layer.values()))
            for counts, frontier in layer.items():
                for label in frontier:
                    for start, row in self.choices(counts, label):
                        after, candidate = self.extend(counts, label, row, start)
                        old = following.setdefault(after, [])
                        if scalar:
                            if not old or (candidate.clock, candidate.last_release, candidate.issues) < (
                                    old[0].clock, old[0].last_release, old[0].issues):
                                old[:] = [candidate]
                        elif not any(dominates(entry, candidate) for entry in old):
                            old[:] = [entry for entry in old if not dominates(candidate, entry)]
                            old.append(candidate)
            layer = following
        optimum = min(layer[self.complete], key=lambda label: label.last_release)
        result = dict(last=optimum.last_release, issues=optimum.issues,
                      largest_frontier=widest, expanded=expanded)
        if scalar and result["last"] > greedy["last"]:
            result = dict(greedy, largest_frontier=widest, expanded=expanded, used_greedy=True)
        return result


def compare(group, spec):
    codes = [row["policies"][spec["tolerance"]]["prefix"]["choices"] for row in group]
    settings = []
    for capacity, readiness in product(spec["capacities"], spec["readiness"]):
        trace = Trace.from_codes(codes, readiness, *spec["codec"])
        results = {}
        for mode in spec["modes"]:
            service = Service(trace, capacity, mode)
            greedy = service.greedy()
            results[mode] = dict(oldest=greedy, optimal=service.optimize(greedy),
                                 scalar=service.optimize(greedy, scalar=True))
        settings.append(dict(config=[capacity, readiness], results=results))
    return dict(keys=[row["labels"] for row in group], fixture=group[0]["fixture"], cases=settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent = json.loads(frozen(spec, "admission_protocol"))
    groups = cohorts(source_rows(parent), spec["cohort_size"])
    strata = {}
    for group in groups:
        key = (*group[0]["labels"][:2], group[0]["fixture"])
        strata.setdefault(key, []).append(group)
    result = [compare(group[:spec["rows"]], spec) for stratum in strata.values()
              for group in (stratum[0], stratum[-1])]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), groups=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Computed service release frontiers on", len(result), "groups", flush=True)


if __name__ == "__main__":
    main()
