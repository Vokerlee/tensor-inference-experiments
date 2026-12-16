"""Sweep exact receiver tolerances over the frozen mixed GEMM timing grid."""

import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from conv_credit_cycle_bound import ROOT, encode
from gemm_dual_receiver import replay
from gemm_heterogeneous_receiver import load_inputs as receiver_inputs


PROTOCOL = ROOT / "data/gemm-projection-tolerance-sweep-20261216/protocol.json"
POLICIES = ("axis", "directional", "directional_priced")


def load_inputs(raw):
    spec = json.loads(raw)
    inherited = (ROOT / spec["parent_protocol"]).read_bytes()
    assert sha256(inherited).hexdigest() == spec["parent_protocol_sha256"]
    receiver, parent, _ = receiver_inputs(inherited)
    evidence = ROOT / spec["parent_evidence"]
    assert sha256(evidence.read_bytes()).hexdigest() == spec["parent_evidence_sha256"]
    with ZipFile(evidence) as archive:
        old = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert old["protocol_sha256"] == spec["parent_protocol_sha256"]
    return receiver, parent, old


def required_tolerance(action, received, epsilon):
    narrow, observed, early = action
    bounds = [(max(a, -b, 0), max(-x, y)) for (a, b), (x, y) in received]
    reference = epsilon + sum(lo for i, (lo, _) in enumerate(bounds) if early & (1 << i))
    error, tolerance = 0, Fraction(0)
    for i, (lo, hi) in enumerate(bounds):
        bit = 1 << i
        if (observed ^ early) & bit:
            reference += lo
        if narrow & bit:
            error += hi
            tolerance = max(tolerance, Fraction(error, reference))
    return tolerance


def entries(case, receiver):
    epsilon = 1 << receiver["projection_epsilon_power"]
    maximum = Fraction(1, receiver["projection_tolerance_denominator"])
    events = {name: defaultdict(list) for name in ("axis", "directional")}
    tables = []
    assert case["menus"]["axis"] == case["menus"]["directional"]
    for action in case["menus"]["directional"]:
        values = [required_tolerance(action, (tile[index] for tile in case["boxes"]), epsilon)
                  for index in range(2)]
        assert 0 <= values[1] <= values[0] <= maximum
        for kind, value in zip(events, values, strict=True):
            events[kind][value].append(tuple(action))
        tables.append([action, *(encode(value) for value in values)])
    points = sorted({Fraction(0), maximum, *events["axis"], *events["directional"]})
    return events, points, tables


class Store:
    def __init__(self, rows, slots, parent, receiver):
        self.rows = {tuple(row["action"]): row for row in rows}
        self.slots = slots
        self.parent = parent
        self.receiver = receiver
        self.added = []

    def lower(self, action):
        row = self.rows[action]
        return max(row["link"], Fraction(*row["ratio"]))

    def witness(self, action, calendar):
        row = self.rows[action]
        if not row["witnesses"]:
            replay(row, self.slots, self.parent, self.receiver)
            self.added.append(dict(action=action, witnesses=row["witnesses"]))
        return row["witnesses"][calendar]


class Frontier:
    def __init__(self, store, calendar):
        self.store = store
        self.calendar = calendar
        self.low = None
        self.best = None

    def extend(self, candidates):
        for lower, action in sorted((self.store.lower(action), action) for action in candidates):
            if self.low is None or lower < self.low:
                self.low = lower
            if self.best is not None and lower >= self.best[0]:
                break
            witness = self.store.witness(action, self.calendar)
            if witness is not None:
                period = Fraction(witness["period"], witness["patterns"])
                if self.best is None or period < self.best[0]:
                    self.best = period, action
        return {
            "lower": encode(self.low),
            "attained": None if self.best is None else encode(self.best[0]),
            "action": None if self.best is None else self.best[1],
        }


def sweep(case, receiver, calendars, stores):
    events, points, table = entries(case, receiver)
    choices = {"axis": "axis", "directional": "directional", "directional_priced": "directional"}
    state = [{name: Frontier(stores[name], calendar) for name in POLICIES} for calendar in calendars]
    sizes = {name: 0 for name in events}
    frontier = []
    for point in points:
        for name in events:
            sizes[name] += len(events[name][point])
        service = {}
        for calendar, curves in zip(calendars, state, strict=True):
            service[calendar] = {name: curves[name].extend(events[source][point]) for name, source in choices.items()}
        frontier.append(dict(tolerance=encode(point), sizes=dict(sizes), service=service))
    return dict(bits=case["bits"], thresholds=table, frontier=frontier)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    receiver, parent, old = load_inputs(raw)
    settings, = (row for row in old["hardware"] if row["slots"][0] == args.frames)
    slots = settings["slots"]
    priced = dict(parent, service=dict(parent["service"],
                  observation=parent["service"]["observation"] + receiver["extra_directional_ticks"]))
    equal = Store(settings["equal_cost"], slots, parent, receiver)
    higher = Store(settings["priced"], slots, priced, receiver)
    stores = {"axis": equal, "directional": equal, "directional_priced": higher}
    calendars = parent["replay"]["calendars"]
    cohorts = [dict(keys=group["keys"], family=group["family"],
                    cases=[sweep(case, receiver, calendars, stores) for case in group["cases"]])
               for group in old["cohorts"]]
    result = dict(protocol_sha256=sha256(raw).hexdigest(), slots=slots, cohorts=cohorts,
                  replays=dict(equal_cost=equal.added, priced=higher.added))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"frames-{args.frames}.json.gz"
    with path.open("xb") as target:
        target.write(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"frames": args.frames, "new_equal_cost_replays": len(equal.added),
                      "new_priced_replays": len(higher.added)}), flush=True)


if __name__ == "__main__":
    main()
