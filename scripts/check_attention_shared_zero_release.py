"""Price exact V release against fixed eager P/V on a shared matrix."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import Calendar, PRIORITIES, ceil_div


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-attention-rank-reader-retention/result.json"
QUERIES = 4
VALUE_WIDTH = 64
WORD = 4
PORT = 256
SCORE_LANES = 128
ISSUE = 4
SWITCH = 8
ACCUMULATORS = QUERIES * VALUE_WIDTH * WORD


class Trace(Calendar):
    def __init__(self):
        super().__init__(PORT, PORT, PORT)
        self.rates.update(write=PORT, value=PORT, argument=PORT, clock=1)

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.times = tuple(zip(started, finished, strict=True))


@dataclass(frozen=True)
class Profile:
    ports: str
    intake: str
    phase: str
    argument_slots: int


PROFILES = tuple(
    Profile(ports, intake, phase, slots)
    for ports, intake, phase in (
        ("shared", "paced", "overlap"), ("split", "paced", "overlap"),
        ("shared", "elastic", "overlap"), ("shared", "paced", "after_land"),
    )
    for slots in (1, 2)
)


def graph(sizes, profile, window, zero, *, observation, delayed=False):
    cal = Trace()
    offers = []
    for size in sizes:
        previous = offers[-1] if offers else None
        if previous is None:
            current = cal.add("clock", 0, "source_start", ticks=0)
        else:
            current = cal.add("clock", 0, "next_source", previous, ticks=ceil_div(sizes[len(offers)-1], PORT))
        offers.append(current)
    source_end = cal.add("clock", 0, "source_end", offers[-1], ticks=ceil_div(sizes[-1], PORT))
    qk = source_end if profile.phase == "after_land" else None
    for _ in sizes:
        qk = cal.add("matrix", 0, "qk", qk, ticks=QUERIES * ISSUE)
    scalar = cal.add("vector", 0, "row_max_and_sum", qk,
                     ticks=ceil_div(2 * QUERIES * sum(sizes) // (VALUE_WIDTH * WORD), SCORE_LANES))
    context = cal.add("matrix", 0, "switch_to_pv", qk, ticks=SWITCH)
    p = scalar
    gates = []
    for size in sizes:
        lanes = size // (VALUE_WIDTH * WORD)
        p = cal.add("vector", 0, "normalized_p", p, ticks=ceil_div(lanes * QUERIES, SCORE_LANES))
        if observation:
            p = cal.add("vector", 0, "zero_support", p, ticks=1)
        gates.append(p)

    drops = set(zero)
    writes, releases = [], []
    pv = context
    slot_retirement = [None] * profile.argument_slots
    next_slot = 0
    prev_write = None
    budget = len(sizes) if profile.intake == "paced" else window
    writer = "value" if profile.ports == "shared" else "write"
    if delayed:
        assert profile.intake == "paced"
        for i, size in enumerate(sizes):
            prev_write = cal.add(writer, size, "value_write", offers[i], prev_write)
            writes.append(prev_write)
    for i, size in enumerate(sizes):
        if delayed:
            store = writes[i]
        else:
            pin = releases[i-budget] if i >= budget else None
            store = cal.add(writer, size, "value_write", offers[i], prev_write, pin)
            prev_write = store
            writes.append(store)
        if i in drops:
            # Unknown until its own P packet has been checked. The
            # original producer still writes all bytes in this control.
            release = cal.join(store, gates[i])
        else:
            p_bytes = (size // (VALUE_WIDTH * WORD)) * QUERIES * WORD
            slot = next_slot % profile.argument_slots
            packet = cal.add("argument", p_bytes, "p_read", gates[i], slot_retirement[slot])
            v = cal.add("value", size, "v_read", packet, store, writes[-1] if delayed else None)
            cal.exclusive_accesses[v] = ("argument",)
            key_count = size // (VALUE_WIDTH * WORD)
            pv = cal.add("matrix", 0, "pv", v, pv, ticks=QUERIES * ISSUE * ceil_div(key_count, 64))
            slot_retirement[slot] = pv
            next_slot += 1
            release = v
        releases.append(release)

    row = cal.add("vector", QUERIES * VALUE_WIDTH * WORD, "row_ready", pv, *gates, *releases)
    return cal, offers, writes, releases, gates, row


def execute(sizes, profile, window, zero, policy, *, observation=False, delayed=False):
    cal, offers, writes, releases, gates, row = graph(
        sizes, profile, window, zero, observation=observation, delayed=delayed)
    result = cal.simulate(policy)
    trace = cal.times
    backlog = max(trace[w][0] - trace[o][1] for w, o in zip(writes, offers, strict=True))
    events = [(trace[w][0], 1, size) for w, size in zip(writes, sizes, strict=True)]
    events += [(trace[r][1], 0, -size) for r, size in zip(releases, sizes, strict=True)]
    live = peak = 0
    for _, _, change in sorted(events):
        live += change
        assert live >= 0
        peak = max(peak, live)
    assert live == 0 and result["finish"] == trace[row][1]
    return dict(
        finish=result["finish"], peak=peak + ACCUMULATORS + (ceil_div(len(sizes), 8) if observation else 0),
        argument=profile.argument_slots * (max(sizes) + QUERIES * keys_per_window(sizes) * WORD), backlog=backlog,
        valid=profile.intake != "paced" or not backlog, policy=policy, window=window, delayed=delayed,
        first_p=trace[gates[0]][1], end_p=trace[gates[-1]][1], matrix=result["service_by_resource"]["matrix"],
        input_end=trace[writes[-1]][1],
    ), [(task[:3], s, e) for task, (s, e) in zip(cal.tasks, trace, strict=True)], [trace[g][1] for g in gates]


def keys_per_window(sizes):
    return max(sizes) // (VALUE_WIDTH * WORD)


def fixed_controls(sizes, profile):
    n = len(sizes)
    windows = (n,) if profile.intake == "paced" else range(1, n + 1)
    rows = [execute(sizes, profile, w, (), p)[0] for w in windows for p in PRIORITIES]
    if profile.intake == "paced":
        rows.extend(execute(sizes, profile, n, (), p, delayed=True)[0] for p in PRIORITIES)
    valid = [row for row in rows if row["valid"]]
    return sorted(valid, key=lambda row: (row["finish"], row["peak"], row["window"], row["policy"]))


def evaluate(case, profile):
    sizes = case["bytes"]
    fixed = fixed_controls(sizes, profile)
    baseline = fixed[0]
    zero = sorted(set(range(len(sizes))) - set(case["dense_used"]))
    # Freeze the fixed winner's window for elastic intake. Protect
    # unconditional paced writes by deferring shared-port reads.
    # FIFO avoids using future zero results to rank earlier work.
    delayed = profile.intake == "paced" and profile.ports == "shared"
    window = baseline["window"]
    actual, trace, gates = execute(sizes, profile, window, zero, "fifo", observation=True, delayed=delayed)
    for position in zero:
        _, history, times = execute(sizes, profile, window, set(zero) - {position},
                                          "fifo", observation=True, delayed=delayed)
        gate = gates[position]
        assert gate == times[position]
        def before(events):
            return [(task, s, min(e, gate)) for task, s, e in events if s < gate]
        assert before(trace) == before(history)
    matched = [row for row in fixed if row["finish"] <= actual["finish"]]
    lowest = min(matched, key=lambda row: (row["peak"], row["finish"])) if matched else None
    return dict(head=case["head"], profile=profile.__dict__, zero=zero,
                fastest_fixed=baseline, matched_static=lowest, adaptive=actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = PARENT.read_bytes()
    archived = json.loads(payload)["records"]
    cases = [row for row in archived if row["head"][0] == 512 and
             (row["head"][1] == 0 or row["head"][1:] == [5, 0])]
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(payload).hexdigest(),
                                          rows=[evaluate(case, profile) for case in cases for profile in PROFILES]),
                                      separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
