"""Audit calendar permissions, matrix-to-result dependencies and recurring credits."""

import argparse
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_supported_release_service import inverse, release_gate, tasks
from conv_arbitrated_link import MODES, PATTERNS, PROTOCOL, cases


@lru_cache(maxsize=None)
def tick_offset(calendar, direction):
    return (0,) if calendar == "separate" else tuple(index for index, value in enumerate(calendar) if value == direction)


def transfer(event, count, kind, calendar, ticks):
    first = -(-event // ticks)
    period = 1 if calendar == "separate" else len(calendar)
    allowed = tick_offset(calendar, kind)
    batch, phase = divmod(first, period)
    ordinal = batch * len(allowed) + bisect_left(allowed, phase)
    batch, part = divmod(ordinal + count - 1, len(allowed))
    last = batch * period + allowed[part]
    assert last >= first
    return (last + 1) * ticks


def replay(state, operations, mode, setting, protocol):
    calendar, token, capacity, rate = setting
    latency, spacing, pipeline, issue, prepare, invert = rate
    bank, transform, launch, history, sent, drained, matrix, internal, pending, outbound, vector, sink, raw, leases = state
    inputs = protocol["raw_slots"]
    input_credit = raw[0] if len(raw) == inputs else 0
    bank = max(input_credit, bank) + 32
    ready = bank if mode == "direct" else max(bank, transform) + prepare
    transform = transform if mode == "direct" else ready
    positions = [0] * 16
    returned = []
    cut_credit = ready
    leases = list(leases)
    uses, staged, reserved = list(drained), list(history), list(pending)
    boundary = True
    for label, amount, conversions, has_output in operations:
        if boundary:
            requested = 512 if mode == "direct" else 10240
            cut_credit = max(cut_credit, release_gate(leases, capacity, requested))
            assert requested + sum(size for end, size in leases if end > max(cut_credit, matrix)) <= capacity
        for _ in range(conversions):
            credit_available = staged[-pipeline] if len(staged) >= pipeline else 0
            launch = max(launch + spacing if launch >= 0 else 0, ready, credit_available)
            staged.append(max(launch + latency, matrix, staged[-1] if staged else 0))
        ingress_release = max(cut_credit, staged[-1] if staged else 0)
        for index in range(amount):
            prior_slot = uses[-protocol["lhs_slots"]] if len(uses) >= protocol["lhs_slots"] else 0
            sent = transfer(max(ingress_release, prior_slot, sent), 1, "F", calendar, token)
            output_credit = 0
            if has_output and index == amount - 1 and len(reserved) >= protocol["pending_slots"]:
                output_credit = reserved[-protocol["pending_slots"]]
            entered = max(matrix, sent, output_credit)
            uses.append(entered)
            matrix = entered + issue
        if has_output:
            if mode == "local":
                internal = max(matrix, internal) + protocol["local_plane_ticks"]
                positions[label] = internal
                reserved.append(internal)
            else:
                outbound = transfer(max(matrix, outbound), 2, "R", calendar, token)
                reserved.append(outbound)
                if mode == "direct":
                    vector = max(vector, outbound) + 2
                    returned.append(vector)
                    leases.append((vector, 512))
                else:
                    positions[label] = outbound
        boundary = mode == "direct" and has_output
    if mode != "direct":
        base = min(vector, *positions)
        outputs, live = inverse(tuple(value - base for value in positions), vector - base,
                                invert // 24, "stream_precise")
        vector = outputs[-1] + base
        releases = [(time + base, size) for time, size in live]
        for ready_out in (value + base for value in outputs):
            if mode == "local":
                releases.remove((ready_out, 512))
                outbound = transfer(max(outbound, ready_out), 2, "R", calendar, token)
                releases.append((outbound, 512))
                returned.append(outbound)
            else:
                returned.append(ready_out)
        leases = sorted([*leases, *releases])
    assert len(returned) == 4 and returned[-1] >= sink
    updated = (bank, transform, launch, tuple(staged[-pipeline:]), sent, tuple(uses[-protocol["lhs_slots"]:]),
               matrix, internal, tuple(reserved[-protocol["pending_slots"]:]), outbound, vector, returned[-1],
               (*raw, matrix)[-inputs:], tuple(event for event in leases if event[0] > bank))
    return updated, returned


def boundary(state, setting):
    bank, transform, launch, history, sent, uses, matrix, internal, pending, outbound, vector, sink, raw, leases = state
    calendar, token, _, rate = setting
    interval = token * (len(calendar) if calendar != "separate" else 1)
    fixed = (transform, sent, matrix, internal, outbound, vector, sink)
    abs_clocks = [max(0, stamp - bank) for stamp in fixed]
    credits = [tuple(max(0, stamp - bank) for stamp in clock) for clock in (history, uses, pending, raw)]
    return (bank % interval, max(0, launch + rate[1] - bank) if launch >= 0 else 0, tuple(abs_clocks),
            tuple(credits), tuple((stamp - bank, size) for stamp, size in leases))


def ledger(operations, pattern, settings, spec):
    calendar, token, _, rate = settings
    requests = sum(amount for trace in operations for _, amount, _, _ in trace)
    results = sum(16 if mode == "external" else 4 for mode in pattern)
    if calendar == "separate":
        feed, retires = requests * token, results * 2 * token
    else:
        feed, retires = (Fraction(work * len(calendar) * token, len(tick_offset(calendar, kind)))
                         for work, kind in ((requests, "F"), (2 * results, "R")))
    count = len(pattern) - pattern.count("direct")
    work = {"lhs": feed, "egress": retires, "matrix": requests * rate[3],
            "local_plane": spec["local_plane_ticks"] * 16 * pattern.count("local"),
            "vector": count * rate[5] + 8 * len(pattern), "bank": 32 * len(pattern),
            "transform": count * rate[4]}
    lower = max(work.values())
    return lower, [key for key, value in work.items() if value == lower]


def audit(group, pattern, settings, protocol, record):
    path = [tasks(item, "joint" if mode == "direct" else "winograd", "site_first")
            for item, mode in zip(group, pattern, strict=True)]
    lower, resources = ledger(path, pattern, settings, protocol)
    assert lower == Fraction(*record["floor"]) and resources == record["floor_resources"]
    first, last = record["repeat"]
    assert 0 < first < last <= protocol["max_periods"]
    state = (0, 0, -1, (), 0, (), 0, 0, (), 0, 0, 0, (), ())
    checkpoint = None
    for period in range(1, last + 1):
        outputs = []
        for operations, mode in zip(path, pattern, strict=True):
            state, returned = replay(state, operations, mode, settings, protocol)
            outputs.append(returned)
        if period == 1:
            assert outputs == record["first"]
        if period == first:
            checkpoint = boundary(state, settings), state[0], state[11]
    end = boundary(state, settings)
    assert checkpoint[0] == end
    assert state[0] - checkpoint[1] == state[11] - checkpoint[2]
    assert Fraction(state[0] - checkpoint[1], last - first) == Fraction(*record["drift"]) >= lower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    previous = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert previous["protocol_sha256"] == sha256(raw).hexdigest()
    checked = 0
    totals = Counter()
    for (group, settings), stored in zip(cases(protocol), previous["cases"], strict=True):
        calendar = settings[0]
        assert stored["key"] == [row["key"] for row in group] and stored["family"] == group[0]["family"]
        assert stored["setting"] == [*settings[:3], list(settings[3])]
        for pattern, record in zip(PATTERNS, stored["paths"], strict=True):
            audit(group, pattern, settings, protocol, record)
            checked += 1
        rates = [Fraction(*path["drift"]) for path in stored["paths"]]
        for index, candidate in enumerate(MODES[1:], start=1):
            comparison = {True: candidate, False: "direct"}[rates[index] < rates[0]] if rates[index] != rates[0] else "tie"
            totals[f"{calendar}/{candidate}/{comparison}"] += 1
        totals[f"{calendar}/mixed_tops_pure"] += min(rates[3:]) < min(rates[:3])
    assert totals == previous["totals"]
    report = {"counts": {"service_settings": len(previous["cases"]), "verified_paths": checked}, "totals": totals}
    (target / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
