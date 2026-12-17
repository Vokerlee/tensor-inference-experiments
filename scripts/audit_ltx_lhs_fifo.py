"""Audit finite operand credit and synthesize service from latency requirements."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import product
import json
from pathlib import Path

from audit_ltx_fast_matrix import TICK_SCALE, choose
from audit_ltx_issue_envelopes import admissible, read_parent
from ltx_banked_lowering_schedule import (
    MODES, RESULT_BYTES, ROOT, OrderedOperandDelivery, load, matrix_requests, matrix_trace, service,
)

MATRIX_UNITS = (1, 2, 10)
LINK_UNITS = (1, 2, 5, 10)
FIFO_SLOTS = (1, 4, 16)


def brute_finish(releases, durations, gates, transfer, slots):
    """Enumerate both idle and start decisions of link and consumer each tick."""
    n = len(releases)
    upper = max((*releases, *gates)) + n * transfer + sum(durations)
    states = {(0, 0, 0, 0)}
    for tick in range(upper + 1):
        next_states = set()
        for sent, consumed, link_end, core_end in states:
            if consumed == n and core_end <= tick:
                return tick
            acceptance = [False]
            available = sent - int(link_end > tick)
            if consumed < available and max(gates[consumed], core_end) <= tick:
                acceptance.append(True)
            for accept in acceptance:
                updated = consumed + accept
                core = tick + durations[consumed] if accept else max(tick, core_end)
                next_states.add((sent, updated, max(tick, link_end), core))
                if (sent < n and tick >= max(link_end, releases[sent])
                        and sent - updated < slots):
                    next_states.add((sent + 1, updated, tick + transfer, core))
        states = next_states
    raise AssertionError("The serial schedule should provide a finite upper bound.")


def controls():
    checked = 0
    for release, duration, gate, ticks, slots in product(
            product((0, 2), repeat=3), product((1, 3), repeat=3),
            ((0, 0, 0), (0, 6, 0), (4, 0, 9)), (1, 2), (1, 2, 3)):
        link = OrderedOperandDelivery(ticks, slots)
        finish = 0
        for prepared, work, ready in zip(release, duration, gate, strict=True):
            finish = link.accept(prepared, max(finish, ready)) + work
        assert finish == brute_finish(release, duration, gate, ticks, slots)
        checked += 1
    return checked


def inspect(ledger, local, normalized, reference):
    across = {"spatial": defaultdict(Counter), "norm": defaultdict(Counter)}
    for cut, records in (("spatial", local), ("norm", normalized)):
        for row in records:
            fits = admissible(cut if cut == "norm" else "local", row, 128)
            across[cut][row["operator"]][len(fits)] += 1

    operators = defaultdict(list)
    for row in ledger:
        operators[row["channels"], -(-row["outputs"] // 128)].append(row["operator"])

    records = []
    summary = defaultdict(Counter)
    identities = 0
    for shape, ids in sorted(operators.items()):
        panels = shape[1]
        cut_budgets = [("spatial", 2**14, 2**14), ("spatial", RESULT_BYTES, RESULT_BYTES)]
        if any(across["norm"][op] for op in ids):
            cut_budgets.append(("norm", RESULT_BYTES, RESULT_BYTES - 32 * panels * 512))
        for (cut, total, cap), issue, inverse, rhs in product(
                cut_budgets, MATRIX_UNITS, ("local", "external"), (0, 9)):
            def read(link=None, slots=1):
                return choose(ids[0], shape, cut, cap, 1, inverse, issue, rhs, reference,
                              lhs_ticks=link, lhs_slots=slots)

            ideal = read()
            assert read(0) == ideal
            identities += 1
            jointly_eligible = sum(across[cut][op][2] for op in ids)
            scenarios = {(link, slots): read(link, slots)
                         for link, slots in product(LINK_UNITS, FIFO_SLOTS)}
            for mode in MODES:
                for slots in FIFO_SLOTS:
                    series = [ideal[mode]["end"], *(scenarios[link, slots][mode]["end"] for link in LINK_UNITS)]
                    assert series == sorted(series)
                for link in LINK_UNITS:
                    series = [scenarios[link, slots][mode]["end"] for slots in FIFO_SLOTS]
                    assert series == sorted(series, reverse=True)
            label = f"{cut}/{total}/{inverse}/{issue}/{rhs}"
            operators_at_cut = [op for op in ids if across[cut][op]]
            envelopes = {}
            for mode in MODES:
                admissible_rates = {}
                for depth in FIFO_SLOTS:
                    intervals = [link for link in LINK_UNITS
                                 if 100 * scenarios[link, depth][mode]["end"] <= 105 * ideal[mode]["end"]]
                    admissible_rates[depth] = max(intervals, default=None)
                envelopes[mode] = admissible_rates
            for (link, slots), scenario in scenarios.items():
                direct, winograd = (scenario[mode]["end"] for mode in MODES)
                winner = "tie" if direct == winograd else MODES[int(winograd < direct)]
                row = summary[f"{label}/{link}/{slots}"]
                row[winner] += len(operators_at_cut)
                row[f"both/{winner}"] += jointly_eligible
                for mode in MODES:
                    if 100 * scenario[mode]["end"] <= 105 * ideal[mode]["end"]:
                        row[f"near_ideal/{mode}"] += len(operators_at_cut)
            records.append(dict(profile=label, shape=shape, operators=operators_at_cut,
                                jointly_eligible=jointly_eligible, ideal=ideal,
                                max_link_units_within_5_percent=envelopes,
                                schedules={f"{link}/{slots}": value
                                           for (link, slots), value in scenarios.items()}))
        matrix_trace.cache_clear()
        matrix_requests.cache_clear()
        service.cache_clear()
    return records, summary, identities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    normalized, references, banked_sha = read_parent()
    ledger, spatial, spatial_sha = load()
    assert (len(ledger["operators"]), len(spatial), len(normalized)) == (45, 232, 105)
    checks = controls()
    cases, summary, identities = inspect(ledger["operators"], spatial, normalized, references)
    for label, totals in sorted(summary.items()):
        cut = label.split("/")[0]
        assert sum(totals[mode] for mode in (*MODES, "tie")) == (20 if cut == "norm" else 45)
        if cut == "norm":
            assert sum(totals[f"both/{mode}"] for mode in (*MODES, "tie")) == 85
    report = dict(cases=cases, counts=summary, controls=checks, zero_link_checks=identities,
                  tick_scale=TICK_SCALE, banked_sha256=banked_sha, spatial_sha256=spatial_sha)
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"{checks} literal calendars, {identities} zero-link checks, {len(summary)} matched profiles.")


if __name__ == "__main__":
    main()
