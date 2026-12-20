"""Audit bank-local static output reassignment with an added residual skip reader."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from sana_residual_bank_last_read import ROOT, WORD, bank_map, calendars
from verify_sana_relative_capacity import recycled_addresses


SOURCE = ROOT / "reports/statistics/2026-12-20-route-evidence-binding/result.json"
FANOUT = ROOT / "reports/statistics/2026-12-20-shared-original-capture/result-sana.json"
BASE = ROOT / "reports/statistics/2026-12-20-sana-residual-bank-last-read/result.json"
BUDGETS = (5632, 5888)
DEADLINE = 32


def footprint(row):
    return sum(row["per_bank_bytes"]) + row["pending_vector_bytes"] + 2 * WORD


def audit(row, panel, release):
    stripe = bank_map(row["banks"], row["input_striping"])
    capacity = [n // WORD for n in row["per_bank_bytes"]]
    cells = [dict() for _ in capacity]
    source = {}
    output = {}
    last = {}
    previous = {}
    for i, bank in enumerate(stripe):
        address = len(cells[bank])
        cells[bank][address] = ("skip", i)
        source[i] = (bank, address)
        previous[i] = last.get(bank)
        last[bank] = i
    staged = set()
    joined = set()
    delayed = panel is None
    drained = 0
    leases = []
    late_tick = None
    spare = {b: len(cells[b]) for b in range(len(cells))}
    for tick, actions in enumerate(row["events"]):
        used = set()
        for kind, i in actions:
            bank = stripe[i]
            assert bank not in used
            used.add(bank)
            if kind in ("read", "late_skip"):
                assert i in source
                _, address = source[i]
                assert cells[bank][address] == ("skip", i)
                if kind == "late_skip":
                    assert i == panel and not delayed and tick >= release
                    delayed = True
                    late_tick = tick
                else:
                    staged.add(i)
                    joined.add(i)
                if i in joined and (i != panel or delayed):
                    del cells[bank][address]
                    del source[i]
                    leases.append((bank, address, tick, i))
            elif kind == "write":
                staged.remove(i)
                mode = row["reuse"]
                if mode == "previous":
                    prev = previous[i]
                    address = spare[bank] if prev is None else stripe[:prev].count(bank)
                else:
                    address = next(a for a in range(capacity[bank]) if a not in cells[bank])
                assert 0 <= address < capacity[bank] and address not in cells[bank]
                cells[bank][address] = ("output", i)
                output[i] = (bank, address)
            else:
                assert kind == "drain" and i in output
                _, address = output.pop(i)
                assert cells[bank].pop(address) == ("output", i)
                drained += 1
        assert len(staged) * WORD <= row["pending_vector_bytes"]
    assert delayed and drained == len(stripe) and not source and not any(cells)
    return dict(last_skip_reads=leases, late_tick=late_tick)


def candidates(panel, release, mode, budget, deadline, late_deadline):
    original = None if panel is None else (panel, release)
    for stripe, staging in product(("stream", "panel", "same"), (1, 2)):
        bank = bank_map(2, stripe)
        count = (bank.count(0), bank.count(1))
        spare = budget // WORD - len(bank) - staging - 2
        if spare < 0:
            continue
        for n in range(spare + 1):
            words = (count[0] + n, count[1] + spare - n)
            if mode == "previous" and any(count[b] and words[b] == count[b] for b in range(2)):
                continue
            row = calendars(2, (stripe, stripe, 0), False, 1, True, staging, 2,
                            optional_skip_read=original, address_plan=(words, mode), deadline=deadline,
                            late_deadline=late_deadline)
            if row["feasible"]:
                row["reuse"] = mode
                assert footprint(row) == budget
                yield dict(**row, audit=audit(row, panel, release))


def best(panel, release, mode, budget, limit=96, late_deadline=None):
    rows = candidates(panel, release, mode, budget, limit, late_deadline)
    return min(rows, key=lambda r: (r["ticks"], r["audit"]["late_tick"] or 0), default=None)


def original_methods(panel, release, budget, late_deadline, *, limit=96):
    best = {}
    for mode, stripe, staging, slot in product(("delay", "copy", "fanout"),
                                                ("stream", "panel", "same"), (1, 2), (False, True)):
        if mode == "delay" and slot or (len(bank_map(2, stripe)) + staging + 2 + slot) * WORD > budget:
            continue
        row = calendars(2, (stripe, stripe, 0), True, 1, True, staging, 2,
                        optional_skip_read=(panel, release), skip_capture=None if mode == "delay" else mode,
                        capture_slot=slot, deadline=limit, late_deadline=late_deadline)
        if row["feasible"] and (mode not in best or row["ticks"] < best[mode]["ticks"]):
            best[mode] = row
    return best


def separate(panel, release, late_deadline):
    best = None
    for incoming, outgoing, phase, stage in product(("same", "panel", "stream"),
                                                    ("same", "panel", "stream"), (0, 1), (1, 2)):
        row = calendars(2, (incoming, outgoing, phase), False, 1, True, stage, 2,
                        optional_skip_read=(panel, release), deadline=96, late_deadline=late_deadline)
        if row["feasible"] and (best is None or (row["ticks"], footprint(row)) < (best["ticks"], footprint(best))):
            best = row
    return best


def run():
    native = json.loads(BASE.read_bytes())
    original = next(row for row in native["plans"] if row["banks"] == 2 and row["interval"] == 1
                    and row["drains"] and row["queue_limit"] == 2 and row["stages"] == 2
                    and row["alias"] and row["input_striping"] == "stream")
    assert original["ticks"] == DEADLINE
    policy = recycled_addresses(original, original["events"])
    assert policy["addressed_bytes"] == 20 * WORD
    previous = best(None, 0, "previous", 6144, DEADLINE)
    pool = best(None, 0, "pool", BUDGETS[0], DEADLINE)
    assert previous["ticks"] == pool["ticks"] == DEADLINE

    old, tapped = SOURCE.read_bytes(), FANOUT.read_bytes()
    reference = json.loads(old)["sana"]
    related = {(r["panel"], r["release"]): r for r in json.loads(tapped)["cases"]}
    cases = []
    for case in reference["cases"]:
        panel, release = case["panel"], case["extra_reader_release"]
        menus = {}
        for budget in BUDGETS:
            menu = related[panel, release]["menus"][str(budget)]
            pooled = best(panel, release, "pool", budget)
            preceded = best(panel, release, "previous", budget)
            menus[budget] = dict(pool=pooled, previous=preceded,
                                 prior={k: v["ticks"] if v else None for k, v in menu.items()})
            if budget == BUDGETS[0]:
                original_delay = None if case["alias"] is None else case["alias"]["ticks"]
                assert menus[budget]["prior"]["delay"] == original_delay
        prompt = {}
        for latest in (release, release + 1):
            compared = {}
            for budget in BUDGETS:
                compared[budget] = dict(
                    pool=best(panel, release, "pool", budget, late_deadline=latest),
                    previous=best(panel, release, "previous", budget, late_deadline=latest),
                    original=original_methods(panel, release, budget, latest))
            prompt[latest] = dict(menus=compared, separate=separate(panel, release, latest))
        cases.append(dict(panel=panel, release=release, menus=menus, separate=case["separate"], prompt=prompt))
    return dict(base_sha256=sha256(BASE.read_bytes()).hexdigest(), source_sha256=sha256(old).hexdigest(),
                fanout_sha256=sha256(tapped).hexdigest(), originals=dict(previous=previous, pool=pool), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
