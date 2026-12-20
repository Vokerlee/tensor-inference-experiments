"""Compare a common reserved calendar with causal branch schedules at a SANA residual."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from check_sana_reusable_address_pool import BUDGETS, DEADLINE, SOURCE
from sana_residual_bank_last_read import ROOT, WORD, bank_map, calendars


PARENT = ROOT / "reports/statistics/2026-12-20-sana-reusable-address-pool/result.json.gz"


def mappings(budget):
    for stripe, stages in product(("stream", "panel", "same"), (1, 2)):
        bank = bank_map(2, stripe)
        words = budget // WORD - 2 - stages
        spare = words - len(bank)
        base = dict(banks=2, alias=True, stripe_pair=(stripe, stripe, 0), interval=1,
                    drains=True, staging=stages, queue_limit=2, deadline=DEADLINE)
        yield "own", base
        for capture, slot in product(("copy", "fanout"), (False, True)):
            if not slot or spare >= 1:
                yield capture, dict(base, skip_capture=capture, capture_slot=slot)
        for extra in range(spare + 1):
            capacity = (bank.count(0) + extra, bank.count(1) + spare - extra)
            for mode in ("pool", "previous"):
                if mode == "previous" and any(bank.count(b) and capacity[b] == bank.count(b)
                                               for b in (0, 1)):
                    continue
                yield mode, dict(base, alias=False, address_plan=(capacity, mode))


def fixed_reservation(plan, panel, releases, slack):
    windows = (range(release, release + slack + 1) for release in releases)
    transfer = "saved" if plan.get("skip_capture") else "bank"
    for service_ticks in product(*windows):
        last = max(service_ticks)
        reservation = (tuple(sorted(set(service_ticks))), transfer)
        row = calendars(**plan, optional_skip_read=(panel, last), late_deadline=last,
                        reserved_reader=reservation)
        if row["feasible"]:
            return dict(service_ticks=service_ticks, events=row["events"],
                        row_ready=row["row_ready_ticks"], finish=row["ticks"])
    return None


def causal_prefix(plan, panel, releases, slack, latency):
    boundary = min(releases) + latency
    shared = None
    for release in releases:
        earliest = release + latency
        if earliest > release + slack:
            return set()
        states = calendars(**plan, optional_skip_read=(panel, earliest),
                           late_deadline=release + slack, branch_tick=boundary)
        shared = states if shared is None else shared & states
        if not shared:
            break
    return shared


def audit_case(panel, releases, budget, slack):
    results = dict(fixed={}, free_credit={}, registered_credit={}, oracle={}, before_placement=[{}, {}])
    for mapping, plan in mappings(budget):
        common = fixed_reservation(plan, panel, releases, slack)
        if common and mapping not in results["fixed"]:
            results["fixed"][mapping] = dict(plan=plan, **common)
        for latency, kind in ((0, "free_credit"), (1, "registered_credit")):
            if mapping in results[kind]:
                continue
            candidates = causal_prefix(plan, panel, releases, slack, latency)
            if candidates:
                results[kind][mapping] = dict(plan=plan, shared_states=len(candidates),
                                              example_state=min(candidates))
        rows = [calendars(**plan, optional_skip_read=(panel, release),
                          late_deadline=release + slack) for release in releases]
        for i, row in enumerate(rows):
            if row["feasible"] and mapping not in results["before_placement"][i]:
                results["before_placement"][i][mapping] = dict(plan=plan, finish=row["ticks"])
        if mapping not in results["oracle"] and all(row["feasible"] for row in rows):
            results["oracle"][mapping] = dict(plan=plan, finish=[row["ticks"] for row in rows])
    assert results["oracle"].keys() >= results["fixed"].keys()
    assert results["oracle"].keys() >= results["free_credit"].keys()
    assert results["free_credit"].keys() >= results["registered_credit"].keys()
    return results


def check_parent(results, parent):
    references = {(case["panel"], case["release"]): case for case in parent["cases"]}
    checks = 0
    for case in results:
        for i, release in enumerate(case["releases"]):
            observed = case["before_placement"][i]
            ref = references[case["panel"], release]["prompt"][str(release + case["slack"])]
            menu = ref["menus"][str(case["budget"])]
            expected = dict(own=menu["original"].get("delay"), pool=menu["pool"],
                            previous=menu["previous"], copy=menu["original"].get("copy"),
                            fanout=menu["original"].get("fanout"))
            assert observed.keys() == {name for name, row in expected.items()
                                       if row and row["ticks"] <= DEADLINE}
            checks += len(expected)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive = SOURCE.read_bytes()
    requests = {}
    for case in json.loads(archive)["sana"]["cases"]:
        requests.setdefault(case["panel"], set()).add(case["extra_reader_release"])
    assert len(requests) == 3 and all(len(times) == 2 for times in requests.values())
    results = [dict(panel=panel, releases=sorted(times), budget=budget, slack=slack,
                    **audit_case(panel, sorted(times), budget, slack))
               for (panel, times), budget, slack in product(sorted(requests.items()), BUDGETS, (0, 1))]
    parent = PARENT.read_bytes()
    checks = check_parent(results, json.loads(gzip.decompress(parent)))
    args.output.write_text(json.dumps(dict(source_sha256=sha256(archive).hexdigest(),
                                           parent_sha256=sha256(parent).hexdigest(),
                                           replayed_placement_checks=checks,
                                           deadline=DEADLINE, cases=results),
                                     sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
