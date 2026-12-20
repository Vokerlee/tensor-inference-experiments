"""Transfer the graph route screen to two early SANA obligations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from array_evidence_audit import digest
from graph_route_screen import bound
from residual_k_service_calendar import PRIORITIES, Shape
from result_sram_route_certificate import mandatory_window
from sana_cohort_qkv_release import ARCHIVE, CAPACITY, PARENT, RATES, ChainedProjection, make_fit, phased_tail, realize_fit, starters
from sana_qkv_prefix_issue import COHORT, GROUP_LIMITS, ROUTES, QKVTrace


FIRST_LIMIT = 650_000
FIXED = ("bulk", "chunk_barrier", "chunk_barrier_lhs", *GROUP_LIMITS)
PREFIX = tuple(name for name, changes in ROUTES.items() if changes.get("progressive"))


def predecessors(tasks, endpoints):
    pending = list(endpoints)
    found = set(pending)
    while pending:
        for parent in tasks[pending.pop()][3]:
            if parent not in found:
                found.add(parent)
                pending.append(parent)
    return found


def lower_finish(tasks, accesses, earliest, endpoints):
    closure = predecessors(tasks, endpoints)
    tails = [0] * len(tasks)
    jobs = defaultdict(list)
    for index in sorted(closure, reverse=True):
        resource, duration, _, inputs = tasks[index]
        for parent in inputs:
            tails[parent] = max(tails[parent], duration + tails[index])
        if duration:
            for port in {resource, *accesses.get(index, ())}:
                jobs[port].append((earliest[index] - duration, tails[index], duration))
    chain = max(earliest[i] for i in endpoints)
    floors = {port: bound([(earliest_start, duration) for earliest_start, _, duration in work])
              for port, work in jobs.items()}
    detailed = {port: mandatory_window(work) for port, work in jobs.items()}
    first = max(chain, *floors.values())
    refined = max(first, *detailed.values())
    return dict(first=first, refined=refined, chain=chain, refinements=detailed)


class ScreenCalendar(QKVTrace):
    def __init__(self, quota, route):
        super().__init__(quota, route)
        self.endpoints = None
        self.floors = None

    def simulate(self, policy, capture_rows=False):
        if self.endpoints is None:
            self.endpoints = dict(first=(self.tiles[0],),
                                  raw=tuple(i for i, t in enumerate(self.tasks) if t[2] == "bridge_raw_store"),
                                  final=(len(self.tasks) - 1,))
            # The last allocated task is a qkv store in the original DAG,
            # but other resources may still hold work at its completion.
            all_sinks = set(range(len(self.tasks)))
            for _, _, _, parents in self.tasks:
                all_sinks.difference_update(parents)
            self.endpoints["final"] = tuple(sorted(all_sinks))
            self.endpoints["early_union"] = self.endpoints["first"] + self.endpoints["raw"]
            assert self.endpoints["raw"]
            earliest = []
            for i, (_, duration, _, parents) in enumerate(self.tasks):
                assert all(parent < i for parent in parents)
                earliest.append(duration + max((earliest[parent] for parent in parents), default=0))
            self.floors = {k: lower_finish(self.tasks, self.exclusive_accesses, earliest, nodes)
                           for k, nodes in self.endpoints.items()}
        reading = super().simulate(policy, capture_rows)
        finished = self.traces[policy][1]
        observed = {k: max(finished[i] for i in nodes) for k, nodes in self.endpoints.items()}
        assert observed["first"] == reading["first_qkv_tile"] and observed["final"] == reading["finish"]
        assert len(self.endpoints["raw"]) == 1024
        assert all(self.floors[k]["refined"] <= observed[k] for k in observed)
        return dict(**reading, raw_complete=observed["raw"])


def recipe_rows(parent):
    distinct = {}
    for row in parent["cases"]:
        if row["narrow"] or row["quota"] != 2 or not row["early_group"]:
            continue
        key = (row["label"], bool(row["retained"]), row["recycle"])
        if key in distinct:
            earlier = distinct[key]
            assert earlier["plan"] == row["plan"] and earlier["traffic"] == row["traffic"]
        else:
            distinct[key] = row
    return distinct


def models(parent, architecture, receiver, mode):
    shape = Shape(**architecture["shape"])
    narrow = next(row for row in architecture["results"] if row["profile"] == "narrow")
    capacity = next(card for card in narrow["capacities"] if card["capacity"] == CAPACITY)
    recipes = {name: plan for name, plan, approximated in starters(shape, capacity) if not approximated}
    tail = phased_tail(shape, receiver["geometry"], dict(zip(
        ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES, strict=True)))
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    for key, original in recipe_rows(parent).items():
        label, retain, recycle = key
        for route in (*FIXED, *PREFIX):
            protocol = ROUTES.get(route)
            if protocol is None:
                protocol = {"rhs_chunk": 32768, "lhs_first": True} if route.endswith("_lhs") else {}
            cal = ScreenCalendar(original["quota"], protocol)
            limit = GROUP_LIMITS.get(route)
            policy = PRIORITIES if mode == "verify" or route == "bulk" else ("fifo",)
            record = realize_fit(shape, make_fit(shape, recipes[label], original["quota"], False),
                                 label, False, original["quota"], retain, True, tail, cal,
                                 ChainedProjection, recycle=recycle, group_limit=limit, policies=policy)
            assert record["result_bytes"] == original["result_bytes"]
            assert record["unique_retained"] == original["unique_retained"]
            assert record["traffic"]["bridge_raw_store"] == original["traffic"]["bridge_raw_store"]
            if limit is None:
                assert record["traffic"] == original["traffic"]
            if route == "bulk":
                assert [row["completions_sha256"] for row in record["schedules"]] == [
                    row["completions_sha256"] for row in original["schedules"]]
            floors = cal.floors
            for name in ("first", "refined"):
                floors["final"][name] += suffix
            yield dict(case=list(key), route=route, floors=floors,
                       schedules=[dict(policy=row["policy"], first=row["first_qkv_tile"],
                                       raw=row["raw_complete"], final=row["qk_export"])
                                  for row in record["schedules"]])
        print(label, retain, recycle, flush=True)


def feasible(witness, deadline):
    return all(witness[k] <= deadline[k] for k in ("first", "raw") if k in deadline)


def decision(records, deadline, level):
    families = {}
    for label, routes in (("fixed", FIXED), ("prefix", PREFIX)):
        members = [r for r in records if r["route"] in routes]
        possible = [r for r in members if all(r["floors"][k][level] <= deadline[k] for k in deadline)]
        floor = min((r["floors"]["final"][level] for r in possible), default=None)
        choices = [dict(case=r["case"], route=r["route"], **w) for r in members
                   for w in r["schedules"] if (w["policy"] == "fifo" or r["route"] == "bulk") and feasible(w, deadline)]
        upper = min(choices, key=lambda row: row["final"], default=None)
        families[label] = dict(floor=floor, witness=upper, eligible=len(possible))
    fixed, prefix = families["fixed"], families["prefix"]
    if prefix["floor"] is None or (fixed["witness"] is not None and prefix["floor"] >= fixed["witness"]["final"]):
        status = "exclude"
    elif prefix["witness"] is not None and (fixed["floor"] is None or prefix["witness"]["final"] < fixed["floor"]):
        status = "witness"
    else:
        status = "abstain"
    return dict(status=status, families=families)


def compare(records, deadline):
    winners = {}
    for label, menu in (("fixed", FIXED), ("prefix", PREFIX)):
        options = [dict(case=r["case"], route=r["route"], **w) for r in records if r["route"] in menu
                   for w in r["schedules"] if feasible(w, deadline)]
        winners[label] = min(options, key=lambda row: row["final"], default=None)
    return winners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("forecast", "verify"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {p.parent.name: digest(p) for p in (COHORT, ARCHIVE, PARENT)}
    records = list(models(*(json.loads(p.read_bytes()) for p in (COHORT, ARCHIVE, PARENT)), args.mode))
    # Calibrate the raw obligation from the old bulk plan only. The
    # alternate path is required to meet both deadlines simultaneously.
    incumbent = min((dict(case=r["case"], **w) for r in records if r["route"] == "bulk"
                     for w in r["schedules"] if w["first"] <= FIRST_LIMIT), key=lambda row: row["final"])
    deadline = dict(first=FIRST_LIMIT, raw=incumbent["raw"])
    deadline_test = dict(**deadline, early_union=max(deadline.values()))
    first = decision(records, deadline_test, "first")
    refined = decision(records, deadline_test, "refined")
    oracle = compare(records, deadline) if args.mode == "verify" else None
    counterfactual = None
    if oracle is not None:
        first_only = dict(first=deadline["first"])
        counterfactual = dict(deadline=first_only, refined=decision(records, first_only, "refined"),
                              oracle=compare(records, first_only))
        fixed, prefix = oracle["fixed"], oracle["prefix"]
        exact_win = prefix is not None and (fixed is None or prefix["final"] < fixed["final"])
        assert refined["status"] == "abstain" or (refined["status"] == "witness") == exact_win
    output = dict(inputs=reports, deadline=deadline, incumbent=incumbent, initial=first, refined=refined,
                  oracle=oracle, counterfactual=counterfactual, records=records)
    print(deadline, first, refined, oracle, flush=True)
    args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
