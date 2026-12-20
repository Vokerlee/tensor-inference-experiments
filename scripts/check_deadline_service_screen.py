"""Replay a multi-deadline port screen on frozen SDXL and SANA graphs."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time_ns

from deadline_service_screen import screen
from residual_k_service_calendar import PRIORITIES, Shape
from sana_cohort_qkv_release import ARCHIVE, CAPACITY, PARENT, RATES, ChainedProjection, make_fit, phased_tail, realize_fit, starters
from sana_qkv_prefix_issue import COHORT, QKVTrace, ROUTES, GROUP_LIMITS
from sana_qkv_route_screen import recipe_rows
from sdxl_format_granularity import DEPENDENCY, SOURCE_CHANNELS, CohortCalendar, replay
from sdxl_shortcut_retention_frontier import ROOT


SDXL = ROOT / "reports/statistics/2026-12-20-sdxl-format-granularity/result.json.gz"
SANA = ROOT / "reports/statistics/2026-12-20-sana-qkv-route-screen/verify.json"


def endpoint(tasks, label):
    indices = [i for i, (_, _, name, _) in enumerate(tasks) if name == label]
    assert indices
    return indices


class Assessment:
    def __init__(self, targets):
        self.targets = targets
        self.proofs = None
        self.schedule_cost = 0
        self.screen_cost = 0
        self.witness = {}

    def before(self, calendar, names, suffix=0):
        self.names = names
        self.suffix = suffix
        if self.proofs is None:
            self.proofs = {}
            start = process_time_ns()
            for objective, targets in self.targets.items():
                deadlines = {i: targets[key] for key, nodes in names.items() for i in nodes}
                self.proofs[objective] = screen(calendar.tasks, calendar.exclusive_accesses,
                                                deadlines, targets["final"] - suffix)
            self.screen_cost += process_time_ns() - start

    def audit(self, ends, policy):
        self.witness[policy] = {key: max(ends[i] for i in nodes) for key, nodes in self.names.items()}
        self.witness[policy]["final"] = max(ends) + self.suffix
        for objective, targets in self.targets.items():
            meets = all(self.witness[policy][key] <= limit for key, limit in targets.items())
            assert not (meets and self.proofs[objective]), (objective, self.witness[policy], self.proofs)

    def report(self):
        return dict(proofs=self.proofs, screen_ns=self.screen_cost, schedule_ns=self.schedule_cost,
                    witness=self.witness)


class SdCalendar(CohortCalendar):
    def __init__(self, dma, result, rhs, assessment):
        super().__init__(dma, result, rhs)
        self.assessment = assessment

    def simulate(self, policy, capture_rows=False):
        first, *_ = endpoint(self.tasks, "row_ready")
        names = dict(first=(first,), auxiliary=endpoint(self.tasks, "second_stats"))
        self.assessment.before(self, names)
        time = process_time_ns()
        value = super().simulate(policy, capture_rows)
        self.assessment.schedule_cost += process_time_ns() - time
        self.assessment.audit(self.ends, policy)
        return value

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        # Verification compares the policy witnesses below against the
        # exact endpoint clocks; audit still checks the full event graph.
        self.ends = finished


class SanaCalendar(QKVTrace):
    def __init__(self, quota, route, assessment, suffix):
        super().__init__(quota, route)
        self.assessment = assessment
        self.suffix = suffix

    def simulate(self, policy, capture_rows=False):
        names = dict(first=(self.tiles[0],), auxiliary=endpoint(self.tasks, "bridge_raw_store"))
        self.assessment.before(self, names, self.suffix)
        start = process_time_ns()
        result = super().simulate(policy, capture_rows)
        self.assessment.schedule_cost += process_time_ns() - start
        ends = self.traces[policy][1]
        self.assessment.audit(ends, policy)
        return result


def sd_cases(dma, order):
    archived = [v for v in json.loads(gzip.decompress(SDXL.read_bytes())) if v["dma"] == dma and v["order"] == order]
    case, = archived
    scenario = case["scenarios"][0]
    limits = {}
    for name in ("first", "finish"):
        old = scenario["comparison"][name]["wait"]
        limits[name] = dict(first=old["first"] - (name == "first"), auxiliary=old["fence"],
                            final=old["finish"] - (name == "finish"))
    cut, = (r for r in json.loads(DEPENDENCY.read_bytes())["cases"] if r["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == order)
    results = []
    for old in scenario["records"]:
        analysis = Assessment(limits)

        def create(d, r, w):
            return SdCalendar(d, r, w, analysis)

        row = replay(contract, dma, old["format"], old["emit"], old["early"],
                     prepare=old["prepare"], early_shortcut=old["early_shortcut"],
                     switch_ticks=scenario["switch_ticks"], pack_ticks=scenario["pack_ticks"],
                     calendar_type=create)
        assert row == old
        results.append(dict(recipe=[old[k] for k in ("format", "emit", "early", "prepare", "early_shortcut")],
                            **analysis.report()))
    return dict(graph="SDXL", dma=dma, order=order, limits=limits, records=results,
                source_sha256=sha256(SDXL.read_bytes()).hexdigest())


def sana_cases():
    old = json.loads(SANA.read_bytes())
    original = json.loads(COHORT.read_bytes())
    architecture = json.loads(ARCHIVE.read_bytes())
    receiver = json.loads(PARENT.read_bytes())
    shape = Shape(**architecture["shape"])
    narrow = next(r for r in architecture["results"] if r["profile"] == "narrow")
    capacity = next(card for card in narrow["capacities"] if card["capacity"] == CAPACITY)
    recipes = {name: plan for name, plan, approximated in starters(shape, capacity) if not approximated}
    tail = phased_tail(shape, receiver["geometry"], dict(zip(
        ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES, strict=True)))
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    baseline = old["oracle"]["fixed"]
    limits = dict(final=dict(first=old["deadline"]["first"], auxiliary=old["deadline"]["raw"],
                             final=baseline["final"] - 1),
                  first=dict(first=baseline["first"] - 1, auxiliary=old["deadline"]["raw"],
                             final=baseline["final"]))
    records = []
    originals = recipe_rows(original)
    # The archived fixed winner's layout is chosen before the screen.
    # Within it retain every exact representation, retention and issue route.
    for reference in old["records"]:
        key = tuple(reference["case"])
        label, retain, recycle = key
        if label != baseline["case"][0]:
            continue
        source = originals[key]
        route = reference["route"]
        protocol = ROUTES.get(route)
        if protocol is None:
            protocol = {"rhs_chunk": 32768, "lhs_first": True} if route.endswith("_lhs") else {}
        analysis = Assessment(limits)
        cal = SanaCalendar(source["quota"], protocol, analysis, suffix)
        records_by_policy = realize_fit(shape, make_fit(shape, recipes[label], source["quota"], False),
                                       label, False, source["quota"], retain, True, tail, cal,
                                       ChainedProjection, recycle=recycle, group_limit=GROUP_LIMITS.get(route))
        assert records_by_policy is not None
        for witness in reference["schedules"]:
            policy = witness["policy"]
            assert analysis.witness[policy] == dict(first=witness["first"], auxiliary=witness["raw"],
                                                   final=witness["final"])
        records.append(dict(recipe=list(key) + [route], **analysis.report()))
    assert records
    return dict(graph="SANA", limits=limits, records=records, source_sha256=sha256(SANA.read_bytes()).hexdigest())


def exhaustive(tasks, exclusive, targets, horizon):
    occupied = {}
    ends = []

    def search(i):
        if i == len(tasks):
            return True
        port, ticks, _, deps = tasks[i]
        first = max((ends[j] for j in deps), default=0)
        resources = {port, *exclusive.get(i, ())}
        for s in range(first, targets.get(i, horizon) - ticks + 1):
            area = {(r, t) for r in resources for t in range(s, s + ticks)}
            if area.intersection(occupied):
                continue
            occupied.update(dict.fromkeys(area))
            ends.append(s + ticks)
            if search(i + 1):
                return True
            ends.pop()
            for entry in area:
                del occupied[entry]
        return False

    return search(0)


def finite_controls():
    # A two-tick task can be fractionally split around a fixed two-tick
    # task. The contiguous overlap strengthens that interval bound.
    single = [("a", 0, "release", ()), ("a", 2, "pinned", (0,)), ("a", 2, "other", ())]
    pinned = [("clock", 1, "clock", ()), ("a", 2, "pinned", (0,)), ("a", 2, "other", ())]
    assert exhaustive(single, {}, {1: 2}, 4)
    proof = screen(pinned, {}, {1: 3}, 4)
    assert proof["kind"] == "contiguous" and not exhaustive(pinned, {}, {1: 3}, 4)
    # Each port separately has enough time. The cross-lock operation
    # has no common unoccupied tick across the two ports.
    hashed = [("clock", 1, "clock1", ()), ("clock", 1, "clock2", (0,)),
              ("a", 1, "fixed0", ()), ("b", 1, "fixed1", (0,)),
              ("a", 1, "fixed2", (1,)), ("a", 1, "joint", ())]
    targets = {2: 1, 3: 2, 4: 3}
    proof = screen(hashed, {5: ("b",)}, targets, 3)
    assert proof["kind"] == "no_common_slot" and not exhaustive(hashed, {5: ("b",)}, targets, 3)
    rng = Random(863)
    counts = Counter()
    for _ in range(240):
        tasks, exclusive = [], {}
        for i in range(rng.randint(2, 6)):
            port = rng.choice(("a", "b"))
            tasks.append((port, rng.randint(1, 3), "test", tuple(j for j in range(i) if rng.random() < 0.26)))
            if rng.random() < 0.25:
                exclusive[i] = ("a" if port == "b" else "b",)
        horizon = rng.randint(4, 10)
        targets = {i: rng.randint(1, horizon) for i in range(len(tasks)) if rng.random() < 0.25}
        witness = exhaustive(tasks, exclusive, targets, horizon)
        screened = screen(tasks, exclusive, targets, horizon)
        assert not (witness and screened)
        counts["feasible" if witness else "infeasible"] += 1
        counts[screened["kind"] if screened else "abstain"] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("sana", "sdxl"))
    parser.add_argument("--dma", type=int, default=128)
    parser.add_argument("--order", default="channel_first", choices=("channel_first", "spatial_first"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = sana_cases() if args.case == "sana" else sd_cases(args.dma, args.order)
    result["controls"] = finite_controls()
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
