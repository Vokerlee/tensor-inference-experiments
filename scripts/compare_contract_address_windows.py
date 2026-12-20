"""Check whether address edges and reader contracts strengthen deadline screens."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from compare_attention_joint_decision import TIMING, State, arrival, observer, solve
from compare_attention_late_reader import INGRESS, PROFILES, compare
from compare_attention_prefetch_lead import select_cases
from compare_compulsory_graph_cuts import Job, demand, releases
from residual_k_service_calendar import PRIORITIES, Shape
from sana_native_receiver import phased_tail
from sana_ordered_consumer import INPUT, REPORTS, TIMED
from sana_qkv_boundary_exchange import BoundaryCalendar, PRIOR as SANA_SOURCE, program
from sana_retained_qkv import PARENT, build_calendar
from sdxl_neighbor_range_migration import FragmentCredit, MigrationCalendar
from sdxl_partial_result_release import RangeCalendar, RangeCredit
from sdxl_prefix_queue_observation import DEPENDENCY, SOURCE_CHANNELS, run, signature


SANA_EXCHANGE = REPORTS / "2026-12-20-sana-qkv-boundary-exchange/result.json.gz"
SDXL = REPORTS / "2026-12-20-sdxl-neighbor-range-migration/result.json.gz"
ATTENTION = REPORTS / "2026-12-20-attention-late-reader/result.json"


def frozen_screen(tasks, edges, targets):
    """Apply the exact same independent and coupled rules to each task graph."""
    with_edges = tuple(Job(port, time, tuple(deps)) for port, time, _, deps in tasks)
    removed = {(parent, child) for parent, child in edges if parent in with_edges[child].deps}
    unbound = tuple(Job(job.port, job.duration, tuple(dep for dep in job.deps if (dep, i) not in removed))
                    for i, job in enumerate(with_edges))
    initial = releases(unbound)
    bound = releases(with_edges)
    path_only = next((
        dict(task=i, lower=bound[i] + with_edges[i].duration, deadline=deadline)
        for i, deadline in targets.items() if bound[i] + with_edges[i].duration > deadline
    ), None)
    independent = demand(unbound, initial, targets)
    # Keep every standalone witness even if sampling different release
    # anchors hides it in the coupled pass.
    coupled = independent or path_only or demand(with_edges, bound, targets)
    return dict(address_edges=len(removed), path=path_only, service=independent, coupled=coupled)


def sinks(tasks, finish):
    children = {dep for _, _, _, deps in tasks for dep in deps}
    return {i: finish for i in range(len(tasks)) if i not in children}


class SANAProbe(BoundaryCalendar):
    def simulate(self, policy, capture_rows=False):
        if not hasattr(self, "proof"):
            deadlines = sinks(self.tasks, self.cut_finish)
            for i in self.qkv_tile_writes[0]:
                deadlines[i] = min(deadlines.get(i, self.cut_tile), self.cut_tile)
            self.proof = frozen_screen(self.tasks, self.exchanges, deadlines)
        return super().simulate(policy, capture_rows)


def sana():
    docs = {p: p.read_bytes() for p in (SANA_SOURCE, SANA_EXCHANGE, TIMED, INPUT, PARENT)}
    previous, newer = (json.loads(gzip.decompress(docs[p])) for p in (SANA_SOURCE, SANA_EXCHANGE))
    timed, source, priced = (json.loads(docs[p]) for p in (TIMED, INPUT, PARENT))
    shape = Shape(**next(r["shape"] for r in source["results"]["sana"]
                         if r["core_vectors"] == 128 and r["dma_profile"] == "rolling_lhs"))
    plans = {r["order"]: r for r in timed["plans"]}
    for test in newer["results"]:
        profile = next(r for r in timed["results"] if r["ports"] == test["ports"])
        reference = test["baseline"]
        parents = next(r for r in previous["results"] if r["ports"] == test["ports"])
        assert reference == parents["findings"]["best"]["one_tile_turn_reuse"]
        comparisons = {r["order"]: r for r in profile["comparison"]}
        tail = phased_tail(shape, priced["geometry"], profile)
        rows = []
        for record in test["options"]:
            if record["copied"]:
                continue
            cal, _, suffix, *_ = build_calendar(
                shape, plans[record["order"]], comparisons[record["order"]], profile, tail,
                record["quota"], bool(record["retained"]), calendar_type=SANAProbe,
                qkv_builder=program, qkv_route={"copied": False},
            )
            cal.cut_tile = reference["tile_zero"]
            cal.cut_finish = reference["export"] - suffix - 1
            actual = [cal.simulate(p) for p in PRIORITIES]
            for a, b in zip(actual, record["calendars"], strict=True):
                assert a["completions_sha256"] == b["completions_sha256"]
            witness = any(r["tile_zero"] <= cal.cut_tile and r["finish"] <= cal.cut_finish for r in actual)
            assert not (witness and cal.proof["coupled"])
            rows.append(dict(order=record["order"], quota=record["quota"], retained=record["retained"],
                             proof=cal.proof, witness=witness))
        print("SANA", test["ports"], summarize(rows), flush=True)
        yield dict(ports=test["ports"], counts=summarize(rows), rows=rows)


class SDXLProbe:
    def simulate(self, policy, capture_rows=False):
        if not hasattr(self, "proof"):
            allocations = [i for i, task in enumerate(self.tasks) if task[2] == "second_result_credit"]
            assert len(allocations) == 1
            allocate = allocations[0]
            guards = {"conflict_retired", "neighbor_retired"}
            edges = [(reader, allocate) for reader in self.tasks[allocate][3] if self.tasks[reader][2] in guards]
            assert len(edges) == 1
            self.proof = frozen_screen(self.tasks, edges, sinks(self.tasks, self.cut_finish))
        result = super().simulate(policy, capture_rows)
        return dict(**result, proof=self.proof)


@dataclass(frozen=True)
class BoundRange(RangeCredit):
    deadline: int = 0

    @property
    def calendar(self):
        class Probe(SDXLProbe, RangeCalendar):
            cut_finish = self.deadline

        return Probe


@dataclass(frozen=True)
class BoundMigration(FragmentCredit):
    deadline: int = 0

    @property
    def calendar(self):
        class Probe(SDXLProbe, MigrationCalendar):
            cut_finish = self.deadline

        return Probe


def sdxl():
    archived = json.loads(gzip.decompress(SDXL.read_bytes()))
    cut, = (c for c in json.loads(DEPENDENCY.read_bytes())["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    for profile in archived["results"]:
        rows = []
        dma, tails = profile["dma"], profile["tails"]
        for fixture in profile["records"]:
            times = tuple(fixture["producer_ready"])
            deadline = fixture["original_best"]["finish"] - 1
            prior_range = fixture["range"]
            for mode in ("wait", "move"):
                if mode == "wait":
                    blueprint = prior_range
                    controls = [BoundRange(times, first, True, deadline=deadline) for first in (0, 1)]
                else:
                    blueprint = fixture["best"]
                    controls = [BoundMigration(times, blueprint["first"], blueprint["separate"], deadline=deadline)]
                replay = [run(contract, dma, tails, signature(blueprint), credit=credit,
                              priorities=(blueprint["policy"],)) for credit in controls]
                matching = next(x for x in replay if x["completions_sha256"] == blueprint["completions_sha256"])
                witness = matching["finish"] <= deadline
                assert not (witness and matching["proof"]["coupled"])
                rows.append(dict(mode=mode, fixture=fixture["fixture"], proof=matching["proof"], witness=witness))
        print("SDXL", dma, tails, summarize(rows), flush=True)
        yield dict(dma=dma, tails=tails, counts=summarize(rows), rows=rows)


def summarize(rows):
    results = dict(independent=0, coupled=0, additional=0, witnesses=0, unresolved=0)
    for row in rows:
        proof = row["proof"]
        independent = bool(proof["path"] or proof["service"])
        coupled = bool(proof["coupled"])
        results["independent"] += independent
        results["coupled"] += coupled
        results["additional"] += coupled and not independent
        results["witnesses"] += row["witness"]
        results["unresolved"] += not coupled and not row["witness"]
    return results


def release_floor(path, count, row, gate, source, limit):
    """Give each row all the preparation service up to the observation gate."""
    time = 0
    for start, end, _ in path[:count]:
        ready = arrival(end - 1, row, INGRESS)
        time = max(time, ready) + TIMING["lhs_ticks"] + source.bridge(start, end, limit)
    return time <= gate


def prefix_screen(fast, slow, ticks, cap, gate, source, fallback, resident, *, coupled):
    limit = fast[0][-1][1]
    minimum_live = source.live_bytes(State(recycled=(limit, limit)), gate, limit, INGRESS)
    if minimum_live > cap:
        return dict(reason="raw", gate=gate, minimum_live=minimum_live, capacity=cap)
    def feasible(family, counts):
        if not all(release_floor(path, n, row, gate, source, limit)
                   for row, (path, n) in enumerate(zip(family, counts, strict=True))):
            return False
        consumed = tuple(path[n - 1][1] if n else 0 for path, n in zip(family, counts, strict=True))
        state = State(recycled=consumed)
        if source.live_bytes(state, gate, limit, INGRESS) > cap:
            return False
        if fallback is None or family is not slow:
            return True
        remaining = [path[n:] for path, n in zip(family, counts, strict=True)]
        # Permit one in-flight common prep at the gate and keep all already
        # encountered V packets for free. Both relax the physical cache.
        prefix = {packet for path, n in zip(family, counts, strict=True) for packet in path[:n]}
        if resident is not None:
            prefix.add(resident)
        pending = [packet for path in remaining for packet in path]
        packets = set(pending) - prefix
        work = sum(TIMING["lhs_ticks"] + source.bridge(*p[:2], limit) for p in pending)
        work += len(packets) * TIMING["panel_ticks"]
        credit = TIMING["lhs_ticks"] + TIMING["panel_ticks"]
        credit += max((source.bridge(*p[:2], limit) for p in pending), default=0)
        matrix = max(0, len(pending) - 1) * ticks
        return gate + max(0, matrix, work - credit) + source.exact_read_ticks(limit) <= fallback

    sequences = [tuple((a, b) for a in range(len(family[0]) + 1) for b in range(len(family[1]) + 1)
                       if feasible(family, (a, b))) for family in (fast, slow)]
    if not all(sequences):
        return dict(reason="independent_window", gate=gate, narrow=sequences[0], wide=sequences[1])
    if not coupled:
        return None
    other = set(sequences[1])
    common = any(counts in other and all(left[:n] == right[:n]
                 for left, right, n in zip(fast, slow, counts, strict=True)) for counts in sequences[0])
    if common:
        return None
    return dict(reason="shared_prefix", gate=gate, capacity=cap, deadline=fallback,
                narrow_counts=sequences[0], wide_counts=sequences[1],
                narrow_first=[row[0] for row in fast], wide_first=[row[0] for row in slow])


def attention():
    data = json.loads(ATTENTION.read_bytes())
    for case, fast, slow, ticks in select_cases():
        recorded = next(x for x in data["cases"] if x["case"] == case)
        rows = []
        for name, lead, cap, source in PROFILES:
            archive = next(x for x in recorded["cases"] if x["name"] == name)
            reference = compare(fast, slow, ticks, cap, lead, source)
            assert reference["fixed_wide"] == archive["paid"]["fixed_wide"]
            assert (reference["joint"] is None) == (archive["paid"]["joint"] is None)
            gate = observer(fast[0], INGRESS)
            for resident, _ in reference["candidates"]:
                prepared = max(0, TIMING["panel_ticks"] - lead) if resident is not None else 0
                actual = solve(fast, slow, ticks, cap, ingress=INGRESS, resident=resident, prepared=prepared,
                               fallback_deadline=reference["fixed_wide"], source=source)
                independent = prefix_screen(fast, slow, ticks, cap, gate, source, reference["fixed_wide"],
                                            resident, coupled=False)
                joint = prefix_screen(fast, slow, ticks, cap, gate, source, reference["fixed_wide"],
                                      resident, coupled=True)
                witness = actual["protected"] is not None
                assert not (joint and witness), (case, name, resident, joint)
                rows.append(dict(profile=name, resident=resident, proof=dict(path=None, service=independent,
                                 coupled=joint), witness=witness))
        counts = summarize(rows)
        print("Attention", case, counts, flush=True)
        yield dict(case=case, rows=rows, counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("sana", "sdxl", "attention"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = {"sana": sana, "sdxl": sdxl, "attention": attention}
    args.output.write_text(json.dumps(list(cases[args.case]()), indent=2) + "\n")


if __name__ == "__main__":
    main()
