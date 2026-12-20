"""Check the SANA QKV feeder with addressed single-port SRAM groups."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import BANK_WORD, RHS_BLOCK, groups
from sana_native_receiver import phased_tail
from sana_ordered_consumer import INPUT, REPORTS, TIMED
from sana_qkv_feeder_threshold import (
    CHUNK, NATIVE, PIPELINE, SLOTS, STATS_BYTES, TILE, FeederCalendar, build_feeder, div_up, measure, score,
)


PARENT = REPORTS / "2026-12-20-sana-qkv-feeder-threshold/result.json.gz"
GROUP = 32
BANKS = BANK_WORD // GROUP
TOPOLOGIES = ("unified", "separate_rhs")


class BankCalendar(FeederCalendar):
    def __init__(self, profile, quota, lanes, offload):
        super().__init__(profile, quota, lanes, offload)
        self.accesses = {}
        self.internal_moves = {}
        self.aux_resources = {}
        self.weights = []
        self.weight_loads = {}
        self.operand_reads = {}
        self.tile_loads = []
        self.bank_service = Counter()

    def access(self, job, start, size, mode, *, rhs=False):
        assert size > 0 and job not in self.accesses
        self.accesses[job] = (start, size, mode, rhs)
        return job

    def assign_matrix_addresses(self, shape, width):
        lhs_bytes = TILE * shape.panels * BANK_WORD
        rhs_bytes = width * shape.panels * RHS_BLOCK
        self.rhs_region = (lhs_bytes, lhs_bytes + rhs_bytes)
        issue = 0
        for job, (_, _, name, deps) in enumerate(self.tasks):
            if name == "qkv_rhs":
                position = len(self.weights) % (width * shape.panels)
                self.access(job, lhs_bytes + position * RHS_BLOCK, RHS_BLOCK, "write", rhs=True)
                self.weights.append(job)
                self.weight_loads[job] = position
            elif name == "qkv_program":
                weights = [dep for dep in deps if dep in self.weight_loads]
                assert len(weights) == 1
                source = weights[0]
                self.access(job, self.accesses[source][0], RHS_BLOCK, "read", rhs=True)
                self.operand_reads[job] = source
            elif name == "qkv_issue":
                # All K128 stripes in a plane have a 256 B-aligned base.
                # Reserve the eight LHS banks at their one-stripe issue
                # cadence. Read addresses are audited separately below.
                self.access(job, (issue % shape.panels) * BANK_WORD, self.bytes_per_issue, "read")
                issue += 1
        assert len(self.weights) == 3 * shape.panels**2

    def regions(self, topology):
        def banks(address, size, rhs):
            domain = "rhs" if rhs and topology == "separate_rhs" else "argument"
            return {(domain, (address // GROUP + word) % BANKS)
                    for word in range(min(BANKS, div_up(address % GROUP + size, GROUP)))}

        return {job: banks(address, size, rhs) | set().union(
            *(banks(a, n, False) for a, n, _ in self.internal_moves.get(job, ())))
                for job, (address, size, mode, rhs) in self.accesses.items()}

    def audit_banks(self, started, finished, resources, shape):
        spans = defaultdict(list)
        written = Counter()
        for job, banks in resources.items():
            address, size, mode, rhs = self.accesses[job]
            ticks = finished[job] - started[job]
            moved = self.internal_moves.get(job, ())
            assert BANK_WORD * ticks >= size + sum(n for _, n, _ in moved)
            for address, size, mode in ((address, size, mode), *moved):
                if rhs:
                    assert self.rhs_region[0] <= address < address + size <= self.rhs_region[1]
                elif self.tasks[job][2] != "qkv_issue":
                    assert (address + size <= self.rhs_region[0] or
                            self.rhs_region[1] <= address < address + size <= self.scratch_limit)
                written[(self.tasks[job][2], mode)] += size
            for bank in banks:
                spans[bank].append((started[job], finished[job]))
        for times in spans.values():
            times.sort()
            assert all(end <= later for (_, end), (later, _) in zip(times, times[1:]))
        writers = defaultdict(list)
        for job, position in self.weight_loads.items():
            writers[position].append(job)
        starts = {pos: [started[j] for j in js] for pos, js in writers.items()}
        for read, written_by in self.operand_reads.items():
            pos = self.weight_loads[written_by]
            times, js = starts[pos], writers[pos]
            index = bisect_left(times, started[read])
            assert index and js[index - 1] == written_by and finished[written_by] <= started[read]
            assert index == len(times) or finished[read] <= times[index]
        # An entire tile is replaced only after the previous instance's
        # last issue. Each logical issue then reads K128 from row-major
        # storage, reusing the same address only within that instance.
        deliveries = iter(self.tile_loads)
        current = next(deliveries)
        following = next(deliveries, None)
        accesses = 0
        for job, (_, duration, kind, _) in enumerate(self.tasks):
            if kind != "qkv_issue":
                continue
            while following is not None and job > following["barrier"]:
                assert completed_use <= min(started[j] for j in following["writes"])
                current, following = following, next(deliveries, None)
            assert job > current["barrier"] and finished[current["barrier"]] <= started[job]
            assert duration == TILE and current["bytes"] == self.rhs_region[0]
            panel_k = accesses % shape.panels
            assert ((TILE - 1) * shape.panels + panel_k + 1) * BANK_WORD <= current["bytes"]
            completed_use = finished[job]
            accesses += 1
        assert accesses * TILE * BANK_WORD == self.bytes["qkv_issue"]
        assert following is None
        self.bank_service = {f"{kind}.{mode}": amount for (kind, mode), amount in sorted(written.items())}


def serviced(cal, policy, topology, shape):
    """Schedule exclusive shared engines and named banks in the same event loop."""
    bank_resources = cal.regions(topology)
    children = [[] for _ in cal.tasks]
    counts = []
    work = Counter()
    for i, (resource, ticks, kind, deps) in enumerate(cal.tasks):
        counts.append(len(deps))
        work[resource] += ticks
        for extra in cal.aux_resources.get(i, ()):
            work[extra] += ticks
        for d in deps:
            children[d].append(i)
    critical = [0] * len(cal.tasks)
    for i in reversed(range(len(critical))):
        critical[i] = cal.tasks[i][1] + max((critical[j] for j in children[i]), default=0)

    def priority(job):
        if policy == "fifo":
            return job,
        if policy == "drain":
            return cal.tasks[job][2] not in ("row_read", "output_store", "fp32_write"), -critical[job], job
        return -critical[job], job

    queues = defaultdict(list)
    active = []
    busy = set()
    started = [None] * len(cal.tasks)
    finished = [None] * len(cal.tasks)
    locks = [frozenset({task[0], *bank_resources.get(i, ()), *cal.aux_resources.get(i, ())})
             for i, task in enumerate(cal.tasks)]
    tick = done = 0

    def ready(job):
        if cal.tasks[job][1] == 0:
            started[job] = tick
            heapq.heappush(active, (tick, job))
        else:
            heapq.heappush(queues[locks[job]], (priority(job), job))

    for job, count in enumerate(counts):
        if not count:
            ready(job)
    while done < len(counts):
        while active and active[0][0] == tick:
            _, job = heapq.heappop(active)
            finished[job] = tick
            done += 1
            if cal.tasks[job][1]:
                busy.difference_update(locks[job])
            for later in children[job]:
                counts[later] -= 1
                if not counts[later]:
                    ready(later)
        available = sorted((queue[0], ports) for ports, queue in queues.items()
                           if queue and ports.isdisjoint(busy))
        for (_, job), ports in available:
            if ports.isdisjoint(busy):
                heapq.heappop(queues[ports])
                busy.update(ports)
                started[job] = tick
                heapq.heappush(active, (tick + cal.tasks[job][1], job))
        if active:
            tick = active[0][0]
        elif done < len(counts):
            raise ValueError("blocked bank calendar")
    cal.audit(started, finished, work)
    joint = defaultdict(list)
    for job, (resource, ticks, _, _) in enumerate(cal.tasks):
        if ticks:
            for lane in (resource, *cal.aux_resources.get(job, ())):
                joint[lane].append((started[job], finished[job]))
    for lane, intervals in joint.items():
        intervals.sort()
        assert all(end <= later for (_, end), (later, _) in zip(intervals, intervals[1:]))
        assert sum(end - start for start, end in intervals) == work[lane]
    cal.audit_banks(started, finished, bank_resources, shape)
    return dict(finish=tick, policy=policy, raw_export=cal.raw_export, tile_zero=cal.tile_zero,
                bank_bytes=cal.bank_service, service_by_resource=dict(work))


def physical_chunks(cal, shape, retained, rematerialize, shared_rebuild):
    row_bytes = shape.panels * BANK_WORD
    counts = []
    slot_free = [None] * SLOTS
    slot_bytes = CHUNK * (row_bytes + STATS_BYTES)
    cal.scratch_limit = cal.argument_bytes + SLOTS * slot_bytes
    cal.bytes_per_issue = TILE * BANK_WORD

    def load(first, last, argument_release):
        delivered = []
        for i, (start, stop) in enumerate(groups(last - first, CHUNK)):
            left, right = first + start, first + stop
            rows = right - left
            local_rows = max(0, min(right, retained) - left)
            external = rows - local_rows
            slot = i % SLOTS
            scratch = cal.argument_bytes + slot * slot_bytes
            tile = start * row_bytes
            tasks = []
            if local_rows:
                amount = local_rows * row_bytes
                job = cal.add("result", amount, "retained_norm_load", argument_release)
                tasks.append(cal.access(job, tile, amount, "write"))
                cal.bytes["qkv_feeder_write"] += amount
            if external:
                amount = external * row_bytes
                offset = tile + local_rows * row_bytes
                if rematerialize:
                    free = (argument_release, slot_free[slot])
                    state = cal.add("result", external * STATS_BYTES, "normalization_state_load",
                                    *free, ticks=div_up(external * STATS_BYTES, GROUP))
                    parameters = scratch + CHUNK * row_bytes
                    assert scratch + amount <= parameters
                    assert parameters + external * STATS_BYTES <= scratch + slot_bytes
                    cal.access(state, parameters, external * STATS_BYTES, "write")
                    if cal.route == "streaming":
                        prime = cal.add("argument", external * STATS_BYTES, "coefficient_prime", state)
                        cal.access(prime, parameters, external * STATS_BYTES, "read")
                        rate = min(cal.rates["dma"], 2 * cal.rates["feeder"], BANK_WORD)
                        service = div_up(amount, rate) + PIPELINE
                        job = cal.add("dma", amount, "raw_skip_reload_for_qkv", prime, ticks=service)
                        cal.access(job, offset, amount, "write")
                        cal.aux_resources[job] = ("vector",)
                        cal.bytes["qkv_feeder_write"] += amount
                    else:
                        raw = cal.add("dma", amount, "raw_skip_reload_for_qkv", *free)
                        cal.access(raw, scratch, amount, "write")
                        # Serialize read, rounded work, and writes for each
                        # stripe. A staged route pays a second copy.
                        stripe_ticks = div_up(BANK_WORD // 2, cal.rates["feeder"]) + PIPELINE - 1
                        stripes = amount // BANK_WORD
                        extra = 1 if cal.route == "forwarded" else 3
                        ticks = stripes * (1 + stripe_ticks + extra) + 1
                        job = cal.add("vector", amount, "qkv_feeder_write", raw, state, ticks=ticks)
                        cal.access(job, offset, amount, "write")
                        internal = [(scratch, amount, "read"), (parameters, external * STATS_BYTES, "read")]
                        if cal.route == "staged":
                            internal.extend(((scratch, amount, "write"), (scratch, amount, "read")))
                        cal.internal_moves[job] = tuple(internal)
                    cal.pending.append((cal.join(*free), job))
                    slot_free[slot] = job
                    tasks.append(job)
                else:
                    job = cal.add("dma", amount, "qkv_lhs", argument_release)
                    tasks.append(cal.access(job, offset, amount, "write"))
                    cal.bytes["qkv_feeder_write"] += amount
            delivered.extend(tasks)
            counts.append((local_rows, external))
        barrier = cal.join(*delivered)
        cal.tile_loads.append(dict(barrier=barrier, writes=delivered, bytes=(last - first) * row_bytes))
        return None, barrier

    return load, counts


def run(ports, topology):
    raw = PARENT.read_bytes()
    archived = next(row for row in json.loads(gzip.decompress(raw))
                    if row["ports"] == ports and row["lanes"] == 128)
    native, source, timed = (json.loads(p.read_bytes()) for p in (NATIVE, INPUT, TIMED))
    shape = Shape(**next(r["shape"] for r in source["results"]["sana"]
                         if r["core_vectors"] == TILE and r["dma_profile"] == "rolling_lhs"))
    profile = next(r for r in timed["results"] if r["ports"] == ports)
    tail = phased_tail(shape, native["geometry"], profile)
    width = tail["panel_group"]
    plans = {p["order"]: p for p in timed["plans"]}
    matches = {r["order"]: r for r in profile["comparison"]}

    def built_case(order, quota, keep, cap, route):
        def calendar(*args):
            cal = BankCalendar(*args)
            cal.argument_bytes = TILE * shape.panels * BANK_WORD + width * shape.panels * RHS_BLOCK
            cal.route = route
            return cal

        return build_feeder(shape, plans[order], matches[order], profile, tail, quota,
                            keep, cap, 128, route != "storage", False, shared_rebuild=True,
                            calendar_type=calendar, loader_type=physical_chunks)

    results = []
    for case in archived["results"]:
        cap = case["cap"]
        base = case["protected"] or case["remat"]
        control = case["ablation"]["routing_only"]["same_priority"]
        same = measure(shape, plans[base["order"]], matches[base["order"]], profile, tail, base["quota"],
                       base["kept"], cap, 128, True, False, shared_rebuild=True)
        assert next(row for row in same["schedules"] if row["policy"] == control["policy"]) == control
        outcomes = []
        for order, quota in case["layouts"]:
            for keep in (False, True):
                for name in ("storage", "staged", "forwarded", "streaming"):
                    built = built_case(order, quota, keep, cap, name)
                    if built is None:
                        continue
                    cal, suffix, config = built
                    cal.assign_matrix_addresses(shape, width)
                    for policy in PRIORITIES:
                        record = serviced(cal, policy, topology, shape)
                        outcomes.append(dict(**config, **record, mode=name, export=record["finish"] + suffix))
        static = min((r for r in outcomes if r["mode"] == "storage"), key=score)
        by_mode = {}
        for mode in ("staged", "forwarded", "streaming"):
            rows = [r for r in outcomes if r["mode"] == mode]
            allowed = [r for r in rows if r["tile_zero"] <= static["tile_zero"]
                       and r["raw_export"] <= static["raw_export"]]
            by_mode[mode] = dict(best=min(rows, key=score, default=None),
                                 protected=min(allowed, key=score, default=None))
        print(ports, topology, cap, "storage", score(static),
              {k: {m: score(r) if r else None for m, r in v.items()} for k, v in by_mode.items()}, flush=True)
        results.append(dict(cap=cap, unbanked_routing=dict(control), static=static, remat=by_mode, outcomes=outcomes))
    return dict(ports=ports, topology=topology, parent=sha256(raw).hexdigest(), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--topology", choices=TOPOLOGIES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.ports, args.topology), separators=(",", ":")) + chr(10))


if __name__ == "__main__":
    main()
