"""Check exact SANA placement when copies hold both SRAM endpoints."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import ARGUMENT_CAPACITY, BANK_WORD, RHS_BLOCK, ceil_div
from sana_native_receiver import phased_tail
from sana_ordered_consumer import CAPACITY, INPUT, REPORTS, TIMED
from sana_qkv_lease_reuse import MODES, ObservedCalendar
from sana_retained_qkv import PARENT, TILE, build_calendar, qkv_calendar


RETAINED = REPORTS / "2026-12-20-sana-retained-qkv/result.json"
LEASE = REPORTS / "2026-12-20-sana-qkv-lease-reuse/result.json.gz"
MANDATORY = REPORTS / "2026-12-20-result-sram-mandatory-work/result.json.gz"
PORT = 256
BANK_WORD_BYTES = 32


class CoupledCalendar(ObservedCalendar):
    """Use one full-width argument domain and a separately addressed result domain."""

    def __init__(self, dma, result, rhs, quota, bridge, shape, width):
        super().__init__(dma, result, rhs, quota)
        self.rates.update(argument=PORT, normalization_output=PORT, move=bridge)
        self.shape = shape
        self.row_bytes = shape.panels * BANK_WORD
        self.lhs_stop = TILE * self.row_bytes
        self.rhs_stop = self.lhs_stop + width * shape.panels * RHS_BLOCK
        self.argument_addresses = {}
        self.retained_loads = {}
        self.retained_stores = []
        self.weights = []
        self.weight_reads = {}
        self.operand_copies = []
        self.raw_exports = []

    def store_port(self, amount, kind, dependencies):
        retained = kind == "retained_norm_store"
        ports = ("result", "normalization_output") if retained else ("dma", "normalization_output")
        lane = "move" if retained else "dma"
        duration = self.port_ticks(amount, lane, *ports)
        job = super().add(lane, amount, kind, *dependencies, ticks=duration)
        self.exclusive_accesses[job] = ports
        if retained:
            self.retained_stores.append(job)
        return job

    def port_ticks(self, amount, *ports):
        return ceil_div(amount, min(self.rates[port] for port in ports))

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        if kind in ("retained_norm_store", "bridge_norm_store"):
            assert ticks is None
            return self.store_port(amount, kind, dependencies)
        if kind == "qkv_rhs":
            assert amount == RHS_BLOCK
            service = self.port_ticks(amount, "dma", "argument")
            overhead = ticks - ceil_div(amount, self.rates["dma"])
            assert overhead >= 0
            job = super().add(resource, amount, kind, *dependencies, ticks=service + overhead)
            self.exclusive_accesses[job] = ("argument",)
            position = len(self.weights) % ((self.rhs_stop - self.lhs_stop) // RHS_BLOCK)
            self.argument_addresses[job] = self.lhs_stop + position * RHS_BLOCK, amount
            self.weights.append(job)
            return job
        job = super().add(resource, amount, kind, *dependencies, ticks=ticks)
        if kind == "qkv_program":
            weights = [d for d in dependencies if d is not None and self.tasks[d][2] == "qkv_rhs"]
            assert len(weights) == 1
            self.exclusive_accesses[job] = ("argument",)
            self.weight_reads[job] = weights[0]
        if kind == "qkv_issue":
            self.exclusive_accesses[job] = ("argument",)
        return job

    def operand_load(self, retained):
        def load(first, last, release):
            split = min(last, max(retained, first))
            copies = []
            if first < split:
                amount = (split - first) * self.row_bytes
                job = self.add(
                    "move", amount, "retained_norm_load", release,
                    ticks=self.port_ticks(amount, "move", "result", "argument"))
                self.exclusive_accesses[job] = ("result", "argument")
                self.retained_loads[job] = first, split
                self.argument_addresses[job] = 0, amount
                copies.append(job)
            if split < last:
                amount = (last - split) * self.row_bytes
                job = self.add(
                    "dma", amount, "qkv_lhs", release, ticks=self.port_ticks(amount, "dma", "argument"))
                self.exclusive_accesses[job] = ("argument",)
                self.argument_addresses[job] = (split - first) * self.row_bytes, amount
                copies.append(job)
            assert copies
            self.operand_copies.append((copies, release, (last - first) * self.row_bytes))
            local = copies[0] if first < split else None
            external = copies[-1] if split < last else None
            return local, external

        return load

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for job, (first, last) in self.retained_loads.items():
            assert 0 <= first < last <= len(self.retained_stores)
            assert all(finished[self.retained_stores[i]] <= started[job] for i in range(first, last))
            assert self.result_base + last * self.row_bytes <= CAPACITY
        future = {}
        next_writer = {}
        for writer in reversed(self.weights):
            addr, _ = self.argument_addresses[writer]
            next_writer[writer] = future.get(addr)
            future[addr] = writer
        for read, writer in self.weight_reads.items():
            assert finished[writer] <= started[read]
            following = next_writer[writer]
            assert following is None or finished[read] <= started[following]
        for copies, release, size in self.operand_copies:
            end = 0
            for job in copies:
                offset, amount = self.argument_addresses[job]
                assert offset == end and finished[release] <= started[job]
                end += amount
            assert end == size <= self.lhs_stop
        assert all(offset % PORT == amount % PORT == 0 and offset + amount <= self.rhs_stop
                   for offset, amount in self.argument_addresses.values())
        assert PORT == 8 * BANK_WORD_BYTES and self.rhs_stop <= ARGUMENT_CAPACITY
        self.skip_ready = max(finished[i] for i in self.raw_exports)
        self.norm_fence = finished[self.phase_task]

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, raw_export=self.skip_ready, norm_fence=self.norm_fence)


def coupled_schedule(cal, shape, retained, start, tile, width, **route):
    assert route["lhs_reuse"] == 1
    return qkv_calendar(cal, shape, retained, start, tile, width,
                        input_loader=cal.operand_load(retained), **route)


def deadline_bound(cal, phase, endpoints=None):
    """Bound a split-phase deadline by compulsory jobs on every locked port."""
    ancestors = None
    if endpoints is not None:
        ancestors = set(endpoints)
        stack = list(endpoints)
        while stack:
            for needed in cal.tasks[stack.pop()][3]:
                if needed not in ancestors:
                    ancestors.add(needed)
                    stack.append(needed)
    work = [Counter(), Counter()]
    path = [0, 0]
    end = [0] * len(cal.tasks)
    for i, (resource, ticks, _, deps) in enumerate(cal.tasks):
        if ancestors is not None and i not in ancestors:
            continue
        group = int(i > phase)
        ports = {resource, *cal.exclusive_accesses.get(i, ())}
        for port in ports:
            work[group][port] += ticks
        end[i] = ticks + max((end[j] for j in deps if (j > phase) == bool(group)), default=0)
        path[group] = max(path[group], end[i])
    return dict(bound=sum(max([length, *counts.values()]) for length, counts in zip(path, work, strict=True)),
                phase_work=[dict(counts) for counts in work])


def run(ports, bridge):
    files = (RETAINED, TIMED, INPUT, PARENT, LEASE, MANDATORY)
    data = {p: p.read_bytes() for p in files}
    retained, timed, source, priced = (json.loads(data[p]) for p in files[:4])
    lease = next(r for r in json.loads(gzip.decompress(data[LEASE]))["results"] if r["ports"] == ports)
    mandatory = next(row for row in json.loads(gzip.decompress(data[MANDATORY]))["sana"]
                     if row["profile"] == ports and row["bridge_rate"] == bridge)
    profile = next(p for p in timed["results"] if p["ports"] == ports)
    parent = next(p for p in retained["profiles"] if p["ports"] == ports)
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == TILE and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    plans = {p["order"]: p for p in timed["plans"]}
    matches = {r["order"]: r for r in profile["comparison"]}
    tail = phased_tail(shape, priced["geometry"], profile)
    width = tail["panel_group"]
    lookup = {(r["order"], r["quota"], r["retained"]): r for r in lease["records"]
              if r["mode"] == "one_tile_turn_reuse"}
    candidates = []
    observed = MODES["one_tile_turn_reuse"]
    for row in parent["candidates"]:
        order, quota, kept = row["order"], row["quota"], row["retained"]
        target = lookup[order, quota, kept]
        args = (shape, plans[order], matches[order], profile, tail, quota, bool(kept))
        reference, _, ref_suffix, *_ = build_calendar(*args, calendar_type=ObservedCalendar, qkv_route=observed)
        for expected in target["calendars"]:
            baseline = reference.simulate(expected["policy"])
            assert baseline["finish"] + ref_suffix == expected["export"]
            assert baseline["tile_zero"] == expected["tile_zero"]
            assert baseline["completions_sha256"] == expected["completions_sha256"]

        def calendar(dma, result, rhs, slots):
            return CoupledCalendar(dma, result, rhs, slots, bridge, shape, width)

        cal, phase, suffix, placed, base, argument = build_calendar(
            *args, calendar_type=calendar, qkv_route=observed, qkv_builder=coupled_schedule)
        cal.result_base = base
        cal.phase_task = phase
        cal.raw_exports = [i for i, (_, _, name, _) in enumerate(cal.tasks)
                           if name == ("row_ready" if order == "panel_backing" else "bridge_raw_store")]
        assert len(cal.raw_exports) == shape.rows
        assert cal.bytes == reference.bytes
        assert placed == kept and base + kept * cal.row_bytes == row["result_bytes"]
        assert argument == row["rhs_args"] and argument == cal.rhs_stop
        bounds = dict(first=deadline_bound(cal, phase, cal.qkv_tile_writes[0]), full=deadline_bound(cal, phase))
        stats = [cal.simulate(p) for p in PRIORITIES]
        for entry in stats:
            assert bounds["first"]["bound"] <= entry["tile_zero"]
            assert bounds["full"]["bound"] <= entry["finish"]
            candidates.append(dict(**entry, export=entry["finish"] + suffix, order=order, quota=quota,
                                   retained=kept, result_bytes=row["result_bytes"], argument_bytes=argument,
                                   lower=bounds, archived=target["best"]["export"]))
    def key(row):
        return row["export"], row["tile_zero"], row["result_bytes"]

    backed = min((row for row in candidates if not row["retained"]), key=key)
    local = [row for row in candidates if row["retained"]]
    fastest = min(local, key=key)
    protected = min((row for row in local if row["tile_zero"] <= backed["tile_zero"]
                     and row["raw_export"] <= backed["raw_export"]), key=key, default=None)
    intervals = {}
    for route in ("dma", "result"):
        menu = [r for r in candidates if bool(r["retained"]) == (route == "result")]
        intervals[route] = {
            "row_zero": [min(r["lower"]["first"]["bound"] for r in menu), min(r["tile_zero"] for r in menu)],
            "export": [min(r["lower"]["full"]["bound"] + r["export"] - r["finish"] for r in menu),
                       min(r["export"] for r in menu)],
        }
    return dict(ports=ports, bridge=bridge, best_dma=backed, best_retained=fastest, protected=protected,
                coupled_intervals=intervals,
                archived_serial_bounds=mandatory["choices"]["causal_lower"],
                candidates=candidates, inputs={p.parent.name: sha256(value).hexdigest() for p, value in data.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--bridge", type=int, choices=(64, 256), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.ports, args.bridge), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
