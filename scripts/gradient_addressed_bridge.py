"""Price a bidirectional exact BF16 move that holds both named endpoints."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from gradient_argument_handoff import LeaseAudit, Measured, MeasuredResult
from gradient_streamed_landing import (
    ARENA, PANEL, RAW_BYTES, ROOT, ROWS, Calendar, exact_source, independent_source,
    make_calendar, prepare, ticks,
)


REPORTS = ROOT / "reports/statistics"
PARENT = REPORTS / "2026-12-20-gradient-argument-handoff/result.json.gz"
STREAMED = REPORTS / "2026-12-20-gradient-streamed-landing/result.json"
CAPACITY = 2 * 1024**2
BANK_LINE = 32
WIDE_PORT = 256
GRADIENT_ARGUMENT = 1024**2
RELAY_ARGUMENT = GRADIENT_ARGUMENT + PANEL * PANEL * 2
FORWARD = "raw_spill"
RELOAD = "raw_gradient_operand"
NATIVE_RESULT = ("partial_read", "partial_write", "fc2_result", "gradient_return")
TRANSFER_FIELDS = ("finish", "first_full_row", "forward_finish", "peak", "completions_sha256")


class AddressedBridge(LeaseAudit, Calendar):
    """Keep native clients on their ports while physically coupling each move."""

    def __init__(self, dma, result, rhs, link, panels, handoff, ingress_slots):
        super().__init__(dma, result, rhs)
        self.rates["move"] = link
        self.lhs_limit = 2
        self.handoff = handoff
        self.ingress_slots = ingress_slots
        self.landing = []
        self.store_source = {}
        self.argument_writes = []
        self.packets_per_panel = ROWS // 2
        self.partial_base = 0
        self.fc2_base = ROWS * PANEL * 4
        self.gradient_base = 2 * self.fc2_base
        self.spill_base = self.gradient_base + panels * PANEL * PANEL * 4
        self.addresses = {}
        self.spills = {}
        self.reloads = {}
        self.native_count = Counter()
        self.pending_reload = None
        self.staged = {}

    def record_result(self, job, base, size, mode):
        assert base % WIDE_PORT == size % WIDE_PORT == 0
        assert base + size <= CAPACITY
        banks = {(word % (WIDE_PORT // BANK_LINE))
                 for word in range(base // BANK_LINE, (base + WIDE_PORT) // BANK_LINE)}
        assert len(banks) == WIDE_PORT // BANK_LINE
        self.addresses[job] = base, size, mode
        return job

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        add = super().add
        if kind == "raw_spill_read":
            assert self.handoff == "captured"
            # Capture only establishes readiness. The addressed copy
            # below reads this same local allocation directly.
            return add(resource, 0, "source_address_ready", *dependencies, ticks=0)
        if kind == FORWARD and resource == "result":
            address = self.spill_base + len(self.spills) * RAW_BYTES
            source = "argument" if self.handoff == "relayed" else "local"
            duration = self.move_ticks(amount, source)
            job = add("move", amount, kind, *dependencies, ticks=duration)
            self.exclusive_accesses[job] = (source, "result")
            self.spills[job] = address
            assert len(dependencies) == 1
            if source == "local":
                marker, = dependencies
                operand = next(d for d in self.tasks[marker][3] if self.tasks[d][2] == "fc2_argument")
                assert self.tasks[operand][2] == "fc2_argument"
                epilogue = next(d for d in self.tasks[operand][3] if self.tasks[d][2] == "grn_epilogue")
                origin, = self.tasks[epilogue][3]
                source_address = self.landing.index(origin) % self.ingress_slots * RAW_BYTES
            else:
                origin, = dependencies
                assert self.tasks[origin][2] == "retention_capture_store"
                source_address = RELAY_ARGUMENT
            self.store_source[job] = origin, source_address
            return self.record_result(job, address, amount, "write")
        if kind == RELOAD and resource == "result":
            origins = [dep for dep in dependencies if dep in self.spills]
            assert len(origins) == 1 and self.pending_reload is None
            origin = origins[0]
            job = add("move", amount, kind, *dependencies, ticks=self.move_ticks(amount, "argument"))
            self.exclusive_accesses[job] = ("result", "argument")
            self.pending_reload = job
            self.reloads[job] = origin
            return self.record_result(job, self.spills[origin], amount, "read")
        if kind == "gradient_operand_stage" and self.pending_reload is not None:
            move = self.pending_reload
            assert dependencies == (move,)
            self.pending_reload = None
            # The last beat of the move already lands at that operand
            # address. Keep the logical write count and the consumer edge.
            job = add(resource, amount, kind, *dependencies, ticks=0)
            self.staged[move] = job
            self.argument_writes.append(job)
            return job
        job = add(resource, amount, kind, *dependencies, ticks=ticks)
        if kind == "raw_landing":
            self.landing.append(job)
        if kind == "gradient_operand_stage":
            self.argument_writes.append(job)
        if kind in NATIVE_RESULT:
            index = self.native_count[kind]
            self.native_count[kind] += 1
            base = {
                "partial_read": self.partial_base + (index % self.packets_per_panel) * amount,
                "partial_write": self.partial_base + (index % self.packets_per_panel) * amount,
                "fc2_result": self.fc2_base + index * amount,
                "gradient_return": self.gradient_base + index * amount,
            }[kind]
            self.record_result(job, base, amount, "read" if kind == "partial_read" else "write")
        return job

    def move_ticks(self, amount, other):
        rate = min(self.rates[key] for key in ("move", "result", other))
        return ticks(amount, rate)

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        assert self.pending_reload is None and len(self.spills) == len(self.reloads) == len(self.staged)
        assert sorted(self.reloads.values()) == sorted(self.spills)
        for job, origin in self.reloads.items():
            assert finished[origin] <= started[job]
            assert self.addresses[job] == (*self.addresses[origin][:2], "read")
            assert finished[job] == finished[self.staged[job]]
        landing_index = {job: i for i, job in enumerate(self.landing)}
        for moved, (origin, address) in self.store_source.items():
            assert finished[origin] <= started[moved]
            if address < RELAY_ARGUMENT:
                index = landing_index[origin]
                following = index + self.ingress_slots
                assert address == index % self.ingress_slots * RAW_BYTES
                assert following >= len(self.landing) or finished[moved] <= started[self.landing[following]]
        if self.handoff == "relayed":
            pairs = sorted((origin, moved) for moved, (origin, _) in self.store_source.items())
            assert all(finished[move] <= started[next_origin]
                       for (_, move), (next_origin, _) in zip(pairs, pairs[1:]))
        stage_groups = [self.argument_writes[i:i + self.packets_per_panel]
                        for i in range(0, len(self.argument_writes), self.packets_per_panel)]
        issues = [i for i, (_, _, name, _) in enumerate(self.tasks) if name == "gradient_issue"]
        assert len(stage_groups) == len(issues)
        for group, issue in zip(stage_groups, issues, strict=True):
            assert len(group) == self.packets_per_panel
            assert all(finished[j] <= started[issue] for j in group)
        actual_writes = {stage: move for move, stage in self.staged.items()}
        for prev, group in zip(issues, stage_groups[1:]):
            assert all(finished[prev] <= started[actual_writes.get(j, j)] for j in group)
        assert GRADIENT_ARGUMENT + self.packets_per_panel * RAW_BYTES <= RELAY_ARGUMENT
        assert RELAY_ARGUMENT + RAW_BYTES <= CAPACITY
        # Native result traffic and the moved packets occupy distinct
        # regions. All the named accesses span all eight word banks, so
        # the exclusive result grant enforces their bank conflicts.
        assert all((job in self.spills or job in self.reloads) == (base >= self.spill_base)
                   for job, (base, _, _) in self.addresses.items())
        assert len(set(self.spills.values())) == len(self.spills)
        assert self.spill_base + len(self.spills) * RAW_BYTES <= CAPACITY

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, addressed_bytes=sum(v[1] for v in self.addresses.values()),
                    spill_base=self.spill_base, addressed_spills=len(self.spills),
                    result_reservation=self.spill_base + len(self.spills) * RAW_BYTES)


def identity(row):
    return row["traversal"], row["slots"], row["placement"]


def run_case(source, archived, rate, bridge):
    prepared = prepare(source)
    controls = {}
    candidates = []
    for case in archived["cases"]:
        mode, handoff = case["mode"], case["handoff"]
        if mode != "result":
            winner = case["best"]
            selected = ((winner, identity(winner)),)
        else:
            if handoff not in ("captured", "relayed"):
                continue
            # Freeze K-major, then preserve all raw placements and both
            # ingress depths inside that declared physical organization.
            selected = [(r, identity(r)) for r in case["rows"] if r["traversal"] == "K-major"]
        for old, (traversal, slots, placement) in selected:
            def previous(dma, result, rhs):
                if mode == "result":
                    cal = MeasuredResult(dma, result, rhs, ("local", "local"), 16, 2, share_result=True)
                else:
                    cal = Measured(dma, result, rhs)
                cal.lhs_limit = 2
                return cal

            args = (source, prepared, traversal, 4, mode == "packed", slots, placement)
            expected = make_calendar(*args, result_rate=rate, spill_port="result" if mode == "result" else "dma",
                                     calendar_type=previous, lhs_slots=2, handoff=handoff)
            assert all(expected[key] == old[key] for key in TRANSFER_FIELDS)
            if mode != "result":
                old_finish = controls.get(mode, old)
                controls[mode] = min((old_finish, old), key=lambda r: (r["finish"], r["peak"]))
                continue

            def physical(dma, result, rhs):
                return AddressedBridge(dma, result, rhs, bridge, len(source[0]) // PANEL, handoff, slots)

            measured = make_calendar(*args, result_rate=rate, spill_port="result", calendar_type=physical,
                                     lhs_slots=2, handoff=handoff)
            assert measured["peak"] == old["peak"] <= ARENA
            for key in ("fc2_argument", "fc2_issue", "fc2_program", "partial_read", "partial_write",
                        "fc2_result", "gradient_operand_stage", "gradient_issue", "gradient_return", FORWARD, RELOAD):
                assert measured["bytes"][key] == old["bytes"][key]
            assert measured["addressed_spills"] == measured["spill_count"]
            candidates.append(dict(**measured, handoff=handoff, staged_archive=old["finish"]))
    return dict(result_rate=rate, bridge=bridge, controls=controls, candidates=candidates,
                best=min(candidates, key=lambda row: (row["finish"], row["peak"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("primary", "independent"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parent = PARENT.read_bytes()
    archived = json.loads(gzip.decompress(parent))
    if args.cohort == "primary":
        rows, evidence = exact_source([json.loads(STREAMED.read_bytes())["cohorts"][0]["offset"]])
        source = rows[0]
        assert evidence == archived["capture"]
    else:
        source, evidence = independent_source()
        assert evidence == archived["transfer"]
    profiles = []
    for rate in (32, 256):
        block = next(b for b in archived["studies"] if b["cohort"] == args.cohort
                     and b["result_rate"] == rate and b["dma"] == 4 and b["lhs_slots"] == 2)
        widths = (4, 8, 16, 64) if rate == 32 else (4, *range(8, 17), 64)
        for bridge in widths:
            profiles.append(run_case(source, block, rate, bridge))
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(parent).hexdigest(),
                                          cohort=args.cohort, profiles=profiles),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
