"""Schedule three frozen SANA layouts through a shared DMA and matrix context."""

import argparse
from collections import Counter
import heapq
from hashlib import sha256
import json
from pathlib import Path

from residual_layer_placement import (
    ARGUMENT_CAPACITY, BANK_WORD, FP32_WORD, RHS_BLOCK, Shape, ceil_div, groups,
)


CONTEXT_ROWS = 128
GEOMETRIES = (("narrow", 32, 256, 256), ("wide", 256, 256, 256))
LAYOUTS = ("complete", "cohort", "panel_backing")
PRIORITIES = ("fifo", "critical", "drain")


class Calendar:
    def __init__(self, dma, result, rhs):
        self.rates = {"dma": dma, "result": result, "matrix": rhs, "vector": 128}
        self.tasks = []
        self.task_bytes = []
        self.bytes = Counter()
        self.exclusive_accesses = {}

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        earlier = sorted({d for d in dependencies if d is not None})
        duration = ticks if ticks is not None else ceil_div(amount, self.rates[resource])
        self.bytes[kind] += amount
        self.tasks.append((resource, duration, kind, earlier))
        self.task_bytes.append(amount)
        return len(self.tasks) - 1

    def join(self, *dependencies):
        return self.add("vector", 0, "barrier", *dependencies, ticks=0)

    def simulate(self, policy, capture_rows=False):
        size = len(self.tasks)
        dependents = [[] for _ in self.tasks]
        remaining = []
        work = Counter()
        for i, (resource, ticks, _, predecessors) in enumerate(self.tasks):
            remaining.append(len(predecessors))
            work[resource] += ticks
            for pred in predecessors:
                dependents[pred].append(i)
        locks = [frozenset((task[0], *self.exclusive_accesses.get(i, ())))
                 for i, task in enumerate(self.tasks)]
        for i, (resource, ticks, _, _) in enumerate(self.tasks):
            for other in locks[i] - {resource}:
                work[other] += ticks

        critical = [0] * size
        for i in reversed(range(size)):
            critical[i] = self.tasks[i][1] + max((critical[j] for j in dependents[i]), default=0)

        def rank(job):
            kind = self.tasks[job][2]
            if policy == "fifo":
                return 0, job
            if policy == "drain":
                return kind not in ("row_read", "output_store", "fp32_write"), -critical[job], job
            return -critical[job], job

        queues = {frozenset((resource,)): [] for resource in self.rates}
        active = []
        busy = set()
        started = [None] * size
        finished = [None] * size

        def ready(i):
            resource, ticks, _, _ = self.tasks[i]
            if not ticks:
                heapq.heappush(active, (now, i))
                started[i] = now
            else:
                heapq.heappush(queues.setdefault(locks[i], []), (rank(i), i))

        now = 0
        for i, count in enumerate(remaining):
            if count == 0:
                ready(i)
        done = 0
        while done < size:
            while active and active[0][0] == now:
                _, i = heapq.heappop(active)
                resource, ticks, _, _ = self.tasks[i]
                if ticks:
                    busy.difference_update(locks[i])
                finished[i] = now
                done += 1
                for other in dependents[i]:
                    remaining[other] -= 1
                    if remaining[other] == 0:
                        ready(other)
            available = [(ports, queue) for ports, queue in queues.items()
                         if queue and ports.isdisjoint(busy)]
            if self.exclusive_accesses:
                available.sort(key=lambda item: item[1][0])
            for ports, queue in available:
                if ports.isdisjoint(busy):
                    _, job = heapq.heappop(queue)
                    started[job] = now
                    busy.update(ports)
                    heapq.heappush(active, (now + self.tasks[job][1], job))
            if active:
                now = active[0][0]
            elif done < size:
                raise ValueError("unresolved schedule")
        self.audit(started, finished, work)
        row_end = [finished[i] for i, task in enumerate(self.tasks) if task[2] == "row_ready"]
        summary = dict(policy=policy, finish=now, first_full_row=min(row_end),
                       critical_path=max(critical), service_by_resource=dict(work),
                       completions_sha256=sha256(json.dumps(finished, separators=(",", ":")).encode()).hexdigest())
        if capture_rows:
            summary["row_ticks"] = row_end
        return summary

    def audit(self, started, finished, work):
        intervals = {resource: [] for resource in work}
        for i, (resource, ticks, _, predecessors) in enumerate(self.tasks):
            if finished[i] - started[i] != ticks or any(finished[j] > started[i] for j in predecessors):
                raise ValueError("duration or predecessor violation")
            if ticks:
                ports = {resource, *self.exclusive_accesses.get(i, ())}
                for port in ports:
                    intervals[port].append((started[i], finished[i]))
        for spans in intervals.values():
            spans.sort()
            if any(end > other_start for (_, end), (other_start, _) in zip(spans, spans[1:])):
                raise ValueError("shared port overlap")


class Projection:
    """One matrix lane, one shared DMA, one result bank and one vector lane."""

    def __init__(self, shape, plan, calendar, *, reuse_singleton=False):
        self.reuse_singleton = reuse_singleton
        self.shape = shape
        self.plan = plan
        self.cal = calendar
        self.core = None
        self.lhs_head = [None, None]
        self.lhs_body = None
        self.rhs_stage = [None, None]
        self.staging_slot = [None, None]
        self.lhs_epoch = self.rhs_epoch = self.vector_epoch = 0
        self.last_drain = None
        self.done = {}
        self.feedback = {}
        self.retired_rows = {}

    def lhs(self, rows, width):
        # Each wave swaps the leading K block with one prefetch slice.
        slot = self.lhs_epoch % 2
        head = self.cal.add("dma", rows * BANK_WORD, "lhs", self.lhs_head[slot])
        body = self.cal.add("dma", rows * (width - 1) * BANK_WORD, "lhs",
                            self.lhs_body, head) if width > 1 else None
        self.lhs_epoch += 1
        return head, body, slot

    def staged_rhs(self, width):
        slot = self.rhs_epoch % 2
        load = self.cal.add("dma", width * RHS_BLOCK, "rhs", self.rhs_stage[slot])
        self.rhs_epoch += 1
        return load, slot

    def issue_chunk(self, rows, start_k, stop_k, lhs, rhs_load, *, reuse_weights=False):
        head, body, _ = lhs
        final_predecessor = self.core
        for k in range(start_k, stop_k):
            local_rhs = rhs_load
            if reuse_weights:
                assert stop_k == start_k + 1 and self.core is not None
                setup = self.core
            else:
                if local_rhs is None:
                    local_rhs, slot = self.staged_rhs(1)
                setup = self.cal.add("matrix", RHS_BLOCK, "rhs_program", local_rhs, self.core)
                if rhs_load is None:
                    self.rhs_stage[slot] = setup
            final_predecessor = setup
            self.core = self.cal.add("matrix", rows * BANK_WORD, "issue", setup,
                                     head if k == start_k else body, ticks=rows)
        return self.core, final_predecessor

    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        rows = last - first
        if start_k:
            earlier = self.feedback.pop((panel, first))
            self.core = self.cal.add("result", rows * FP32_WORD, "fp32_read", earlier, self.core)
        matrix_end, final_predecessor = self.issue_chunk(
            rows, start_k, stop_k, lhs, rhs_load, reuse_weights=reuse_weights,
        )
        if stop_k < self.shape.k_blocks:
            self.core = self.cal.add("result", rows * FP32_WORD, "fp32_write",
                                     self.core, self.last_drain)
            self.feedback[panel, first] = self.core
        else:
            consumers = []
            for row in range(first, last):
                slot = self.vector_epoch % 2
                skip = self.cal.add("dma", BANK_WORD, "skip", self.staging_slot[slot], final_predecessor)
                joined = self.cal.add("vector", 2 * BANK_WORD, "rounded_join", skip, matrix_end, ticks=2)
                if backing:
                    write = self.cal.add("dma", BANK_WORD, "output_store", joined)
                else:
                    write = self.cal.add("result", BANK_WORD, "output_store", joined, self.last_drain)
                self.done[row, panel] = write
                consumers.append(joined)
                self.staging_slot[slot] = write
                self.vector_epoch += 1
                if panel + 1 == self.shape.panels:
                    self.drain(row, backing)
            # The near-core vector may be overwritten once all previous joins use it.
            self.core = self.cal.join(*consumers)
        return matrix_end, final_predecessor

    def drain(self, row, backing):
        complete = self.cal.join(*(self.done.pop((row, p)) for p in range(self.shape.panels)))
        final = self.cal.add("dma" if backing else "result",
                             self.shape.panels * BANK_WORD, "row_read", complete)
        self.retired_rows[row] = self.cal.add("vector", 0, "row_ready", final, ticks=0)
        return final

    def retire_cohort(self, first, last):
        return self.cal.join(*(self.retired_rows[row] for row in range(first, last)))

    def build(self):
        plan = self.plan
        shape = self.shape
        full_k = shape.k_blocks
        tile = plan["rows"]
        if plan["order"] == "panel_backing":
            release_rhs = None
            for pfirst, plast in groups(shape.panels, plan["pinned_panels"]):
                rhs = self.cal.add("dma", (plast - pfirst) * full_k * RHS_BLOCK, "rhs", release_rhs)
                for first, last in groups(shape.rows, tile):
                    lhs = self.lhs(last - first, full_k)
                    for panel in range(pfirst, plast):
                        end, release_rhs = self.chunk(panel, first, last, 0, full_k, lhs, True, rhs)
                    self.lhs_head[lhs[2]] = self.lhs_body = end
        else:
            pinned = [self.cal.add("dma", full_k * RHS_BLOCK, "rhs")
                      for _ in range(plan["pinned_panels"])]
            for first, last in groups(shape.rows, tile):
                for start_k, stop_k in groups(full_k, plan["span"]):
                    width = stop_k - start_k
                    lhs = self.lhs(last - first, width)
                    for panel in range(shape.panels):
                        slot = None
                        rhs = pinned[panel] if panel < len(pinned) else None
                        if rhs is None and plan["rhs_stage"] == "span":
                            rhs, slot = self.staged_rhs(width)
                        for a, b in groups(last - first, CONTEXT_ROWS):
                            reuse = self.reuse_singleton and width == 1 and a > 0
                            end, last_setup = self.chunk(panel, first + a, first + b, start_k,
                                                         stop_k, lhs, False, rhs, reuse_weights=reuse)
                        if slot is not None:
                            self.rhs_stage[slot] = last_setup
                    self.lhs_head[lhs[2]] = self.lhs_body = end
                self.last_drain = self.retire_cohort(first, last)
        if self.done or self.feedback or len(self.retired_rows) != shape.rows:
            raise ValueError("unconsumed state or rows")


def run(shape, plan, dma, result, rhs):
    cal = Calendar(dma, result, rhs)
    projection = Projection(shape, plan, cal)
    projection.build()
    reads = cal.bytes["row_read"] if plan["order"] == "panel_backing" else 0
    stores = cal.bytes["output_store"] if plan["order"] == "panel_backing" else 0
    actual = (cal.bytes["lhs"] + cal.bytes["rhs"] + cal.bytes["skip"] + reads + stores,
              cal.bytes["fp32_read"] + cal.bytes["fp32_write"], cal.bytes["rhs_program"])
    expected = tuple(plan[key] for key in ("backing_bytes", "feedback_bytes", "rhs_program_bytes"))
    if actual != expected:
        raise ValueError(f"{plan['order']} inventory mismatch: {actual} != {expected}")
    if cal.bytes["issue"] != shape.rows * shape.panels * shape.k_blocks * BANK_WORD:
        raise ValueError("changed GEMM issue count")
    return dict(order=plan["order"], tasks=len(cal.tasks), bytes=dict(cal.bytes),
                schedules=[cal.simulate(p) for p in PRIORITIES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = args.parent.read_bytes()
    source = json.loads(payload)
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == CONTEXT_ROWS and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    plans = [p for p in control["best"] if p["backing_cost"] == 8 and p["rhs_setup_cost"] == 1]
    if set(p["order"] for p in plans) != set(LAYOUTS):
        raise ValueError("incomplete frozen comparison")
    if any(p["argument_bytes"] > ARGUMENT_CAPACITY or p["result_bytes"] > 2 * 1024**2 for p in plans):
        raise ValueError("archived reservation exceeds capacity")
    results = [dict(ports=name, dma_B_per_tick=dma, result_B_per_tick=result, rhs_B_per_tick=rhs,
                    comparison=[run(shape, p, dma, result, rhs) for p in plans])
               for name, dma, result, rhs in GEOMETRIES]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "result.json").write_text(json.dumps(
        dict(status="complete", parent_sha256=sha256(payload).hexdigest(),
             source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
             plans=plans, results=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
