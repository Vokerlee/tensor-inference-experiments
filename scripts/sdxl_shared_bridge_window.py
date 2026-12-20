"""Pay the retained SDXL shortcut's global trips on the actual tile DMA graph."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from sdxl_barrier_allocation import PhaseCalendar, allocation_frontier, serialize
from sdxl_shortcut_layer_calendar import RESULT_CAPACITY, replay, steps
from sdxl_shortcut_retention_frontier import MIB, ROOT, TILE


ARCHIVE = ROOT / "reports/statistics/2026-12-20-sdxl-barrier-allocation/result.json"
FRONTIER = ROOT / "reports/statistics/2026-12-20-sdxl-shortcut-frontier/result.json"
COPY_STAGE = 32 * 1024
WINDOWS = (0, 32, 64)
PERSISTENT = {"retained_raw", "retained_projected", "retained_raw_read", "retained_projected_read"}


class BridgeCalendar(PhaseCalendar):
    """Serialize bridge chunks through one reusable staging slot and shared DMA."""

    def __init__(self, dma, result, rhs, *, subdivide=False):
        super().__init__(dma, result, rhs)
        self.subdivide = subdivide
        self.copy_free = None
        self.observation = None

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        add = super().add
        if kind in PERSISTENT and amount:
            assert resource == "result" and ticks is None
            reading = kind.endswith("_read")
            for chunk in steps(amount, COPY_STAGE):
                if reading:
                    staged = add("dma", chunk, "bridge_" + kind, *dependencies, self.copy_free)
                    self.copy_free = add("result", chunk, kind, staged)
                else:
                    staged = add("result", chunk, kind, *dependencies, self.copy_free)
                    self.copy_free = add("dma", chunk, "bridge_" + kind, staged)
            return self.copy_free
        if self.subdivide and resource == "dma" and ticks is None and amount > COPY_STAGE:
            prior = None
            for chunk in steps(amount, COPY_STAGE):
                prior = add(resource, chunk, kind, *dependencies, prior)
            return prior
        return add(resource, amount, kind, *dependencies, ticks=ticks)

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, window=self.observation)

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        fence, = (i for i, task in enumerate(self.tasks) if task[2] == "spatial_fence")
        port = sorted((started[i], finished[i], i) for i, task in enumerate(self.tasks)
                      if task[0] == "dma" and task[1])
        bridge = [(start, stop, i) for start, stop, i in port if self.tasks[i][2].startswith("bridge_")]
        norm = [i for _, _, i in port if self.tasks[i][2] == "norm2_source"]
        exposed = Counter()
        blocker = None
        for i in norm:
            ready = max((finished[p] for p in self.tasks[i][3]), default=0)
            for start, stop, b in bridge:
                if stop > ready and start < started[i]:
                    exposed[self.tasks[b][2]] += min(stop, started[i]) - max(start, ready)
        for start, stop, i in port:
            kind = self.tasks[i][2]
            if start < self.fence_tick or kind.startswith("bridge_"):
                continue
            ready = max((finished[p] for p in self.tasks[i][3]), default=0)
            if ready == start:
                continue
            overlap = sum(max(0, min(bs, start) - max(br, ready)) for br, bs, _ in bridge)
            if overlap and (blocker is None or overlap > blocker["ticks"]):
                blocker = dict(task=kind, ticks=overlap, ready=ready, started=start, finished=stop)

        original = [i for i in sorted(range(len(self.tasks)), key=lambda j: (started[j], j))
                    if self.tasks[i][1]]
        resource_previous = {}
        runtime_deps = [set(task[3]) for task in self.tasks]
        for i in original:
            resource = self.tasks[i][0]
            prev = resource_previous.get(resource)
            if prev is not None:
                runtime_deps[i].add(prev)
            resource_previous[resource] = i
        # The resource order is fixed to the observed calendar. A chain
        # ending at the barrier or output can therefore be checked directly.
        observed = {}
        order_replay = {}
        zero_bridge = {}
        intrinsic = {}
        intrinsic_post = {}
        phase_load = [Counter(), Counter()]
        for i in sorted(range(len(self.tasks)), key=lambda j: (finished[j], started[j], j)):
            resource, duration, name, predecessors = self.tasks[i]
            phase = int(i > fence)
            phase_load[phase][resource] += duration
            tied = [p for p in runtime_deps[i] if finished[p] == started[i]]
            is_bridge = name.startswith("bridge_")
            observed[i] = max((observed[p] for p in tied), default=0) + (duration if is_bridge else 0)
            order_replay[i] = max((order_replay[p] for p in runtime_deps[i]), default=0) + duration
            zero_bridge[i] = max((zero_bridge[p] for p in runtime_deps[i]), default=0)
            zero_bridge[i] += 0 if is_bridge else duration
            intrinsic[i] = max((intrinsic[p] for p in predecessors), default=0) + duration
            intrinsic_post[i] = max((intrinsic_post[p] for p in predecessors if p > fence), default=0) + duration
        final, = (i for i, task in enumerate(self.tasks) if task[2] == "row_ready")
        assert order_replay[fence] == self.fence_tick and order_replay[final] == finished[final]
        floors = [max(intrinsic[fence], *phase_load[0].values()),
                  max(intrinsic_post[final], *phase_load[1].values())]
        assert sum(floors) <= finished[final]
        self.observation = dict(
            fence_bridge_chain=observed[fence], export_bridge_chain=observed[final],
            fixed_order_zero_bridge=zero_bridge[final],
            phase_service_floor=floors,
            norm2_wait_for_bridge=dict(exposed), most_delayed_dma_task=blocker,
            norm2_read_window=[min(started[i] for i in norm), max(finished[i] for i in norm)],
            bridge_intervals=[[self.tasks[i][2], start, stop] for start, stop, i in bridge],
        )



def candidate(cut, prior, *, deferred=False, subdivide=False):
    early, projected, raw = prior["static_counts"]
    placement = dict(early=early, projected_resident=projected, raw_resident=raw)

    def factory(dma, result, rhs):
        return BridgeCalendar(dma, result, rhs, subdivide=subdivide)

    # The projected restore occupies its own rows in the existing BF16
    # shortcut result window. Give restored raw values a distinct region
    # until their existing reload and staging have completed.
    extra = (COPY_STAGE + raw * cut["k"] * 2) if projected or raw else 0
    if prior["result_peak"] + extra > RESULT_CAPACITY:
        return None
    outcome = replay(cut, 32, 0, prior["cap"], placement, prior["order"],
                     prior["late_runs_first"], calendar_type=factory,
                     defer_projected_read=deferred)
    assert outcome is not None
    if not projected and not raw and not subdivide:
        assert outcome["completions_sha256"] == prior["completions_sha256"]
    volume = sum(size for name, size in outcome["bytes"].items() if name.startswith("bridge_"))
    assert volume == 2 * outcome["reserved"]
    assert {name: size for name, size in outcome["bytes"].items() if not name.startswith("bridge_")} == prior["bytes"]
    return dict(**outcome, before_delay=outcome["before_fence"] - prior["before_fence"],
                after_delay=outcome["after_fence"] - prior["after_fence"],
                extra_result_reservation=extra, projected_deferred=deferred, subdivide=subdivide)


def select(menu, layers):
    _, frontier = allocation_frontier(menu, layers, max(WINDOWS) * MIB)
    return [dict(quota_mib=quota, **serialize(min(
        (row for row in frontier if row.bytes <= quota * MIB),
        key=lambda row: (row.ticks, row.bytes),
    ), menu)) for quota in WINDOWS]


def compare(cut, existing):
    original = existing["candidates"]
    full = []
    anchored = []
    for i, record in enumerate(original):
        for subdivide in (False, True):
            early = candidate(cut, record, subdivide=subdivide)
            late = candidate(cut, record, subdivide=subdivide, deferred=True) if record["static_counts"][1] else None
            if early is None:
                continue
            full.append(dict(parent=i, **early))
            if late is not None:
                assert early["bytes"] == late["bytes"]
                full.append(dict(parent=i, **late))
                old_dma = record["service_by_resource"]["dma"]
                assert all(row["service_by_resource"]["dma"] == old_dma + row["reserved"] // 16
                           for row in (early, late))
                anchored.append(dict(parent=i, subdivided=subdivide,
                                     barrier=early["finish"], join=late["finish"],
                                     barrier_reads=early["window"]["norm2_wait_for_bridge"],
                                     join_reads=late["window"]["norm2_wait_for_bridge"]))
    result = []
    for subdivide in (False, True):
        indices = [i for i, row in enumerate(full) if row["subdivide"] == subdivide]
        group = [full[i] for i in indices]
        best = select(group, existing["cohorts"])
        anchor = [row for row in anchored if row["subdivided"] == subdivide]
        result.append(dict(subdivide=subdivide, winners=best,
                           most_helps=min(anchor, key=lambda row: row["barrier"] - row["join"]),
                           most_hurts=max(anchor, key=lambda row: row["barrier"] - row["join"]),
                           pairs=len(anchor),
                           retention_routes_rejected_by_floor=sum(
                               sum(row["window"]["phase_service_floor"]) > best[0]["ticks"] / existing["cohorts"]
                               for row in group if row["reserved"]
                           ),
                           retention_routes=sum(bool(row["reserved"]) for row in group),
                           case_indices=indices))
        print(cut["name"], subdivide, [(r["quota_mib"], r["ticks"], r["persistent_bytes"]) for r in best],
              flush=True)
    return dict(cut=cut["name"], k=cut["k"], rows=cut["rows"], original_profiles=existing["profiles"],
                sweeps=result, cases=full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = ARCHIVE.read_bytes()
    archived = json.loads(source)
    cuts = {row["name"]: row for row in json.loads(FRONTIER.read_bytes())["cuts"]}
    cases = [compare(cuts[row["cut"]], row) for row in archived["results"] if row["reader"] == 0]
    output = dict(archive_sha256=sha256(source).hexdigest(),
                  staging_bytes=COPY_STAGE, cases=cases)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
