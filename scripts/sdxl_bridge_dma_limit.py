"""Screen direct shortcut retention with an optimistic 2 MiB cut bound."""

import argparse
from collections import Counter
import json
from pathlib import Path

from sdxl_barrier_allocation import PhaseCalendar, allocation_frontier, serialize
from sdxl_shared_bridge_window import ARCHIVE, FRONTIER, PERSISTENT, BridgeCalendar
from sdxl_shortcut_layer_calendar import RESULT_CAPACITY, replay


class FreeLocalTransfer(BridgeCalendar):
    """Grant zero cost to the retained reads, writes and late argument stage."""

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        if kind in PERSISTENT | {"late_raw_stage"}:
            return PhaseCalendar.add(self, resource, amount, kind, *dependencies, ticks=0)
        return super().add(resource, amount, kind, *dependencies, ticks=ticks)

    def audit(self, started, finished, work):
        PhaseCalendar.audit(self, started, finished, work)

    def simulate(self, policy, capture_rows=False):
        result = PhaseCalendar.simulate(self, policy, capture_rows)
        bound = 0
        service = Counter()
        paths = []
        for resource, ticks, kind, parents in self.tasks:
            paths.append(ticks + max((paths[p] for p in parents), default=0))
            service[resource] += ticks
            if kind == "spatial_fence":
                bound = max(paths[-1], max(service.values()))
                service.clear()
                paths[:] = [0] * len(paths)
        bound += max(max(paths), max(service.values()))
        assert bound <= result["finish"]
        return dict(**result, phase_floor=bound)


def run_layout(cut, archived, dma, calendar):
    early, projected, raw = archived["static_counts"]
    placement = dict(early=early, projected_resident=projected, raw_resident=raw)
    return replay(cut, dma, 0, archived["cap"], placement, archived["order"],
                  archived["late_runs_first"], calendar_type=calendar)


def evaluate(cut, archive):
    layouts = archive["candidates"]

    def burst(dma, result, rhs):
        return BridgeCalendar(dma, result, rhs, subdivide=True)

    def optimum(menu, *, floor=False):
        if floor:
            menu = [dict(row, finish=row["phase_floor"], before_fence=0) for row in menu]
        _, frontier = allocation_frontier(menu, archive["cohorts"], RESULT_CAPACITY)
        return serialize(min(frontier, key=lambda p: (p.ticks, p.bytes)), menu)

    optimistic = []
    for subdivide in (False, True):
        def ideal(dma, result, rhs):
            return FreeLocalTransfer(dma, result, rhs, subdivide=subdivide)

        for layout in layouts:
            row = run_layout(cut, layout, 32, ideal)
            assert row and row["bytes"] == layout["bytes"]
            optimistic.append(dict(row, subdivide=subdivide))
    backing = {}
    for rate in (32, 48):
        cases = []
        for layout in layouts:
            if layout["reserved"]:
                continue
            outcome = run_layout(cut, layout, rate, burst)
            assert outcome["reserved"] == 0 and outcome["bytes"] == layout["bytes"]
            cases.append(outcome)
        backing[rate] = optimum(cases)
    return dict(cut=cut["name"], layouts=len(layouts), tiles=archive["cohorts"], backing=backing,
                optimistic_replay=optimum(optimistic), certified_floor=optimum(optimistic, floor=True),
                local_layouts=len(optimistic), first_burst_case=len(layouts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cuts = {row["name"]: row for row in json.loads(FRONTIER.read_bytes())["cuts"]}
    result = [evaluate(cuts[row["cut"]], row)
              for row in json.loads(ARCHIVE.read_bytes())["results"] if row["reader"] == 0]
    print(result, flush=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
