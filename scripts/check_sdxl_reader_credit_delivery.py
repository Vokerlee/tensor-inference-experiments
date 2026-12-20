"""Price delivery of a mandatory last-read event at the SDXL address fork."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_sdxl_late_tail_binding import BindCredit, ReservedBindCalendar
from sdxl_checkpoint_range_spill import ROWS, summarize
from sdxl_groupnorm_prefix_window import ROOT
from sdxl_prefix_queue_observation import DEPENDENCY, SOURCE_CHANNELS, run


PARENT = ROOT / "reports/statistics/2026-12-20-sdxl-late-tail-binding/result.json.gz"
PROFILE = "sdxl-128-2"
COSTS = ("ideal", "sideband", "vector")


class DeliveryCalendar(ReservedBindCalendar):
    """Use one separate control tick for a dedicated last-reader credit."""

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        if kind == "tail_destination_guard":
            if self.delivery == "sideband":
                self.rates["credit_control"] = 1
                resource, ticks = "credit_control", 1
            elif self.delivery == "ideal":
                ticks = 0
        return super().add(resource, amount, kind, *dependencies, ticks=ticks)


@dataclass(frozen=True)
class DeliveryCredit(BindCredit):
    delivery: str = "vector"

    @property
    def calendar(self):
        return DeliveryCalendar

    def release(self, cal):
        cal.delivery = self.delivery
        return super().release(cal)


def branches(contract, fixture, cost):
    ready = fixture.index(0)
    credit = DeliveryCredit(fixture, ready, True, reserved=True, delivery=cost)
    template = (2, (0, 1), (False, False), False, False, True)
    candidates = [run(contract, 128, 2, template, priorities=("fifo",), credit=credit,
                      checkpoint_tail_rows=ROWS, bind_tail=target, hoist_producer=True)
                  for target in ("resident", "spill")]
    assert all(row is not None for row in candidates)
    local, backed = candidates
    first, second = local["events"], backed["events"]
    gate = second["tail_guard"]
    retired = second["conflict_retired"]
    assert first["tail_guard"] == gate and first["tail_prefix"] == second["tail_prefix"]
    # A registered event must have completed before the sideband
    # compare-and-route tick. The legacy vector check samples at its end.
    visible = retired < gate if cost == "sideband" else retired <= gate
    if visible:
        assert first["conflict_retired"] == retired
    else:
        assert first["conflict_retired"] >= gate
    outcomes = [summarize(row, name, ready) for row, name in
                zip(candidates, ("resident_late", "split_late"), strict=True)]
    assert outcomes[1]["backing"] - outcomes[0]["backing"] == 2 * 128 * 1024
    return dict(gate=gate, retired=retired, visible=visible, common_prefix=second["tail_prefix"],
                resident=outcomes[0], backing=outcomes[1], selected=outcomes[int(not visible)])


def metrics(row):
    return tuple(row[key] for key in ("finish", "early", "backing"))


def evaluate():
    payload = PARENT.read_bytes()
    archived = json.loads(gzip.decompress(payload))
    original, hoisted = (archived[phase][PROFILE] for phase in ("fenced", "hoisted"))
    gate = original["original_gate"]
    worlds = dict(together=(0, 0), conflict_first=(0, gate + 32768),
                  near=(gate + 4096, 0), late=(gate + 32768, 0))
    source = DEPENDENCY.read_bytes()
    cut = next(c for c in json.loads(source)["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    cases = {}
    for name, fixture in worlds.items():
        fixed = original["results"]["fastest_neighbor"]["cases"][name]
        trials = {cost: branches(contract, fixture, cost) for cost in COSTS}
        parent = hoisted["late"][name]["true"]
        audit = trials["vector"]
        assert parent["guard"] == audit["gate"] and parent["release"] == audit["retired"]
        assert [metrics(row) for row in parent["options"]] == [metrics(audit[key]) for key in ("resident", "backing")]
        assert all(trial["selected"]["early"] <= fixed["early_limit"] for trial in trials.values())
        cases[name] = dict(limit=fixed["early_limit"], static=fixed["static"], oracle=fixed["oracle"], trials=trials)

    # Keep open-loop destination binding in the static menu. It can
    # either always wait for the lease or always use backing. Schedules
    # get the same layout, clocking and tight ready-half deadline.
    choices = {"archived": [row["static"] for row in cases.values()]}
    for key in ("resident", "backing"):
        choices[key] = [row["trials"]["ideal"][key] for row in cases.values()]
    eligible = {key: rows for key, rows in choices.items()
                if all(row["early"] <= case["limit"] for row, case in zip(rows, cases.values(), strict=True))}
    informed_floor = [
        min(case["oracle"]["finish"], *(rows[i]["finish"] for rows in choices.values()
                                         if rows[i]["early"] <= case["limit"]))
        for i, case in enumerate(cases.values())
    ]
    regret = {key: [row["finish"] - floor for row, floor in zip(rows, informed_floor, strict=True)]
              for key, rows in eligible.items()}
    strongest = min(regret, key=lambda key: (max(regret[key]), sum(regret[key]), key))
    for i, row in enumerate(cases.values()):
        row["best_common"] = eligible[strongest][i]
        row["informed_floor"] = informed_floor[i]
    return dict(parent_sha256=sha256(payload).hexdigest(), dependency_sha256=sha256(source).hexdigest(),
                static_regret=regret, common_static=strongest, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(), sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
