"""Check whether freed addresses replace backing traffic at their consumers."""

import argparse
import gzip
import json
from pathlib import Path

from residual_layer_placement import ARGUMENT_CAPACITY, BANK_WORD, RHS_BLOCK, ceil_div
from route_order_format_control import PARENT, source_plan
from route_order_repair import objective, scores
from route_order_transfer import sana_endpoints
from sana_feedback_format_service import (
    ARCHIVE, GEOMETRY, GROUP, QUOTA, RATES, Shape, actor, phased_tail, static_counts,
)
from sana_retained_qkv import TILE
from sdxl_shared_bridge_window import ARCHIVE as SDXL_ARCHIVE


ROOT = ARCHIVE.parents[1]
DEADLINES = {"first": 900_000, "raw": 1_324_536}
PLACEMENTS = {"early_recycled": (True, True), "early_fixed": (True, False),
              "deferred": (False, False)}


def forecast(shape, raw, group, slots, early, recycle):
    row_bytes = shape.panels * BANK_WORD
    early_width = (ARGUMENT_CAPACITY - TILE * row_bytes -
                   raw.pinned_panels * shape.k_blocks * RHS_BLOCK) // (shape.panels * RHS_BLOCK)
    early_reads = ceil_div(3 * shape.panels, early_width) if early else 0
    late_reads = ceil_div(3 * shape.panels, group)
    early_saved = min(TILE, slots) if early else 0
    late_start = TILE if early else 0
    late_saved = slots - early_saved + (early_saved if recycle else 0)
    assert slots <= TILE + 1 and raw.rows + TILE <= shape.rows
    return dict(
        early_read_groups=early_reads, late_read_groups=late_reads,
        early_rows=early_saved, late_rows=late_saved,
        bridge_norm_store=(shape.rows - early_saved - late_saved) * row_bytes,
        qkv_lhs=((late_start - early_saved) * early_reads +
                 (shape.rows - late_start - late_saved) * late_reads) * row_bytes,
    )


def sana():
    cohort, resource = [json.loads(p.read_bytes()) for p in (ARCHIVE, GEOMETRY)]
    anchor = json.loads(gzip.decompress(PARENT.read_bytes()))["controls"][0]["best"]
    assert all(row["passes"] == 16 for row in anchor["cohort"])
    shape = Shape(**resource["shape"])
    raw = actor(next(x["plan"] for x in cohort["cases"] if x["label"] == "paid_512"))
    tail = phased_tail(shape, cohort["receivers"],
                       dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    counts = static_counts(anchor["pattern"], raw.rows // GROUP)
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    price_path = ROOT / "2026-12-20-route-order-repair/formats.json"
    previous = json.loads(price_path.read_bytes())
    reserve = previous["cases"][0]["reservation"] + QUOTA * shape.panels * BANK_WORD
    assert previous["deadlines"] == DEADLINES and previous["pattern"] == anchor["pattern"]
    results = []
    for slots in (TILE - 1, TILE, TILE + 1):
        capacity = reserve + slots * shape.panels * BANK_WORD
        cases = []
        for label, (early, recycle) in PLACEMENTS.items():
            prediction = forecast(shape, raw, tail["panel_group"], slots, early, recycle)
            cal, result, price = source_plan(shape, raw, tail, counts, capacity, False,
                                             early=early, recycle=recycle)
            assert result["retained"] == slots
            assert price["reservation"] == previous["cases"][0]["reservation"]
            assert prediction["early_rows"] + prediction["late_rows"] == result["unique_retained"]
            measured = {key: result["traffic"][key] for key in ("bridge_norm_store", "qkv_lhs")}
            assert all(prediction[key] == value for key, value in measured.items())
            endpoints = sana_endpoints(cal)
            calendars = [dict(policy=policy, **scores(times[1], endpoints, suffix))
                         for policy, times in cal.traces.items()]
            best = min(calendars, key=lambda row: objective(row, DEADLINES))
            cases.append(dict(placement=label, forecast=prediction, measured=measured, best=best,
                              feasible=objective(best, DEADLINES)[0] == 0))
        winner = min(cases, key=lambda row: objective(row["best"], DEADLINES))
        results.append(dict(slots=slots, capacity=capacity, cases=cases,
                            winner=winner["placement"] if winner["feasible"] else None))
    return dict(deadlines=DEADLINES, cases=results)


def sdxl():
    baseline = json.loads(SDXL_ARCHIVE.read_bytes())["results"]
    bridge_path = ROOT / "2026-12-20-sdxl-shared-bridge-window/result.json.gz"
    paid = json.loads(gzip.decompress(bridge_path.read_bytes()))
    results = []
    for cut in paid["cases"]:
        parent = next(row for row in baseline if row["cut"] == cut["cut"] and row["reader"] == 0)
        pairs = []
        for row in cut["cases"]:
            early, projected, raw = row["static_counts"]
            if not projected or raw or early % 256 or row["subdivide"]:
                continue
            old = next(before for before in parent["candidates"]
                       if before["static_counts"] == [early, 0, 0]
                       and before["order"] == row["order"] and before["late_runs_first"] == row["late_runs_first"]
                       and before["cap"] == row["cap"])
            removed = sum(old["bytes"][kind] - row["bytes"][kind]
                          for kind in ("projected_spill", "projected_reload"))
            added = sum(row["bytes"][kind] for kind in ("bridge_retained_projected", "bridge_retained_projected_read"))
            assert removed == added == 2 * projected * parent["n"] * 2
            assert old["service_by_resource"]["dma"] == row["service_by_resource"]["dma"]
            pairs.append(row["finish"] - old["finish"])
        assert pairs
        quota = 32
        resident = next(row["pooled"] for row in parent["profiles"] if row["quota_mib"] == quota)
        read = next(row for row in cut["sweeps"] if not row["subdivide"])
        bridged = next(row for row in read["winners"] if row["quota_mib"] == quota)
        results.append(dict(cut=cut["cut"], matched_pairs=len(pairs), net_dma_forecast=0,
                            same_order_tick_delta=[min(pairs), max(pairs)],
                            resident_ticks=resident["ticks"], bridged_ticks=bridged["ticks"],
                            bridged_retained=bridged["persistent_bytes"]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = dict(sana=sana(), sdxl=sdxl())
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
