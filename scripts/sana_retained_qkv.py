"""Price keeping normalized rows on the result port through QKV projection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import (
    ARGUMENT_CAPACITY, BANK_WORD, FP32_WORD, RHS_BLOCK, groups,
)
from sana_native_receiver import NativeBridge, QUOTAS, phased_tail
from sana_ordered_consumer import CAPACITY, ConsumerCalendar, INPUT, REPORTS, TIMED


PARENT = REPORTS / "2026-12-20-sana-native-receiver" / "result.json"
TILE = 128
OUTPUT_SLOTS = 2


class RetainingBridge(NativeBridge):
    def __init__(self, shape, plan, calendar, retained):
        super().__init__(shape, plan, calendar, eager=True)
        self.retained = retained

    def normalize(self, ready):
        if len(self.prepared) < self.retained:
            norm = self.cal.add("vector", 0, "layernorm_and_modulation", ready, ticks=self.norm_ticks)
            return self.cal.add("result", self.row_bytes, "retained_norm_store", norm)
        return super().normalize(ready)


def projection_reservation(tile, panel_group, panels):
    argument = tile * panels * BANK_WORD + panel_group * panels * RHS_BLOCK
    result = OUTPUT_SLOTS * tile * (FP32_WORD + BANK_WORD)
    return argument, result


def qkv_calendar(cal, shape, retained, start, tile, panel_group, *, input_loader=None,
                 row_start=0, row_stop=None, track_tiles=False):
    """Reuse the normalized tile for each weight panel resident in its group."""
    panels = shape.panels
    rhs_panels = 3 * panels
    row_bytes = panels * BANK_WORD
    last_matrix = start
    last_pull = start
    argument_release = start
    output_release = [start] * OUTPUT_SLOTS
    turn = 0
    row_stop = shape.rows if row_stop is None else row_stop
    tile_writes = {}

    for pfirst, plast in groups(rhs_panels, panel_group):
        weights = cal.add("dma", (plast - pfirst) * panels * RHS_BLOCK, "qkv_rhs", last_matrix)
        for lo, hi in groups(row_stop - row_start, tile):
            first, last = lo + row_start, hi + row_start
            rows = last - first
            if input_loader is None:
                cached = max(0, min(last, retained) - first)
                local = cal.add("result", cached * row_bytes, "retained_norm_load", argument_release) if cached else None
                external = cal.add("dma", (rows - cached) * row_bytes, "qkv_lhs", argument_release) if rows > cached else None
            else:
                local, external = input_loader(first, last, argument_release)
            for _ in range(pfirst, plast):
                slot = turn % OUTPUT_SLOTS
                for k in range(panels):
                    deps = (weights, local, external, last_pull, output_release[slot]) if k == 0 else ()
                    setup = cal.add("matrix", RHS_BLOCK, "qkv_program", last_matrix, *deps)
                    last_matrix = cal.add("matrix", rows * BANK_WORD, "qkv_issue", setup, ticks=rows)
                last_pull = cal.add("result", rows * FP32_WORD, "qkv_return", last_matrix)
                cast = cal.add("vector", rows * BANK_WORD, "qkv_cast", last_pull, ticks=rows)
                output_release[slot] = cal.add("dma", rows * BANK_WORD, "qkv_store", cast)
                if track_tiles:
                    tile_writes.setdefault(first, []).append(output_release[slot])
                turn += 1
            argument_release = last_matrix
    if track_tiles:
        assert all(len(tasks) == rhs_panels for tasks in tile_writes.values())
        return {first: cal.join(*tasks) for first, tasks in tile_writes.items()}
    return {}


def inventory_check(cal, shape, comparison, retained, group_width):
    for key, value in comparison["bytes"].items():
        assert cal.bytes[key] == value, key
    panels = shape.panels
    groups_count = len(groups(3 * panels, group_width))
    row_bytes = panels * BANK_WORD
    assert cal.bytes["retained_norm_store"] == retained * row_bytes
    assert cal.bytes["bridge_norm_store"] == (shape.rows - retained) * row_bytes
    assert cal.bytes["qkv_lhs"] == groups_count * (shape.rows - retained) * row_bytes
    assert cal.bytes["retained_norm_load"] == groups_count * retained * row_bytes
    assert cal.bytes["qkv_rhs"] == 3 * panels**2 * RHS_BLOCK
    matrix_tiles = len(groups(shape.rows, TILE))
    assert cal.bytes["qkv_program"] == matrix_tiles * 3 * panels**2 * RHS_BLOCK
    assert cal.bytes["qkv_issue"] == shape.rows * 3 * panels**2 * BANK_WORD
    assert cal.bytes["qkv_return"] == 2 * cal.bytes["qkv_store"] == 6 * shape.output


def build_calendar(shape, plan, comparison, profile, tail, quota, keep,
                   calendar_type=ConsumerCalendar):
    cal = calendar_type(
        profile["dma_B_per_tick"], profile["result_B_per_tick"], profile["rhs_B_per_tick"], quota,
    )
    row_bytes = shape.panels * BANK_WORD
    consumed_result = plan["result_bytes"] + quota * row_bytes
    group_width = tail["panel_group"]
    argument, downstream_result = projection_reservation(TILE, group_width, shape.panels)
    assert argument <= ARGUMENT_CAPACITY
    available = CAPACITY - max(consumed_result, downstream_result)
    assert available >= 0
    retained = min(shape.rows, available // row_bytes) if keep else 0
    projection = RetainingBridge(shape, plan, cal, retained)
    projection.build()
    phase = cal.join(*range(len(cal.tasks)))
    qkv_calendar(cal, shape, retained, phase, TILE, group_width)
    inventory_check(cal, shape, comparison, retained, group_width)
    suffix_ticks = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    return cal, phase, suffix_ticks, retained, max(consumed_result, downstream_result), argument


def realize(shape, plan, comparison, profile, tail, quota, keep):
    cal, _, suffix_ticks, retained, reserved_result, argument = build_calendar(
        shape, plan, comparison, profile, tail, quota, keep,
    )
    row_bytes = shape.panels * BANK_WORD
    cases = []
    for policy in PRIORITIES:
        row = cal.simulate(policy)
        cases.append(dict(**row, stage_peak=cal.peak_slots, end_ticks=row["finish"] + suffix_ticks))
    best = min(cases, key=lambda row: (row["end_ticks"], row["policy"]))
    floor = max(best["service_by_resource"]["dma"] + tail["phases"]["qk_dma"],
                best["service_by_resource"]["matrix"])
    assert floor <= best["end_ticks"]
    return dict(order=plan["order"], quota=quota, retained=retained, ticks=best["end_ticks"],
                floor=floor, result_bytes=reserved_result + retained * row_bytes,
                local_bytes=cal.bytes["retained_norm_store"] + cal.bytes["retained_norm_load"],
                backing_bytes=(cal.bytes["bridge_norm_store"] + cal.bytes["qkv_lhs"]),
                rhs_args=argument, **best)


def execute():
    raw = TIMED.read_bytes()
    original = json.loads(raw)
    priced = json.loads(PARENT.read_bytes())
    assert priced["calendar_sha256"] == sha256(raw).hexdigest()
    input_payload = INPUT.read_bytes()
    assert original["parent_sha256"] == sha256(input_payload).hexdigest()
    source = json.loads(input_payload)
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == TILE and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    assert (shape.rows, shape.n) == (priced["geometry"]["rows"], priced["geometry"]["width"])
    plans = {plan["order"]: plan for plan in original["plans"]}
    profiles = []
    for profile in original["results"]:
        matches = {item["order"]: item for item in profile["comparison"]}
        tail = phased_tail(shape, priced["geometry"], profile)
        previous = next(row for row in priced["profiles"] if row["ports"] == profile["ports"])
        cases = [
            realize(shape, plan, matches[order], profile, tail, quota, keep)
            for order, plan in plans.items() for quota in QUOTAS for keep in (False, True)
        ]
        for order, plan in plans.items():
            for quota in QUOTAS:
                plain, kept = (row for row in cases if row["order"] == order and row["quota"] == quota)
                assert plain["backing_bytes"] - kept["backing_bytes"] == kept["local_bytes"]
        best = min(cases, key=lambda row: (row["ticks"], row["result_bytes"]))
        profiles.append(dict(ports=profile["ports"], original=previous["witness_ticks"],
                             winner=best, candidates=cases))
    return dict(status="complete", source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                parent_sha256=sha256(PARENT.read_bytes()).hexdigest(), profiles=profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = execute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for profile in result["profiles"]:
        best = profile["winner"]
        print(profile["ports"], best["order"], best["retained"], best["ticks"], flush=True)


if __name__ == "__main__":
    main()
