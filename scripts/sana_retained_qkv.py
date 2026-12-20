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


def projection_reservation(tile, panel_group, panels, lhs_tiles=1):
    argument = lhs_tiles * tile * panels * BANK_WORD + panel_group * panels * RHS_BLOCK
    result = OUTPUT_SLOTS * tile * (FP32_WORD + BANK_WORD)
    return argument, result


def qkv_calendar(cal, shape, retained, start, tile, panel_group, *, input_loader=None,
                 row_start=0, row_stop=None, track_tiles=False,
                 rhs_chunk=0, progressive=False, lhs_first=False, protect_first=False,
                 turn_tiles=False, lhs_reuse=0):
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
    observe_tiles = track_tiles or hasattr(cal, "qkv_tile_writes")
    leases = {}
    assert lhs_reuse in (0, 1, 2)
    if lhs_reuse:
        cal.qkv_lhs_hits = []

    assert not progressive or rhs_chunk
    assert not protect_first or progressive and lhs_first
    assert not rhs_chunk or RHS_BLOCK % rhs_chunk == 0

    def fetch(first, last):
        if input_loader is not None:
            return input_loader(first, last, argument_release)
        cached = max(0, min(last, retained) - first)
        local = cal.add("result", cached * row_bytes, "retained_norm_load", argument_release) if cached else None
        external = cal.add("dma", (last - first - cached) * row_bytes, "qkv_lhs", argument_release) if last - first > cached else None
        return local, external

    def load(first, last):
        if not lhs_reuse:
            return fetch(first, last)
        if first in leases:
            cal.qkv_lhs_hits.append((first, last))
            return leases[first]
        ready = fetch(first, last)
        if lhs_reuse == 1 or first != row_start:
            for resident in tuple(leases):
                if lhs_reuse == 1 or resident != row_start:
                    del leases[resident]
        leases[first] = ready
        assert len(leases) <= lhs_reuse
        return ready

    tiles = [(first + row_start, last + row_start) for first, last in groups(row_stop - row_start, tile)]
    for epoch, (pfirst, plast) in enumerate(groups(rhs_panels, panel_group)):
        group_start = len(cal.tasks)
        ordered = tiles[::-1] if turn_tiles and epoch % 2 else tiles
        if lhs_reuse == 2 and turn_tiles:
            # One permanent first-tile reservation. Alternate the remaining
            # tiles so the working slot crosses the group boundary too.
            ordered = [tiles[0], *(entry for entry in ordered if entry != tiles[0])]
        predecessor = last_matrix
        first_input = load(*ordered[0]) if lhs_first else None
        issued = []
        first_program = None
        before_weights = [predecessor]
        if first_input is not None:
            # Only the backed operand component shares the weight DMA.
            # A resident result read can complete on its own port.
            before_weights.append(first_input[1])

        def block(start_after=None):
            ready = issued[-1] if issued else None
            for _ in range(0, RHS_BLOCK, rhs_chunk):
                ready = cal.add("dma", rhs_chunk, "qkv_rhs", *before_weights, ready, start_after,
                                ticks=(rhs_chunk + cal.rates["dma"] - 1) // cal.rates["dma"] + 1)
            issued.append(ready)
            return ready

        if rhs_chunk:
            for _ in range(1 if protect_first else (plast - pfirst) * panels):
                block()
            weights = issued[-1]
        else:
            weights = cal.add("dma", (plast - pfirst) * panels * RHS_BLOCK, "qkv_rhs", *before_weights)

        for index_tile, (first, last) in enumerate(ordered):
            rows = last - first
            local, external = first_input if index_tile == 0 and lhs_first else load(first, last)
            for panel in range(pfirst, plast):
                slot = turn % OUTPUT_SLOTS
                for k in range(panels):
                    index = (panel - pfirst) * panels + k
                    if progressive:
                        weight = issued[index] if index < len(issued) else block(first_program)
                    else:
                        weight = weights
                    deps = (local, external, last_pull, output_release[slot]) if k == 0 else ()
                    setup = cal.add("matrix", RHS_BLOCK, "qkv_program", last_matrix,
                                    weight if k == 0 or progressive else None, *deps)
                    if first_program is None:
                        first_program = setup
                        if hasattr(cal, "qkv_entries"):
                            cal.qkv_entries.append(dict(boundary=predecessor, local=local,
                                                        external=external, rhs=weight, program=setup,
                                                        group_start=group_start, protected=protect_first))
                    last_matrix = cal.add("matrix", rows * BANK_WORD, "qkv_issue", setup, ticks=rows)
                last_pull = cal.add("result", rows * FP32_WORD, "qkv_return", last_matrix)
                cast = cal.add("vector", rows * BANK_WORD, "qkv_cast", last_pull, ticks=rows)
                output_release[slot] = cal.add("dma", rows * BANK_WORD, "qkv_store", cast)
                if observe_tiles:
                    tile_writes.setdefault(first, []).append(output_release[slot])
                turn += 1
            argument_release = last_matrix
    if hasattr(cal, "qkv_tile_writes"):
        cal.qkv_tile_writes.update(tile_writes)
    if observe_tiles:
        assert all(len(tasks) == rhs_panels for tasks in tile_writes.values())
    if track_tiles:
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
    retained_hits = backing_hits = 0
    for first, last in getattr(cal, "qkv_lhs_hits", ()):
        local = max(0, min(last, retained) - first)
        retained_hits += local
        backing_hits += last - first - local
    rehomed = cal.bytes["qkv_reclaimed_load"]
    assert cal.bytes["qkv_lhs"] + rehomed == (groups_count * (shape.rows - retained) - backing_hits) * row_bytes
    assert cal.bytes["retained_norm_load"] == (groups_count * retained - retained_hits) * row_bytes
    assert cal.bytes["qkv_rhs"] == 3 * panels**2 * RHS_BLOCK
    matrix_tiles = len(groups(shape.rows, TILE))
    assert cal.bytes["qkv_program"] == matrix_tiles * 3 * panels**2 * RHS_BLOCK
    assert cal.bytes["qkv_issue"] == shape.rows * 3 * panels**2 * BANK_WORD
    assert cal.bytes["qkv_return"] == 2 * cal.bytes["qkv_store"] == 6 * shape.output


def build_calendar(shape, plan, comparison, profile, tail, quota, keep,
                   calendar_type=ConsumerCalendar, *, qkv_route=None, group_limit=None, qkv_builder=qkv_calendar):
    cal = calendar_type(
        profile["dma_B_per_tick"], profile["result_B_per_tick"], profile["rhs_B_per_tick"], quota,
    )
    row_bytes = shape.panels * BANK_WORD
    consumed_result = plan["result_bytes"] + quota * row_bytes
    route = qkv_route or {}
    group_width = tail["panel_group"] if group_limit is None else min(tail["panel_group"], group_limit)
    lhs_tiles = max(1, route.get("lhs_reuse", 0))
    argument, downstream_result = projection_reservation(TILE, group_width, shape.panels, lhs_tiles)
    assert argument <= ARGUMENT_CAPACITY
    available = CAPACITY - max(consumed_result, downstream_result)
    assert available >= 0
    retained = min(shape.rows, available // row_bytes) if keep else 0
    projection = RetainingBridge(shape, plan, cal, retained)
    projection.build()
    phase = cal.join(*range(len(cal.tasks)))
    qkv_builder(cal, shape, retained, phase, TILE, group_width, **route)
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
