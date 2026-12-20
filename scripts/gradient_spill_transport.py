"""Charge explicit exact packet transport between activation, result and argument SRAM."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from gradient_result_port import BACKING_RATE, TracedCalendar
from gradient_streamed_landing import (
    ARENA, RAW_BYTES, ROOT, exact_source, independent_source, make_calendar, prepare,
)


SOURCE = ROOT / "reports/statistics/2026-12-20-gradient-result-port/result.json"
STREAMED = ROOT / "reports/statistics/2026-12-20-gradient-streamed-landing/result.json"
PROFILES = ((256, 4), (32, 4), (256, 32), (32, 32))
BRIDGE_RATES = (16, 64, 256)
ROUTES = {
    "backing": ("global", "global"),
    "bounce": ("bounce", "bounce"),
    "direct": ("local", "local"),
    "shared_result": ("local", "local"),
    "direct_store": ("local", "bounce"),
    "direct_load": ("bounce", "local"),
}


class RoutedCalendar(TracedCalendar):
    """Add priced transfers with bounded reusable move slots."""

    def __init__(self, dma, result, rhs, routes, bridge, move_slots, share_result):
        super().__init__(dma, result, rhs)
        self.rates["bridge"] = bridge
        self.link_resource = "result" if share_result else "bridge"
        self.store_route, self.load_route = routes
        self.forward_free = [None] * move_slots
        self.reload_free = [None] * move_slots
        self.store_index = 0
        self.load_index = 0
        self.pending_reload = None

    def transfer(self, amount, kind, *dependencies):
        rate = self.rates["bridge"]
        duration = (amount + rate - 1) // rate
        return super().add(self.link_resource, amount, kind, *dependencies, ticks=duration)

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        add = super().add
        if kind == "raw_spill" and resource == "result":
            index = self.store_index % len(self.forward_free)
            self.store_index += 1
            if self.store_route == "bounce":
                temporary = add("dma", amount, "bounce_store_global", *dependencies, self.forward_free[index])
                landed = add("dma", amount, "bounce_fetch_global", temporary)
            else:
                landed = self.transfer(amount, "direct_store_transfer", *dependencies, self.forward_free[index])
            self.forward_free[index] = add("result", amount, kind, landed)
            return self.forward_free[index]
        if kind == "raw_gradient_operand" and resource in ("dma", "result"):
            assert self.pending_reload is None
            index = self.load_index % len(self.reload_free)
            accessed = add(resource, amount, kind, *dependencies, self.reload_free[index])
            if resource == "result":
                if self.load_route == "bounce":
                    staged = add("dma", amount, "bounce_return_global", accessed)
                    accessed = add("dma", amount, "bounce_load_global", staged)
                else:
                    accessed = self.transfer(amount, "direct_load_transfer", accessed)
            self.pending_reload = accessed
            return accessed
        task = add(resource, amount, kind, *dependencies, ticks=ticks)
        if kind == "gradient_operand_stage" and self.pending_reload is not None:
            assert dependencies == (self.pending_reload,)
            self.pending_reload = None
            self.reload_free[self.load_index % len(self.reload_free)] = task
            self.load_index += 1
        return task


def schedule(source, prepared, old, result_rate, dma_rate, route_name, bridge_rate=None, move_slots=1):
    packed = old["packed"]
    endpoint = "result" if route_name in ROUTES and route_name != "backing" else "dma"
    calendar = TracedCalendar
    if route_name in ROUTES:
        routes = ROUTES[route_name]

        def calendar(dma, result, rhs):
            return RoutedCalendar(dma, result, rhs, routes, bridge_rate or 1, move_slots,
                                  share_result=route_name == "shared_result")

    row = make_calendar(source, prepared, old["traversal"], dma_rate, packed, old["slots"],
                        old["placement"], result_rate=result_rate, spill_port=endpoint,
                        calendar_type=calendar)
    assert row["peak"] == old["peak"] <= ARENA
    fixed = ("fc2_issue", "fc2_program", "partial_read", "partial_write",
             "fc2_result", "gradient_operand_stage", "gradient_issue", "gradient_return")
    assert all(row["bytes"].get(k, 0) == old["bytes"].get(k, 0) for k in fixed)
    if packed:
        assert row["bytes"] == old["bytes"]
    if route_name in ROUTES:
        spill = RAW_BYTES * row["spill_count"]
        expected = {
            "bounce_store_global": spill if routes[0] == "bounce" else 0,
            "bounce_fetch_global": spill if routes[0] == "bounce" else 0,
            "bounce_return_global": spill if routes[1] == "bounce" else 0,
            "bounce_load_global": spill if routes[1] == "bounce" else 0,
            "direct_store_transfer": spill if routes[0] == "local" else 0,
            "direct_load_transfer": spill if routes[1] == "local" else 0,
            "raw_spill": spill,
        }
        assert all(row["bytes"].get(k, 0) == v for k, v in expected.items())
    else:
        spill = RAW_BYTES * row["spill_count"]
    common_result = row["bytes"]["gradient_return"] + row["bytes"]["fc2_result"]
    if row["traversal"] == "K-major":
        common_result += row["bytes"]["fc2_result"]
    result_reservation = common_result + (spill if endpoint == "result" else 0)
    assert result_reservation == old["result_storage_bound"] <= 2 * 1024**2
    global_reservation = spill if route_name == "backing" else (
        RAW_BYTES * move_slots if route_name in ROUTES and "bounce" in ROUTES[route_name] else 0
    )
    return dict(**row, route=route_name, bridge_rate=bridge_rate,
                result_reservation=result_reservation, global_reservation=global_reservation,
                move_scratch=RAW_BYTES * move_slots if route_name in ROUTES else 0,
                move_slots=move_slots)


def exercise(source, prior):
    prepared = prepare(source)
    result = []
    for result_rate, dma_rate in PROFILES:
        previous = next(row for row in prior if row["result_rate"] == result_rate)
        variants = []
        for old in previous["candidates"]:
            if old["spill_port"] == "dma":
                named = (("pack", None),) if old["packed"] else (("backing", None),)
            else:
                named = [("bounce", None)]
                named.extend((name, width) for width in BRIDGE_RATES
                             for name in ("direct", "direct_store", "direct_load"))
            variants.extend(schedule(source, prepared, old, result_rate, dma_rate, name, bridge)
                            for name, bridge in named)
            if result_rate == 256 and not old["packed"]:
                variants.extend(schedule(source, prepared, old, result_rate, dma_rate, name, bridge,
                                         move_slots=2) for name, bridge in named)
                if old["spill_port"] == "result":
                    variants.extend(schedule(source, prepared, old, result_rate, dma_rate,
                                             "shared_result", width, move_slots=2)
                                    for width in BRIDGE_RATES)
            if dma_rate == BACKING_RATE:
                plain = make_calendar(source, prepared, old["traversal"], dma_rate, old["packed"],
                                      old["slots"], old["placement"], result_rate=result_rate,
                                      spill_port=old["spill_port"], calendar_type=TracedCalendar)
                assert all(plain[key] == old[key] for key in ("finish", "peak", "completions_sha256"))
        names = {(row["route"], row["bridge_rate"], row["move_slots"]) for row in variants}
        best = [min((r for r in variants if (r["route"], r["bridge_rate"], r["move_slots"]) == key),
                    key=lambda r: (r["finish"], r["peak"])) for key in sorted(names)]
        result.append(dict(result_rate=result_rate, dma_rate=dma_rate, best=best, candidates=variants))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = SOURCE.read_bytes()
    input_bytes = STREAMED.read_bytes()
    archived = json.loads(prior)
    streamed = json.loads(input_bytes)
    assert archived["source_reference_sha256"] == sha256(input_bytes).hexdigest()
    primary, capture = exact_source([streamed["cohorts"][0]["offset"]])
    independent, transfer = independent_source()
    output = dict(status="complete", reference_sha256=sha256(prior).hexdigest(),
                  capture=capture, transfer=transfer,
                  primary=exercise(primary[0], archived["primary"]),
                  independent=exercise(independent, archived["independent"]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for profile in output["primary"]:
        print(profile["result_rate"], profile["dma_rate"],
              [(row["route"], row["bridge_rate"], row["move_slots"], row["finish"]) for row in profile["best"]], flush=True)


if __name__ == "__main__":
    main()
