"""Check placement from the static QKV visitation count under result-port bursts."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_sana_post_fence_placement import (
    BASELINE, INPUT, PARENT, REPORTS, ROUTE, TILE, TIMED, ReclaimedCalendar, Shape, phased_tail,
)
from residual_layer_placement import ceil_div
from result_port_arrival_phase import Capture, FrozenService, SanaBridge
from result_port_burst_contract import evaluate, independent_controls
from sana_ordered_consumer import CAPACITY
from sana_qkv_coupled_transfer import PORT, coupled_schedule
from sana_retained_qkv import build_calendar, projection_reservation


PLACEMENT = REPORTS / "2026-12-20-sana-post-fence-placement"
BURST_ARCHIVE = REPORTS / "2026-12-20-result-port-burst-contract/sana.json"


class CapturedReclaim(Capture, ReclaimedCalendar):
    pass


def visit_counts(tiles, groups):
    counts = Counter()
    working = None
    for group in range(groups):
        order = range(tiles) if group % 2 == 0 else range(tiles - 1, -1, -1)
        for tile in order:
            if tile != working:
                counts[tile] += 1
                working = tile
    return counts


def select_tiles(shape, rhs_width, profile, bridge, serial_fill):
    tiles = shape.rows // TILE
    visits = visit_counts(tiles, ceil_div(3 * shape.panels, rhs_width))
    tile_bytes = shape.panels * PORT * TILE
    dma = profile["dma_B_per_tick"]
    result = profile["result_B_per_tick"]
    backed = ceil_div(tile_bytes, min(dma, PORT))
    local = ceil_div(tile_bytes, min(bridge, result, PORT))
    fill = (ceil_div(tile_bytes, dma) + ceil_div(tile_bytes, result) if serial_fill
            else ceil_div(tile_bytes, min(dma, result)))
    savings = {tile: count * (backed - local) - fill for tile, count in visits.items()}
    _, downstream = projection_reservation(TILE, rhs_width, shape.panels)
    slots = (CAPACITY - downstream) // tile_bytes
    ranked = sorted((tile for tile in savings if savings[tile] > 0),
                    key=lambda tile: (-savings[tile], tile))
    return tuple(sorted(ranked[:slots])), dict(slots=slots, visits=dict(visits),
                                             savings=savings, costs=dict(backed=backed, local=local, fill=fill))


def run(bridge, packed_factory=None, burst_evaluator=evaluate):
    serial_fill = bridge == 64
    archived_path = PLACEMENT / ("serial64.json.gz" if serial_fill else "narrow.json.gz")
    paths = (BASELINE, TIMED, INPUT, PARENT, archived_path, BURST_ARCHIVE)
    content = {p: p.read_bytes() for p in paths}
    archive = next(c for c in json.loads(gzip.decompress(content[BASELINE]))
                   if c["ports"] == "narrow" and c["bridge"] == bridge)
    timed, source, priced = (json.loads(content[p]) for p in (TIMED, INPUT, PARENT))
    parent = json.loads(gzip.decompress(content[archived_path]))
    shape = Shape(**next(r["shape"] for r in source["results"]["sana"]
                         if r["core_vectors"] == TILE and r["dma_profile"] == "rolling_lhs"))
    profile = next(p for p in timed["results"] if p["ports"] == "narrow")
    tail = phased_tail(shape, priced["geometry"], profile)
    width = tail["panel_group"]
    selected, selection = select_tiles(shape, width, profile, bridge, serial_fill)
    assert selected == tuple(range(1, 7))

    plans = {}
    controls = {"dma": archive["best_dma"], "result": parent["protected"]}
    for name in ("best_retained", "protected"):
        old = archive[name]
        if old is not None and old not in controls.values():
            controls[name] = old

    if packed_factory is not None:
        controls["packed"] = None
    for route, reference in controls.items():
        old = archive["best_dma"] if route in ("result", "packed") else reference
        order, quota, kept = (old[k] for k in ("order", "quota", "retained"))
        plan = next(r for r in timed["plans"] if r["order"] == order)
        comparison = next(r for r in profile["comparison"] if r["order"] == order)

        def calendar(dma, result, rhs, slots):
            if route == "result":
                return CapturedReclaim(dma, result, rhs, slots, bridge, shape, width, selected, serial_fill)
            if route == "packed":
                return packed_factory(dma, result, rhs, slots, bridge, shape, width, selected, serial_fill)
            return SanaBridge(dma, result, rhs, slots, bridge, shape, width)

        cal, phase, suffix, retained, base, argument = build_calendar(
            shape, plan, comparison, profile, tail, quota, bool(kept),
            calendar_type=calendar, qkv_route=ROUTE, qkv_builder=coupled_schedule,
        )
        assert argument == old["argument_bytes"] and retained == kept
        cal.result_base = base
        cal.phase_task = phase
        cal.raw_exports = [i for i, (_, _, name, _) in enumerate(cal.tasks)
                           if name == ("row_ready" if order == "panel_backing" else "bridge_raw_store")]
        assert len(cal.raw_exports) == shape.rows
        if route in ("result", "packed"):
            assert selected == tuple(sorted(cal.fills))
            assert Counter(cal.reads.values()) == {tile: selection["visits"][tile] for tile in selected}
        stats = cal.simulate(old["policy"] if reference is None else reference["policy"])
        if reference is not None:
            assert (stats["finish"] + suffix, stats["tile_zero"], stats["raw_export"], stats["completions_sha256"]) == (
                reference["export"], reference["tile_zero"], reference["raw_export"], reference["completions_sha256"])
        endpoints = dict(final=list(range(len(cal.tasks))), first=cal.qkv_tile_writes[0], skip=cal.raw_exports)
        plans[route] = FrozenService(cal, endpoints, suffix, {"qkv_rhs"})
        assert plans[route].base == dict(final=stats["finish"] + suffix, first=stats["tile_zero"],
                                        skip=stats["raw_export"])

    fixed = burst_evaluator(plans, "dma")
    # The normalized caches are constructed only after the common
    # producer prefix. Verify identical skip under each matched policy
    # over all sampled phases rather than charging the same delay twice.
    for case in fixed["cases"]:
        for history in case["histories"]:
            for name, result in history["routes"]["result"].items():
                assert result["metrics"]["skip"] == history["routes"]["dma"][name]["metrics"]["skip"]
        print(bridge, case["duration"], case["winner"], case["best_fixed_other"], flush=True)
    old_burst = json.loads(content[BURST_ARCHIVE])
    assert fixed["phases"] == old_burst["phases"] and fixed["share_divisor"] == old_burst["share_divisor"]
    assert [r["share"] for r in fixed["cases"]] == [r["share"] for r in old_burst["cases"]]
    return dict(bridge=bridge, serial_fill=serial_fill, selected=selected, selection=selection,
                burst=fixed, archives={str(p.relative_to(REPORTS)): sha256(data).hexdigest()
                                       for p, data in content.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=int, choices=(64, 256), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    independent_controls()
    args.output.write_text(json.dumps(run(args.bridge), separators=(",", ":")) + "\n")
