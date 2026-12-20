"""Finite exact FP32 halo placement and stripe-order bounds for GLUMBConv."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from probe_glu_fusion_schedule import (
    ARG_BYTES, RES_BYTES, CHANNELS, CONSUMER_CONTEXTS, HIDDEN, K, N,
    PRODUCER_CONTEXTS, RHS_BYTES, candidate,
)


PANEL_WORD_BYTES = N * 4
GROUPS = HIDDEN // 64
OUTPUT_PANELS = CHANNELS // N
PINS = (0, 8, 12, 16, 18, 20, 22, 24, 26, 28, 29, 30, 32)
PLACEMENTS = (
    (0, 0), (12, 0), (0, 12), (24, 0), (0, 24), (12, 12),
    (36, 0), (0, 36), (18, 18), (45, 0), (0, 45),
    (13, 32), (21, 24), (24, 21), (32, 13),
)
OUTPUT_GROUPS = (OUTPUT_PANELS, 5, 3)


def bands(height, top, bottom):
    live = set(range(max(0, top - 1), min(height, bottom + 1)))
    previous = set(range(top - 1, top + 1)) if top else set()
    following = set(range(bottom - 1, bottom + 1)) if bottom < height else set()
    assert previous | following <= live
    return live, previous, following


def carry_slots(groups, previous, following):
    # Fixed bottom-address pool. Two rows per group survive plus two scratch
    # row slots for allocating the next boundary before retiring the old one.
    if not groups or not (previous or following):
        return 0
    return 2 * groups + 2


def stripe(width, height, top, bottom, output_panels, arrangement, pinned):
    ag, rs = arrangement
    live, prev, nxt = bands(height, top, bottom)
    out = (bottom - top) * width
    in_rows = len(live) * width
    prior_rows = len(prev) * width
    carry_new = len(nxt - prev) * width
    all_pinned = ag + rs
    # Reserve separate port-facing scratch and carry pools. With no
    # unplaced group all frontier rows are directly addressed in a pool.
    scratch_rows = in_rows if all_pinned < GROUPS else (len(live) - len(prev | nxt)) * width
    # Reserve two staging lines for publishing and restoring on each participating tier.
    route_staging = 2 * 256 if all_pinned and (prev or nxt) else 0
    base_arg = (in_rows * CHANNELS * 2 + out * K * 2 + RHS_BYTES
                + 3 * width * N * 2 + 9 * N * 2 + 2 * N * 2 + 7 * 256)
    arg = base_arg + pinned * RHS_BYTES + carry_slots(ag, prev, nxt) * width * PANEL_WORD_BYTES
    arg += route_staging if ag else 0
    res = (scratch_rows * PANEL_WORD_BYTES + out * output_panels * N * 4
           + carry_slots(rs, prev, nxt) * width * PANEL_WORD_BYTES)
    res += route_staging if rs else 0
    issue = PRODUCER_CONTEXTS * in_rows - 9 * prior_rows * all_pinned
    issue += (CONSUMER_CONTEXTS // OUTPUT_PANELS) * out * output_panels
    loads = PRODUCER_CONTEXTS + (CONSUMER_CONTEXTS // OUTPUT_PANELS) * output_panels
    # Original source rows can survive in the rolling source arena under both policies.
    source = (in_rows - prior_rows) * CHANNELS * 2
    general = (loads - (pinned if top else 0)) * RHS_BYTES + source
    # ARG routing requires reflecting the result on the argument bank and
    # feeding the depthwise line store there instead of reading it from RES.
    return dict(top=top, bottom=bottom, arg=arg, res=res, vectors=issue,
                source_bytes=source, general=general,
                rhs_loads=loads - (pinned if top else 0),
                total_expansion_row_groups=GROUPS * in_rows - all_pinned * prior_rows,
                avoided_expansion_row_groups=all_pinned * prior_rows,
                arg_halo_write_bytes=ag * carry_new * PANEL_WORD_BYTES,
                arg_halo_read_bytes=ag * len(prev | nxt) * width * PANEL_WORD_BYTES,
                res_halo_read_bytes=rs * len(prev | nxt) * width * PANEL_WORD_BYTES)


SUMMED = ("vectors", "general", "source_bytes", "rhs_loads", "total_expansion_row_groups",
          "avoided_expansion_row_groups", "arg_halo_write_bytes", "arg_halo_read_bytes",
          "res_halo_read_bytes")


def shortest(width, height, output_panels, arrangement, pinned, objective):
    table = [None] * (height + 1)
    table[0] = dict(arg=0, res=0, stripes=[], **dict.fromkeys(SUMMED, 0))
    key = lambda row: (row[objective], row["vectors" if objective == "general" else "general"],
                       row["arg"] + row["res"])
    for top in range(height):
        prefix = table[top]
        if prefix is None:
            continue
        for bottom in range(top + 1, height + 1):
            segment = stripe(width, height, top, bottom, output_panels, arrangement, pinned)
            if segment["arg"] > ARG_BYTES or segment["res"] > RES_BYTES:
                continue
            next_row = dict(arg=max(prefix["arg"], segment["arg"]),
                            res=max(prefix["res"], segment["res"]),
                            stripes=prefix["stripes"] + [[top, bottom]],
                            **{name: prefix[name] + segment[name] for name in SUMMED})
            if table[bottom] is None or key(next_row) < key(table[bottom]):
                table[bottom] = next_row
    return table[height]


def audit_order(width, height, batches, arrangement):
    # Independent spatial dependencies: enumerate every valid tap row for
    # every output, and label cached rows by absolute geometry and group.
    ag, rs = arrangement
    needed = 0
    produced = 0
    for batch in batches:
        cache = [set() for _ in range(ag + rs)]
        for top, bottom in batch["stripes"]:
            taps = {y + dy for y in range(top, bottom) for dy in (-1, 0, 1)
                    if 0 <= y + dy < height}
            future = {y + dy for y in range(bottom, height) for dy in (-1, 0, 1)
                      if 0 <= y + dy < height}
            needed += GROUPS * len(taps) * width
            for group in range(GROUPS):
                previous = cache[group] if group < len(cache) else set()
                assert previous <= taps
                fresh = taps - previous
                assert not fresh & previous
                assert fresh | previous == taps
                produced += len(fresh) * width
                if group < len(cache):
                    cache[group] = (fresh | previous) & future
        assert not any(cache)
    return produced, needed - produced


def audit_addresses(width, height, batches, arrangement):
    arg, res = arrangement
    row_bytes = width * PANEL_WORD_BYTES
    peaks = [0, 0]
    for batch in batches:
        # Fixed low-address row slots inside otherwise disjoint ARG/RES arenas.
        slots = [[None] * (2 * groups + 2) if groups else [] for groups in arrangement]
        indices = [{}, {}]
        for top, bottom in batch["stripes"]:
            taps, before, after = bands(height, top, bottom)
            for group in range(arg + res):
                tier = int(group >= arg)
                memory, active = slots[tier], indices[tier]
                for y in before:
                    addr = active[group, y]
                    assert memory[addr // row_bytes] == (group, y)
                for y in sorted(after - before):
                    index = memory.index(None)
                    memory[index] = (group, y)
                    active[group, y] = index * row_bytes
                    peaks[tier] = max(peaks[tier], len(active))
                # All frontier reads must see the writer of that exact row.
                for y in taps & (before | after):
                    addr = active[group, y]
                    assert memory[addr // row_bytes] == (group, y)
                for y in before - after:
                    addr = active.pop((group, y))
                    memory[addr // row_bytes] = None
        assert not any(indices)
    return [peak * row_bytes for peak in peaks]


def bound_ticks(row, dma_rate, route_rate, overlap):
    issue = row["vectors"]
    dma = (row["general"] + dma_rate - 1) // dma_rate
    into_arg = row.get("arg_halo_write_bytes", 0) + row.get("arg_halo_read_bytes", 0)
    route = (into_arg + route_rate - 1) // route_rate
    return max(issue, dma, route) if overlap else issue + dma + route


def compare_service(options, materialized):
    out = {}
    for dma in (32, 64, 128, 256):
        for route in (128, 256, 512):
            for overlap in (False, True):
                models = dict()
                for key, group in (("retain", [row for row in options if row["avoided_expansion_row_groups"]]),
                                   ("recompute", [row for row in options if not sum(row["placement"])]),
                                   ("materialized", [materialized])):
                    best = min(group, key=lambda x: bound_ticks(x, dma, route, overlap), default=None)
                    if best is not None:
                        models[key] = dict(ticks=bound_ticks(best, dma, route, overlap),
                                           vectors=best["vectors"], general=best["general"],
                                           placement=best.get("placement"), pinned=best.get("pinned"),
                                           partitions=[b["stripes"] for b in best.get("batches", [])])
                out[f"{dma}/{route}/{'overlap' if overlap else 'serial'}"] = models
    return out


def plans(width, height):
    results = []
    for output_group in OUTPUT_GROUPS:
        panels = [min(output_group, OUTPUT_PANELS - i) for i in range(0, OUTPUT_PANELS, output_group)]
        for arrangement in PLACEMENTS:
            for pinned in PINS:
                for objective in ("vectors", "general"):
                    batches = [
                        shortest(width, height, count, arrangement, pinned, objective)
                        for count in panels
                    ]
                    if any(batch is None for batch in batches):
                        continue
                    entry = dict(output_group=output_group, placement=arrangement, pinned=pinned,
                                 objective=objective, batches=batches,
                                 arg=max(batch["arg"] for batch in batches),
                                 res=max(batch["res"] for batch in batches),
                                 **{name: sum(batch[name] for batch in batches) for name in SUMMED})
                    produced, avoided = audit_order(width, height, batches, arrangement)
                    assert produced == entry["total_expansion_row_groups"]
                    assert avoided == entry["avoided_expansion_row_groups"]
                    assert entry["vectors"] == produced * 9 + width * height * CONSUMER_CONTEXTS
                    results.append(entry)
    return results


def parent_cases(path):
    with ZipFile(path) as evidence:
        raw = json.loads(evidence.read("data/raw-fusion.json"))
        residency = json.loads(evidence.read("data/residency.json"))
    for shape in raw["cases"]:
        width, height = shape["width"], shape["height"]
        old = [candidate(width, height, x["stripe_height"]) for x in shape["candidates"]]
        for have, want in zip(old, shape["candidates"], strict=True):
            for name in ("feasible", "source_general_bytes", "rhs_fixed_tile_bytes",
                         "matrix_vectors", "expansion_rows"):
                assert have[name] == want[name], name
        best = old[shape["minimum_general_byte_candidate"] - 1]
        archived = next(c for c in residency["cases"] if c["rows"] == width * height and c["bits"] == 16)
        raw_data = min(
            [p for p in archived["policies"] if p["capacity_lines"] == archived["cache_lines"]],
            key=lambda p: p["general_read_bytes"] + p["general_write_bytes"]
        )
        raw_general = raw_data["general_read_bytes"] + raw_data["general_write_bytes"]
        yield width, height, dict(
            stripe=best["stripe_height"], vectors=best["matrix_vectors"],
            source_bytes=best["source_general_bytes"],
            general=best["source_general_bytes"] + best["rhs_fixed_tile_bytes"],
            arg=max(x["arg_bytes"] for x in best["cohorts"]),
            res=max(x["res_bytes"] for x in best["cohorts"])
        ), dict(vectors=archived["fixed_matrix_vectors"], policy=raw_data["policy"],
                general=raw_general + (PRODUCER_CONTEXTS + CONSUMER_CONTEXTS) * RHS_BYTES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    outputs = []
    for width, height, parent, materialized in parent_cases(args.evidence):
        options = plans(width, height)
        best = {}
        for label, relation in (
            ("recomputed", lambda x: not sum(x["placement"])),
            ("any_retained", lambda x: sum(x["placement"]) > 0),
            ("all_retained", lambda x: sum(x["placement"]) == GROUPS),
        ):
            group = [x for x in options if relation(x)]
            best[label] = {objective: min(group, key=lambda x: (
                x[objective], x["vectors" if objective == "general" else "general"],
                x["arg"] + x["res"]
            )) for objective in ("vectors", "general")}
        for labels in best.values():
            for record in labels.values():
                record["addressed_active_bytes"] = audit_addresses(width, height, record["batches"],
                                                                      record["placement"])
        outputs.append(dict(width=width, height=height, parent=parent, materialized=materialized, best=best,
                            options=options, service=compare_service(options, materialized)))
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(args.evidence.read_bytes()).hexdigest(),
                                          arg_capacity=ARG_BYTES, res_capacity=RES_BYTES,
                                          cases=outputs), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
