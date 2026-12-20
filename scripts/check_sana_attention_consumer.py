"""Compose native-shaped SANA QKV, sequence scores and the quotient on shared ports."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_sana_post_fence_bursts import select_tiles
from check_sana_post_fence_placement import (
    BASELINE, INPUT, PARENT, REPORTS, ROUTE, TILE, TIMED, ReclaimedCalendar, Shape, phased_tail,
)
from residual_k_service_calendar import PRIORITIES
from residual_layer_placement import ARGUMENT_CAPACITY, RHS_BLOCK, ceil_div
from sana_linear_head_calendar import CHANNELS, PHYSICAL_N, QUERY_TILE, make_layouts
from sana_ordered_consumer import CAPACITY
from sana_qkv_coupled_transfer import PORT, coupled_schedule
from sana_retained_qkv import build_calendar


ARCHIVE = REPORTS / "2026-12-20-sana-post-fence-placement"
CONFIG = PARENT.with_name("transformer-config.json")
HEADS_PER_PACKET = 3
FP32 = 4
BF16 = 2


class AttentionCalendar(ReclaimedCalendar):
    def __init__(self, *args):
        super().__init__(*args)
        self.trace = None
        self.qkv_entries = []
        self.consumer_reservations = []

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for task, ready, domain, first, stop in self.consumer_reservations:
            assert finished[ready] <= started[task]
            assert 0 <= first < stop <= (ARGUMENT_CAPACITY if domain == "argument" else CAPACITY)
        self.trace = started, finished


def add_attention(cal, shape, geometry, mode, post_order, *, single_context=False):
    overlap = mode != "fenced"
    tiles = shape.rows // TILE
    channels, heads = geometry["head_dim"], geometry["heads"]
    assert channels == CHANNELS == 32 and heads == 36 and shape.panels == 9
    assert TILE == PHYSICAL_N == 128 and TILE % QUERY_TILE == 0
    qkv_tasks = tuple(range(len(cal.tasks)))
    qkv_end = cal.join(*qkv_tasks)
    was_qkv = {row: tuple(writes) for row, writes in cal.qkv_tile_writes.items()}
    assert len(was_qkv) == tiles and all(len(writes) == 3 * shape.panels for writes in was_qkv.values())
    last_group = cal.qkv_entries[-1]["boundary"]
    assert last_group is not None and len(cal.qkv_entries) == 5
    qkv_panel_bytes = shape.panels * RHS_BLOCK
    # The last group uses three of the six RHS panels. Verify its
    # loaded ranges against the scratch assigned to the next graph.
    final_panels = 3 * shape.panels - 4 * (cal.rhs_stop - cal.lhs_stop) // qkv_panel_bytes
    assert final_panels == 3
    arg_first = cal.lhs_stop + final_panels * qkv_panel_bytes if overlap else 0
    arg_scratch = RHS_BLOCK + QUERY_TILE * TILE * BF16
    assert channels * TILE * BF16 <= QUERY_TILE * TILE * BF16
    assert arg_first + arg_scratch <= ARGUMENT_CAPACITY
    if overlap:
        final_rhs_ids = cal.weights[-final_panels * shape.panels:]
        assert all(cal.argument_addresses[i][0] + RHS_BLOCK <= arg_first for i in final_rhs_ids)
    score_ready = last_group if overlap else qkv_end
    norm_ready = cal.phase_task if overlap else qkv_end
    if single_context:
        score_ready = cal.join(score_ready, *(i for i in qkv_tasks if cal.tasks[i][0] == "matrix"))
    if mode == "protected":
        first_qkv = cal.join(*was_qkv[0])
        score_ready = cal.join(score_ready, first_qkv)
        norm_ready = first_qkv
    score_bank = max(cal.cache_end, cal.result_out) if overlap else 0
    score_head_bytes = channels * PHYSICAL_N * FP32
    quotient_return = QUERY_TILE * PHYSICAL_N * (FP32 + BF16)
    norm_scratch = shape.n * (FP32 + BF16)
    # Q/K postprocessing may start before the last weight group.
    norm_bank = max(cal.cache_end, cal.result_out)
    assert norm_bank + norm_scratch <= CAPACITY
    result_first = score_bank + (norm_scratch if overlap else 0)
    result_stop = result_first + HEADS_PER_PACKET * score_head_bytes + quotient_return
    assert result_stop <= CAPACITY

    def add(resource, amount, kind, *deps, ticks=None, also=()):
        op = cal.add(resource, amount, kind, *deps, ticks=ticks)
        if also:
            cal.exclusive_accesses[op] = also
        return op

    norm = {}
    norm_previous = norm_ready
    for kind in post_order:
        for tile in range(tiles):
            row = tile * TILE
            stores = was_qkv[row][kind * shape.panels:(kind + 1) * shape.panels]
            inputs = TILE * shape.n * BF16
            outputs = TILE * shape.n * FP32
            assert inputs + outputs == TILE * norm_scratch
            ticks = ceil_div(inputs + outputs, cal.rates["dma"]) + TILE * (4 * shape.panels + 4)
            post = add("dma", inputs + outputs, "shared_qk_normalize", norm_ready, norm_previous, *stores,
                       ticks=ticks, also=("vector",))
            cal.consumer_reservations.append((post, cal.phase_task, "result", norm_bank, norm_bank + norm_scratch))
            norm[kind, tile] = post
            norm_previous = post

    layout = next(layout for layout in make_layouts(heads) if layout[0] == "bf16_triple")
    previous = score_ready
    outputs = {}
    score_boundaries = []
    for group, cols in enumerate(layout[1]):
        group_heads = sorted({h for h, _ in cols})
        scores = []
        for head in group_heads:
            panel = 2 * shape.panels + head * channels // PHYSICAL_N
            state = None
            for tile in range(tiles):
                read = add("dma", TILE * channels * (BF16 + FP32), "read_kv_head",
                           previous, norm[1, tile], was_qkv[tile * TILE][panel])
                # Cast the normalized K from FP32 and form the dense V/ones
                # panel with zeros in unused N lanes. The BF16 boundary is
                # part of both hardware mappings tested here.
                pack = add("vector", 0, "pack_kv_head", read,
                           ticks=ceil_div(TILE * channels * 2 + TILE * PHYSICAL_N, PORT // BF16))
                staged = add("argument", RHS_BLOCK + TILE * channels * BF16,
                             "stage_kv_head", pack)
                cal.consumer_reservations.append((staged, score_ready, "argument", arg_first,
                                                  arg_first + arg_scratch))
                if not single_context:
                    program = add("matrix", RHS_BLOCK, "program_v", staged, also=("argument",))
                reload = (add("result", score_head_bytes, "reload_score", state) if state is not None else None)
                if single_context:
                    work = add("matrix", TILE * channels * BF16, "issue_score", staged, reload,
                               ticks=ceil_div(RHS_BLOCK, cal.rates["matrix"]) + channels, also=("argument",))
                    cal.bytes["program_v"] += RHS_BLOCK
                else:
                    work = add("matrix", TILE * channels * BF16, "issue_score", program, reload,
                               ticks=channels, also=("argument",))
                state = add("result", score_head_bytes, "return_score", work)
                previous = state
            scores.append(state)
        score_boundaries.append(cal.join(*scores))
        weights = add("result", len(group_heads) * channels * (channels + 1) * FP32,
                      "read_score_heads", *scores)
        pack = add("vector", 0, "pack_score_heads", weights,
                   ticks=ceil_div(TILE * PHYSICAL_N + len(group_heads) * channels * (channels + 1), PORT // BF16))
        staged = add("argument", RHS_BLOCK, "stage_score_heads", pack)
        cal.consumer_reservations.append((staged, score_ready, "argument", arg_first, arg_first + arg_scratch))
        previous = staged if single_context else add("matrix", RHS_BLOCK, "program_score_heads", staged, also=("argument",))
        for row in range(0, shape.rows, QUERY_TILE):
            ntile = row // TILE
            read = add("dma", QUERY_TILE * len(group_heads) * channels * FP32,
                       "read_query_heads", norm[0, ntile], previous)
            pack = add("vector", 0, "pack_query_heads", read, ticks=QUERY_TILE)
            staged = add("argument", QUERY_TILE * TILE * BF16, "stage_query_heads", pack)
            cal.consumer_reservations.append((staged, score_ready, "argument", arg_first, arg_first + arg_scratch))
            ticks = QUERY_TILE + (ceil_div(RHS_BLOCK, cal.rates["matrix"]) if single_context else 0)
            issue = add("matrix", QUERY_TILE * TILE * BF16, "issue_attention", staged,
                        ticks=ticks, also=("argument",))
            if single_context:
                cal.bytes["program_score_heads"] += RHS_BLOCK
            returned = add("result", QUERY_TILE * PHYSICAL_N * FP32, "return_quotient_input", issue)
            divided = add("vector", 0, "divide_attention", returned,
                          ticks=QUERY_TILE * ceil_div(len(group_heads) * channels, 32))
            size = QUERY_TILE * len(group_heads) * channels * BF16
            previous = add("dma", size, "publish_attention_heads", divided, also=("result",))
            outputs[group, row] = previous
    assert cal.bytes["issue_score"] == heads * shape.rows * channels * BF16
    assert cal.bytes["publish_attention_heads"] == shape.rows * shape.n * BF16
    return dict(qkv_end=qkv_end, first_qkv=was_qkv[0], subset=outputs[0, 0],
                first=[outputs[group, 0] for group in range(len(layout[1]))],
                full=list(outputs.values()), head_outputs=outputs, score_boundaries=score_boundaries,
                score_ready=score_ready, argument_live=(arg_first, arg_first + arg_scratch),
                result_live=(min(norm_bank, result_first), max(norm_bank + norm_scratch, result_stop)),
                result_peak=max(norm_bank + norm_scratch, result_stop), argument_peak=arg_first + arg_scratch)


def run(ports):
    archived_path = ARCHIVE / f"{ports}.json.gz"
    docs = {p: p.read_bytes() for p in (BASELINE, TIMED, INPUT, PARENT, CONFIG, archived_path)}
    base = next(row for row in json.loads(gzip.decompress(docs[BASELINE]))
                if row["ports"] == ports and row["bridge"] == PORT)
    timed, source, native = (json.loads(docs[p]) for p in (TIMED, INPUT, PARENT))
    parent = json.loads(gzip.decompress(docs[archived_path]))
    shape = Shape(**next(r["shape"] for r in source["results"]["sana"]
                         if r["core_vectors"] == TILE and r["dma_profile"] == "rolling_lhs"))
    profile = next(p for p in timed["results"] if p["ports"] == ports)
    assert native["config_sha256"] == sha256(docs[CONFIG]).hexdigest()
    geometry = native["geometry"]
    tail = phased_tail(shape, geometry, profile)
    width = tail["panel_group"]
    selected, priced = select_tiles(shape, width, profile, PORT, False)
    old = base["best_dma"]
    plan = next(r for r in timed["plans"] if r["order"] == old["order"])
    comparison = next(r for r in profile["comparison"] if r["order"] == old["order"])
    results = []
    middle = tuple(range(1, shape.rows // TILE - 1))
    candidates = (("backed", ()), ("reclaimed", selected or middle))
    for placement, kept in candidates:
        for mode, post_order in ((mode, order) for mode in ("fenced", "overlap", "protected")
                                 for order in ((0, 1), (1, 0))):
            def calendar(dma, result, rhs, quota):
                return AttentionCalendar(dma, result, rhs, quota, PORT, shape, width, kept, False)

            cal, phase, suffix, retained, result_base, argument = build_calendar(
                shape, plan, comparison, profile, tail, old["quota"], False,
                calendar_type=calendar, qkv_route=ROUTE, qkv_builder=coupled_schedule,
            )
            assert not retained and argument == old["argument_bytes"]
            cal.result_base = result_base
            cal.phase_task = phase
            cal.raw_exports = [i for i, (_, _, name, _) in enumerate(cal.tasks)
                               if name == ("row_ready" if old["order"] == "panel_backing" else "bridge_raw_store")]
            if placement == "backed":
                expected = old
            elif selected:
                expected = parent["protected"]
            else:
                expected = next(row for row in parent["observations"]
                                if row["mode"] == "middle_range" and row["policy"] == old["policy"])
            verification = cal.simulate(expected["policy"])
            assert (verification["finish"] + suffix, verification["completions_sha256"]) == (
                expected["export"], expected["completions_sha256"])
            endpoints = add_attention(cal, shape, geometry, mode, post_order)
            for policy in PRIORITIES:
                replay = cal.simulate(policy)
                starts, ends = cal.trace
                metrics = {k: max(ends[i] for i in endpoints[k]) for k in ("first_qkv", "first", "full")}
                metrics.update(qkv_store=ends[endpoints["qkv_end"]], subset=ends[endpoints["subset"]],
                               score_first=ends[endpoints["score_boundaries"][0]],
                               score_gate=ends[endpoints["score_ready"]], raw=replay["raw_export"])
                assert metrics["first"] <= metrics["full"] and metrics["subset"] <= metrics["first"]
                results.append(dict(placement=placement, mode=mode, post_order=post_order, policy=policy, metrics=metrics,
                                    reservation=dict(result=max(result_base, endpoints["result_peak"]),
                                                     argument=max(argument, endpoints["argument_peak"])),
                                    **{k: replay[k] for k in ("critical_path", "service_by_resource",
                                                              "completions_sha256")}))
    backed = [r for r in results if r["placement"] == "backed"]
    baseline = min(backed, key=lambda a: a["metrics"]["full"])
    keys = ("raw", "first_qkv", "first")
    qualified = [r for r in results if all(r["metrics"][k] <= baseline["metrics"][k] for k in keys)]
    best = min(qualified, key=lambda a: a["metrics"]["full"])
    original_limits = dict(raw=old["raw_export"], first_qkv=old["tile_zero"])
    protected = [r for r in results if all(r["metrics"][k] <= v for k, v in original_limits.items())]
    protected_backed = min((r for r in protected if r["placement"] == "backed"),
                           key=lambda a: a["metrics"]["full"])
    protected_best = min((r for r in protected if r["metrics"]["first"] <= protected_backed["metrics"]["first"]),
                         key=lambda a: a["metrics"]["full"])
    print(ports, baseline, best, protected_backed, protected_best, flush=True)
    return dict(ports=ports, selected=selected, prediction=priced, baseline=baseline, best=best,
                original_limits=original_limits, protected_backed=protected_backed,
                protected_best=protected_best, rows=results,
                archives={str(p.relative_to(REPORTS)): sha256(data).hexdigest() for p, data in docs.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.ports), separators=(",", ":")) + "\n")
