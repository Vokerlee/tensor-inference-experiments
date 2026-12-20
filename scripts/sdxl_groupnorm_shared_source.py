"""Price same-address GroupNorm1 reconstruction through the SDXL shortcut tile."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Calendar
from sdxl_shortcut_layer_calendar import (
    ARGUMENT_CAPACITY, CHUNK, HALO, PACKED_WORD, PARTIAL_WORD, RESULT, RESULT_CAPACITY, SIDE, Projection,
    configure, layout, replay,
)
from sdxl_shortcut_retention_frontier import ARCHIVE, PANEL, ROOT, TILE, WEIGHT_BLOCK, ceil_div, shortcuts


CONTROL = ROOT / "reports/statistics/2026-12-20-sdxl-shortcut-layer-calendar/result.json"
MODES = ("shortcut-first", "rematerialize-fused", "rematerialize-staged",
         "rematerialize-locked", "free-vector")


def graph_contract(trace):
    nodes = trace["events"]
    norm1, silu1, conv1, norm2, silu2, dropout, conv2, skip, add = nodes[103:112]

    def read_ids(value):
        return [event["id"] for event in nodes if not event["alias_only"]
                and any(operand["storage"] == value["storage"] for operand in event["inputs"])]

    source = norm1["inputs"][0]
    later = norm2["inputs"][0]
    assert [event["operation"] for event in (norm1, norm2)] == ["aten.group_norm.default"] * 2
    assert source == skip["inputs"][0] and later == conv1["outputs"][0]
    for chain in ((norm1, silu1, conv1), (norm2, silu2, dropout, conv2)):
        assert all(a["outputs"][0]["storage"] == b["inputs"][0]["storage"]
                   for a, b in zip(chain, chain[1:]))
    assert {v["storage"] for v in add["inputs"]} == {e["outputs"][0]["storage"] for e in (conv2, skip)}
    assert source["storage"] != later["storage"] and read_ids(source) == [103, 110] and read_ids(later) == [106]
    return [
        dict(node=op["id"], raw=v["storage"], readers=read_ids(v), shape=v["shape"],
             raw_bytes=v["logical_bytes"], options=op["operator_options"])
        for op, v in ((norm1, source), (norm2, later))
    ]


class SourceCalendar(Calendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.markers = {kind: finished[i] for i, (_, _, kind, _) in enumerate(self.tasks)
                        if kind in {"shared_source_release", "main1_completed", "norm2_root", "shortcut_commit"}}


def candidate(cut, dma, reader, quota, groups, mode, *, gather=None, gather_bytes=0):
    k, n = cut["k"], cut["n"]
    raw, out = 2 * k, 2 * n
    summary_bytes = 8 * groups
    assert k % groups == 0
    arg_staging = 2 * CHUNK * PACKED_WORD + 2 * WEIGHT_BLOCK
    raw_halo = HALO**2 * raw
    common_result = 2 * TILE * out + TILE * PARTIAL_WORD + 2 * CHUNK * PARTIAL_WORD
    stats_local = 0 if mode == "shortcut-first" else summary_bytes
    norm_scratch = SIDE * raw if mode == "shortcut-first" else summary_bytes
    peak = max(raw_halo + arg_staging + norm_scratch + stats_local, HALO**2 * out + arg_staging) + gather_bytes
    if peak > ARGUMENT_CAPACITY or common_result > RESULT_CAPACITY:
        return None
    cal = configure(dma, reader, SourceCalendar)
    proj = Projection(cal, reader, gather=gather)
    base = layout(cal, k, True, None, "norm1")
    root = cal.add("argument", stats_local, "norm1_stats_commit", ticks=None)
    summaries = {}

    def transform(block, index, rows, lhs):
        group_width = k // groups
        first = (block * PANEL) // 9 // group_width
        last = ((block + 1) * PANEL - 1) // 9 // group_width
        span = first, last
        if span not in summaries:
            byte_count = (last - first + 1) * 8
            summaries[span] = cal.add("argument", byte_count, "norm1_stats_read", root, base)
        # Keep a complete K128 batch in the existing LHS slots. The fused
        # path gives the vector access to the staged raw words and the
        # matrix direct access to the corresponding normalized words.
        operand_bytes = rows * PACKED_WORD
        duration = 0 if mode == "free-vector" else 3 * rows
        if mode == "rematerialize-staged":
            lhs = cal.add("argument", operand_bytes, "norm1_raw_latch_read", lhs)
        ready = cal.add("vector", operand_bytes, "norm1_reconstruct", lhs, summaries[span], ticks=duration)
        if mode == "rematerialize-staged":
            ready = cal.add("argument", operand_bytes, "norm1_reconstructed_latch_write", ready)
        if mode == "rematerialize-locked":
            cal.exclusive_accesses[ready] = ("argument",)
        return ready

    if mode == "shortcut-first":
        shortcut = proj.contract(k, n, TILE, base, shortcut=True)
        used = cal.add("vector", 0, "shared_source_release", shortcut, ticks=0)
        normalized = cal.add("vector", raw_halo, "norm1_inplace", used, ticks=3 * ceil_div(raw_halo // 2, PANEL))
        main1 = proj.contract(9 * k, n, TILE, normalized)
    else:
        main1 = proj.contract(9 * k, n, TILE, cal.join(base, root), lhs_transform=transform)
        shortcut = proj.contract(k, n, TILE, cal.join(base, main1), shortcut=True)
        used = cal.add("vector", 0, "shared_source_release", shortcut, ticks=0)
    main_visible = cal.add("vector", 0, "main1_completed", main1, ticks=0)
    shortcut_local = min(quota // out, TILE) * out
    shortcut_back = TILE * out - shortcut_local
    local = cal.add("result", shortcut_local, "shortcut_local", shortcut)
    spill = cal.add("dma", shortcut_back, "shortcut_spill", shortcut)
    sc = cal.add("vector", 0, "shortcut_commit", local, spill, ticks=0)
    stats2 = cal.add("vector", TILE * out, "norm2_stats", main_visible)
    backed = cal.add("dma", TILE * out, "main1_backing", main_visible)
    fence = cal.add("vector", 0, "norm2_root", sc, stats2, backed, used, ticks=0)
    staged = layout(cal, n, True, fence, "norm2")
    activated = cal.add("vector", HALO**2 * out, "norm2_silu", staged, ticks=3 * ceil_div(HALO**2 * n, PANEL))
    main2 = proj.contract(9 * n, n, TILE, activated)
    local_read = cal.add("result", shortcut_local, "shortcut_local_read", fence)
    reload = cal.add("dma", shortcut_back, "shortcut_restore", fence)
    main_join = cal.add("result", TILE * out, "main2_add_operand", main2)
    joined = cal.add("vector", TILE * out, "residual_add_scale", main_join, local_read, reload,
                     ticks=TILE * (n // PANEL) * 2)
    stored = cal.add("dma", TILE * out, "output_store", joined)
    cal.add("vector", 0, "row_ready", stored, ticks=0)
    floor = TILE * (9 * k * n + 9 * n * n + k * n) // PANEL**2
    assert cal.bytes["main_issue"] + cal.bytes["shortcut_issue"] == floor * PACKED_WORD
    trials = []
    for policy in PRIORITIES:
        row = cal.simulate(policy)
        assert cal.markers["shared_source_release"] <= cal.markers["norm2_root"]
        trials.append(dict(**row, markers=cal.markers))
    best = min(trials, key=lambda x: (x["finish"], x["first_full_row"], x["policy"]))
    return dict(argument_peak=peak, result_peak=common_result, shortcut_local=shortcut_local,
                bytes=dict(cal.bytes), **best)


def run():
    data = ARCHIVE.read_bytes()
    source = json.loads(gzip.decompress(data))
    graph = graph_contract(source)
    raw = CONTROL.read_bytes()
    original = json.loads(raw)
    cut, = (c for c in shortcuts(source) if c["name"] == original["cut"])
    count = graph[0]["options"]["num_groups"]
    assert cut["k"] == graph[0]["shape"][1] and cut["n"] == graph[1]["shape"][1]
    result = []
    for case in original["cases"]:
        dma, reader, quota = (case[k] for k in ("dma", "reader", "retained_bytes"))
        control = case["best"]
        realized = replay(cut, dma, reader, quota, dict(zip(("early", "projected_resident", "raw_resident"),
                                                            control["static_counts"], strict=True)),
                          control["order"], control["late_runs_first"])
        assert realized["finish"] == control["finish"] and realized["completions_sha256"] == control["completions_sha256"]
        plans = {mode: candidate(cut, dma, reader, quota, count, mode) for mode in MODES}
        print(dma, reader, quota, control["finish"], {k: v["finish"] if v else None for k, v in plans.items()}, flush=True)
        result.append(dict(dma=dma, reader=reader, quota=quota, archived_static=control, candidates=plans))
    return dict(status="complete", source_sha256=sha256(data).hexdigest(),
                control_sha256=sha256(raw).hexdigest(), graph=graph, group_stats_bytes=8 * count,
                concurrent_full_halos_bytes=2 * HALO**2 * cut["k"] * 2,
                arg_capacity=ARGUMENT_CAPACITY, profiles=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
