"""Price the SANA attention output projection and the exact skip on shared ports."""

import argparse
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_sana_attention_consumer import (
    ARCHIVE, BASELINE, BF16, CONFIG, FP32, INPUT, PARENT, PORT, QUERY_TILE, REPORTS, ROUTE, TIMED,
    AttentionCalendar, Shape, add_attention, phased_tail,
)
from residual_k_service_calendar import PRIORITIES
from residual_layer_placement import ARGUMENT_CAPACITY, RHS_BLOCK, ceil_div, groups
from sana_ordered_consumer import CAPACITY
from sana_qkv_coupled_transfer import coupled_schedule
from sana_retained_qkv import build_calendar


PARENT_RUN = REPORTS / "2026-12-20-sana-attention-consumer"
MODEL = REPORTS / (
    "2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202/installed_sana_transformer.py"
)
K = 128
N = 128
GROUP_COLUMNS = 96
BLOCK_LHS = QUERY_TILE * K * BF16
FULL_LHS = 9 * BLOCK_LHS
PARTIAL_N = QUERY_TILE * N * FP32
FULL_PANEL_WEIGHTS = 9 * RHS_BLOCK


def add_output(cal, shape, attention, variant, *, feedback_bytes=PARTIAL_N, reuse=False,
               codec_ticks=0, early_panels=None, port_codec=False, backed_panels=()):
    assert shape.n == shape.k == 1152 and shape.rows == 1024
    heads = attention["head_outputs"]
    rows = tuple(range(0, shape.rows, QUERY_TILE))
    panels = range(shape.panels)
    n_k = shape.k_blocks
    attention_done = cal.join(*attention["full"])
    split = variant in ("first_full_tile", "first_k_blocks")
    overlap = variant != "fenced"
    assert feedback_bytes in (PARTIAL_N, PARTIAL_N // 2)
    assert split or (feedback_bytes, reuse, codec_ticks) == (PARTIAL_N, False, 0)
    assert codec_ticks >= 0 and (feedback_bytes != PARTIAL_N or codec_ticks == 0)
    early = shape.panels if split and early_panels is None else (early_panels or 0)
    assert (0 < early <= shape.panels) if split else early == 0
    assert not port_codec or (split and feedback_bytes < PARTIAL_N and codec_ticks)
    assert not backed_panels or (split and feedback_bytes == PARTIAL_N and reuse)
    assert set(backed_panels) <= set(range(early))
    ready = attention["qkv_end"] if overlap else attention_done
    raw_ready = cal.join(*cal.raw_exports)
    outputs = {}
    inv = {}
    peak_argument = peak_result = split_lease = 0

    def add(resource, size, kind, *deps, ticks=None, also=()):
        op = cal.add(resource, size, kind, *deps, ticks=ticks)
        if also:
            cal.exclusive_accesses[op] = also
        return op

    def reserve(task, after, domain, first, size, overlapping):
        nonlocal peak_argument, peak_result
        stop = first + size
        active = attention["argument_live" if domain == "argument" else "result_live"]
        if overlapping:
            assert stop <= active[0] or first >= active[1]
        cal.consumer_reservations.append((task, after, domain, first, stop))
        if domain == "argument":
            peak_argument = max(peak_argument, stop)
        else:
            peak_result = max(peak_result, stop)

    def inputs(row, k=None):
        needed = (range(len(heads) // len(rows)) if k is None else
                  range(k * K // GROUP_COLUMNS, ((k + 1) * K - 1) // GROUP_COLUMNS + 1))
        return [heads[g, row] for g in needed]

    def weight(previous, allocation, overlapping):
        read = add("dma", RHS_BLOCK, "out_rhs", previous, also=("argument",))
        reserve(read, ready if overlapping else attention_done, "argument", *allocation, overlapping)
        return read

    def feedback_access(amount, kind, before, backed):
        # The packet stays on the result path. Spilled FP32 needs the DMA
        # and result endpoint together. The local converter holds the
        # result port through its serial conversion and compact transfer.
        if backed:
            rate = min(cal.rates["result"], cal.rates["dma"])
            return add("result", amount, kind, before, ticks=ceil_div(amount, rate), also=("dma",))
        if port_codec and amount < PARTIAL_N:
            ticks = ceil_div(amount, cal.rates["result"]) + codec_ticks * QUERY_TILE
            return add("result", amount, kind, before, ticks=ticks)
        return add("result", amount, kind, before)

    def contract(p, k_order, row, lhs, rhs, previous, resume, *, returning=PARTIAL_N, backed=False):
        # Program and consume each K block without yielding the matrix
        # context. A full contraction retains its accumulator throughout.
        blocks = len(k_order)
        ticks = blocks * (QUERY_TILE + ceil_div(RHS_BLOCK, cal.rates["matrix"]))
        issue = add("matrix", blocks * BLOCK_LHS, "out_issue", lhs, *rhs, previous, resume,
                    ticks=ticks, also=("argument",))
        cal.bytes["out_program"] += blocks * RHS_BLOCK
        inv.setdefault((row, p), []).extend(k_order)
        if returning != PARTIAL_N and codec_ticks and not port_codec:
            issue = add("vector", 0, "out_encode_feedback", issue, ticks=codec_ticks * QUERY_TILE)
        kind = "out_fp32_return" if returning == PARTIAL_N else "out_narrow_partial_store"
        return feedback_access(returning, kind, issue, backed)

    def finish(p, row, previous, bias):
        raw = add("dma", QUERY_TILE * N * BF16, "out_residual_read", raw_ready, previous)
        ready_out = add("vector", 0, "out_bias_gate_add", previous, bias, raw, ticks=5 * QUERY_TILE)
        outputs[p, row] = add("dma", QUERY_TILE * N * BF16, "out_publish", ready_out, also=("result",))
        return outputs[p, row]

    if split:
        # Keep a first cohort's full FP32 partials live. After QKV,
        # choose the larger contiguous range outside active attention.
        result_ranges = [(0, attention["result_live"][0]), (attention["result_live"][1], CAPACITY)]
        a_result, stop = max(result_ranges, key=lambda a: a[1] - a[0])
        local_panels = tuple(p for p in range(early) if p not in backed_panels)
        addresses = {p: i * feedback_bytes for i, p in enumerate(reversed(local_panels))}
        feedback_region = len(local_panels) * feedback_bytes
        # The first full return can grow past its old half-slot into the
        # extra space at the end. Remaining full returns use that same
        # address after its previous result has drained.
        final_address = addresses[0] if reuse and 0 in addresses else feedback_region
        scratch = (2 * N * FP32 if port_codec else N * FP32 if backed_panels else 0)
        result_size = final_address + PARTIAL_N + QUERY_TILE * N * BF16 + scratch
        split_lease = result_size
        assert a_result + result_size <= stop
        arg_size = FULL_PANEL_WEIGHTS + BLOCK_LHS
        assert arg_size <= attention["argument_live"][0]
        previous = ready
        if variant == "first_full_tile":
            previous = cal.join(previous, *inputs(0))
        state = {}
        live = {}
        biases = [add("dma", 2 * N * FP32, "out_bias_and_gate", previous) for _ in range(early)]
        for k in range(n_k):
            lhs = add("dma", BLOCK_LHS, "out_k_read", previous, *inputs(0, k), also=("argument",))
            reserve(lhs, ready, "argument", 0, arg_size, True)
            w = [weight(previous, (0, arg_size), True) for _ in range(early)]
            for p in range(early):
                # Allocate panel 0 at the high end, where a full result
                # can reuse its slot without touching the other panels.
                backed = p in backed_panels
                if k:
                    resume = feedback_access(feedback_bytes, "out_reload_fp32", state.pop(p), backed)
                    if not backed:
                        del live[p]
                    if codec_ticks and not port_codec:
                        resume = add("vector", 0, "out_decode_feedback", resume, ticks=codec_ticks * QUERY_TILE)
                else:
                    resume = None
                final = k == n_k - 1
                width = PARTIAL_N if final else feedback_bytes
                start = final_address if final else addresses.get(p)
                if start is not None:
                    assert all(start + width <= lo or start >= hi for lo, hi in live.values())
                returned = contract(p, (k,), 0, lhs, (w[p],), previous, resume,
                                    returning=width, backed=backed and not final)
                reserve(returned, ready, "result", a_result, result_size, True)
                previous = returned
                if final:
                    previous = finish(p, 0, previous, biases[p])
                else:
                    state[p] = returned
                    if start is not None:
                        live[p] = start, start + width
        assert not state and not live
        tail = cal.join(previous, attention_done)
        trailing = rows[1:] if early == shape.panels else rows
        width = 6
        arg_base = 0
        a_result = 0
    else:
        width = 3 if overlap else 6
        arg_base = 0
        a_result = (0 if not overlap or attention["result_live"][0] >= PARTIAL_N * 2
                    else attention["result_live"][1])
        tail = ready
        trailing = rows

    # Whole-K contractions retain a panel's FP32 accumulator in the
    # matrix context until it returns, using weight groups across rows.
    for p0, p1 in groups(shape.panels, width):
        arg_size = (p1 - p0) * FULL_PANEL_WEIGHTS + FULL_LHS
        overlapping = overlap and not split
        result_size = PARTIAL_N + QUERY_TILE * N * BF16
        bias = {p: add("dma", 2 * N * FP32, "out_bias_and_gate", tail) for p in range(p0, p1)}
        weights = {(p, k): weight(tail, (arg_base, arg_size), overlapping)
                   for p in range(p0, p1) for k in range(n_k)}
        for row in trailing:
            first = max(p0, early) if row == 0 and split else p0
            if first >= p1:
                continue
            lhs = add("dma", FULL_LHS, "out_full_read", tail, *inputs(row), also=("argument",))
            reserve(lhs, ready if overlapping else attention_done, "argument", arg_base, arg_size, overlapping)
            for p in range(first, p1):
                order = tuple(range(n_k))
                tail = contract(p, order, row, lhs, [weights[p, k] for k in order], tail, None)
                reserve(tail, ready if overlapping else attention_done, "result", a_result, result_size, overlapping)
                tail = finish(p, row, tail, bias[p])
    assert len(inv) == len(rows) * shape.panels and all(k == list(range(n_k)) for k in inv.values())
    assert cal.bytes["out_publish"] == cal.bytes["out_residual_read"] == shape.output
    assert cal.bytes["out_issue"] == len(rows) * shape.panels * n_k * BLOCK_LHS
    assert cal.bytes["out_rhs"] == shape.rhs + early * FULL_PANEL_WEIGHTS
    assert cal.bytes["out_reload_fp32"] == early * (n_k - 1) * feedback_bytes
    return dict(first=[outputs[p, 0] for p in panels], full=list(outputs.values()),
                gate=ready, peak_result=peak_result, peak_argument=peak_argument,
                split_lease=split_lease)


def run(ports):
    archive_path = PARENT_RUN / f"{ports}.json.gz"
    qkv_path = ARCHIVE / f"{ports}.json.gz"
    paths = (BASELINE, TIMED, INPUT, PARENT, CONFIG, archive_path, qkv_path, MODEL)
    docs = {p: p.read_bytes() for p in paths}
    assert b"hidden_states = hidden_states + gate_msa * attn_output" in docs[MODEL]
    saved = json.loads(gzip.decompress(docs[archive_path]))
    qkv = json.loads(gzip.decompress(docs[qkv_path]))
    base = next(row for row in json.loads(gzip.decompress(docs[BASELINE]))
                if row["ports"] == ports and row["bridge"] == PORT)
    timed, source, native = (json.loads(docs[p]) for p in (TIMED, INPUT, PARENT))
    shape = Shape(**next(r["shape"] for r in source["results"]["sana"]
                         if r["core_vectors"] == 128 and r["dma_profile"] == "rolling_lhs"))
    profile = next(p for p in timed["results"] if p["ports"] == ports)
    assert native["config_sha256"] == sha256(docs[CONFIG]).hexdigest()
    geometry = native["geometry"]
    tail = phased_tail(shape, geometry, profile)
    old = base["best_dma"]
    plan = next(r for r in timed["plans"] if r["order"] == old["order"])
    comparison = next(r for r in profile["comparison"] if r["order"] == old["order"])
    results = []
    pre = []
    middle = tuple(range(1, shape.rows // 128 - 1))
    for label, kept in (("backed", ()), ("reclaimed", middle)):
        # Same original latency contract, with a forced wide-DMA
        # placement to check that the old negative control survives.
        parent = min((r for r in saved["rows"] if r["placement"] == label and r["mode"] == "protected"),
                     key=lambda r: r["metrics"]["full"])
        for variant in ("fenced", "row_ready", "first_full_tile", "first_k_blocks"):
            def calendar(dma, result, rhs, quota):
                return AttentionCalendar(dma, result, rhs, quota, PORT, shape, tail["panel_group"], kept, False)

            cal, phase, suffix, retained, result_base, argument = build_calendar(
                shape, plan, comparison, profile, tail, old["quota"], False,
                calendar_type=calendar, qkv_route=ROUTE, qkv_builder=coupled_schedule,
            )
            assert not retained and argument == old["argument_bytes"]
            cal.result_base = result_base
            cal.phase_task = phase
            cal.raw_exports = [i for i, (_, _, name, _) in enumerate(cal.tasks)
                               if name == ("row_ready" if old["order"] == "panel_backing" else "bridge_raw_store")]
            expected = old if label == "backed" else (qkv["protected"] if ports == "narrow" else next(
                r for r in qkv["observations"] if r["mode"] == "middle_range" and r["policy"] == old["policy"]))
            assert cal.simulate(expected["policy"])["completions_sha256"] == expected["completions_sha256"]
            if variant == "fenced":
                archived = deepcopy(cal)
                add_attention(archived, shape, geometry, "protected", parent["post_order"])
                prior = archived.simulate(parent["policy"])
                assert prior["completions_sha256"] == parent["completions_sha256"]
            attention = add_attention(cal, shape, geometry, "protected", parent["post_order"], single_context=True)
            if variant == "first_k_blocks":
                cal.simulate(parent["policy"])
                _, ends = cal.trace
                groups_ready = [max(ends[attention["head_outputs"][g, 0]] for g in range(
                    k * K // GROUP_COLUMNS, ((k + 1) * K - 1) // GROUP_COLUMNS + 1)) for k in range(shape.panels)]
                all_heads = max(groups_ready)
                pre.append(dict(placement=label, head_blocks=groups_ready, qkv_seal=ends[attention["qkv_end"]],
                                ready_without_competition=max(groups_ready[0], ends[attention["qkv_end"]]),
                                all_heads=all_heads))
            out = add_output(cal, Shape(shape.rows, shape.n, shape.n), attention, variant)
            for policy in PRIORITIES:
                replay = cal.simulate(policy)
                _, finished = cal.trace
                metrics = dict(raw=replay["raw_export"], **{
                    name: max(finished[i] for i in refs) for name, refs in
                    (("first_qkv", attention["first_qkv"]), ("first_attention", attention["first"]),
                     ("first", out["first"]), ("full", out["full"]))})
                results.append(dict(placement=label, variant=variant, policy=policy, metrics=metrics,
                                    reservation=dict(result=max(result_base, attention["result_peak"], out["peak_result"]),
                                                     argument=max(argument, attention["argument_peak"], out["peak_argument"])),
                                    bytes={k: v for k, v in cal.bytes.items() if k.startswith("out_")}))
    limits = saved["original_limits"]
    qualified = [r for r in results if all(r["metrics"][k] <= v for k, v in limits.items())]
    incumbent = min((r for r in qualified if r["placement"] == "backed"), key=lambda r: r["metrics"]["full"])
    best = min((r for r in qualified if all(r["metrics"][k] <= incumbent["metrics"][k]
                                           for k in ("first_attention", "first"))),
               key=lambda r: r["metrics"]["full"])
    print(ports, pre, incumbent, best, flush=True)
    return dict(ports=ports, limits=limits, earliest_head_certificate=pre, incumbent=incumbent,
                best=best, candidates=results,
                archives={str(p.relative_to(REPORTS)): sha256(data).hexdigest() for p, data in docs.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.ports), separators=(",", ":")) + "\n")
