"""Audit cross-attention Q weight prefetch in the exact and compact SANA schedules."""

import argparse
from bisect import bisect_left
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_sana_attention_output import MODEL
from check_sana_output_feedback_lease import ENDPOINTS, REPORTS, run
from check_transfer_insertion_windows import build_graph, service_order
from residual_layer_placement import ARGUMENT_CAPACITY, RHS_BLOCK, ceil_div


GEOMETRY = REPORTS.parents[1] / "models/sana-sprint-06b/geometry-2026-11-23.json"
PARENT = REPORTS / "2026-12-20-sana-output-port-codec/wide.json.gz"
QUOTA = 192 * 1024
BLOCKS = 5
PREFETCH_BYTES = BLOCKS * RHS_BLOCK
ARG_START = ARGUMENT_CAPACITY - PREFETCH_BYTES


def free_windows(orders, starts, ends, release, deadline):
    occupied = sorted({i for lane in ("dma", "argument") for i in orders[lane]}, key=starts.__getitem__)
    windows = []
    cursor = release
    for i in occupied:
        if ends[i] <= release:
            continue
        if starts[i] >= deadline:
            break
        if starts[i] > cursor:
            windows.append((cursor, starts[i]))
        cursor = max(cursor, ends[i])
    if cursor < deadline:
        windows.append((cursor, deadline))
    return windows


def fit(windows, ticks, packets, *, backwards=False):
    """Fixed nonpreemptive equal-size requests, in either admitting direction."""
    result = []
    for lower, upper in (reversed(windows) if backwards else windows):
        take = min((upper - lower) // ticks, packets - len(result))
        if backwards:
            result.extend(upper - ticks * (i + 1) for i in range(take))
        else:
            result.extend(lower + ticks * i for i in range(take))
        if len(result) == packets:
            return sorted(result)
    return None


def verify_prefetch(cal, attention, output, orders, releases, starts, ends, begin, packet_bytes, deadline):
    model = deepcopy(cal)
    placed = {lane: list(order) for lane, order in orders.items()}
    packet_time = ceil_div(packet_bytes, min(cal.rates["argument"], cal.rates["dma"]))
    prior = attention["qkv_end"]
    chosen = {}
    for index, tick in enumerate(releases):
        receive = model.add("dma", packet_bytes, "cross_q_rhs_prefetch", prior, ticks=packet_time)
        prior = receive
        model.exclusive_accesses[receive] = ("argument",)
        model.consumer_reservations.append((receive, attention["qkv_end"], "argument",
                                            begin + index * packet_bytes, begin + (index + 1) * packet_bytes))
        for lane in ("dma", "argument"):
            order = placed[lane]
            at = bisect_left([starts[i] if i < len(starts) else chosen[i] for i in order], tick)
            order.insert(at, receive)
        chosen[receive] = tick
    timeline = build_graph(model.tasks, placed, not_before=chosen)
    assert timeline is not None
    finished = timeline["end"]
    assert finished[:len(ends)] == ends
    assert finished[prior] <= deadline
    first = max(finished[i] for i in output["first"])
    assert finished[prior] <= first
    begin_ticks = [value - task[1] for value, task in zip(finished, model.tasks, strict=True)]
    work = {lane: sum(model.tasks[i][1] for i in jobs) for lane, jobs in placed.items()}
    assert all(begin_ticks[i] == tick for i, tick in chosen.items())
    model.audit(begin_ticks, finished, work)
    return finished[prior]


def probe(trace_graph, attention, output, row, reference):
    limits = reference["metrics"]
    if (row["placement"] != "backed" or row["format"] not in
            {"port_codec", "back_last", "back_middle", "back_alternate", "raw_reuse"}):
        return None
    if row["split_lease"] > QUOTA or any(row["metrics"][key] > limits[key] for key in (*ENDPOINTS, "full")):
        return None
    # QKV has released its argument leases. Both downstream workers still
    # retain their declared address-space bounds while the Q prefetch lives.
    assert max(attention["argument_peak"], output["peak_argument"]) <= ARG_START
    start, end = trace_graph.trace
    orders = service_order(trace_graph.tasks, start, trace_graph.exclusive_accesses)
    assert build_graph(trace_graph.tasks, orders)["end"] == end
    ready = end[attention["qkv_end"]]
    deadline = max(end[i] for i in output["first"])
    windows = free_windows(orders, start, end, ready, deadline)
    ticks = ceil_div(RHS_BLOCK, min(trace_graph.rates["argument"], trace_graph.rates["dma"]))
    assert ticks == 128
    choices = {}
    for packet_bytes in (RHS_BLOCK, PREFETCH_BYTES):
        packets = PREFETCH_BYTES // packet_bytes
        packet_ticks = ticks * (packet_bytes // RHS_BLOCK)
        earliest = fit(windows, packet_ticks, packets)
        latest = fit(windows, packet_ticks, packets, backwards=True)
        assert bool(earliest) == bool(latest)
        chosen = None
        if earliest:
            returned = verify_prefetch(trace_graph, attention, output, orders, earliest, start, end,
                                       ARG_START, packet_bytes, deadline)
            assert returned == earliest[-1] + packet_ticks
            verify_prefetch(trace_graph, attention, output, orders, latest, start, end,
                            ARG_START, packet_bytes, deadline)
            chosen = dict(earliest_completion=returned, latest_common_release=latest[0],
                          earliest_packets=earliest, latest_packets=latest)
        choices[packet_bytes] = chosen
    return dict(format=row["format"], policy=row["policy"], metrics=row["metrics"], release=ready,
                deadline=deadline, total_idle=sum(hi - lo for lo, hi in windows),
                largest_idle=max((hi - lo for lo, hi in windows), default=0), outcomes=choices,
                arg_live_high=max(attention["argument_peak"], output["peak_argument"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    geometry = GEOMETRY.read_bytes()
    model = MODEL.read_bytes()
    matrix = next(row for row in json.loads(geometry)["matrix_shapes"]
                  if row["name"] == "transformer_blocks.0.attn2.to_q")
    assert [matrix[key] for key in ("M", "N", "K")] == [1024, 1152, 1152]
    assert b"attn_output = self.attn2(" in model and b"hidden_states = hidden_states + gate_msa * attn_output" in model
    payload = PARENT.read_bytes()
    parent = json.loads(gzip.decompress(payload))
    frozen = parent["results"]["published"]["reference"]
    candidates = []

    def observe(cal, attention, output, row):
        result = probe(cal, attention, output, row, frozen)
        if result is None:
            return
        old = next(r for r in parent["candidates"] if all(r[key] == row[key] for key in
                   ("placement", "format", "variant", "early_panels", "policy")))
        assert old["digest"] == row["digest"] and old["metrics"] == row["metrics"]
        candidates.append(result)

    replay = run("wide", port_side=True, observe_candidate=observe)
    assert replay["results"]["published"]["reference"] == frozen
    assert {row["format"] for row in candidates} >= {"back_alternate", "port_codec"}
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(payload).hexdigest(),
                                           geometry_sha256=sha256(geometry).hexdigest(),
                                           model_source_sha256=sha256(model).hexdigest(),
                                           prefetch_bytes=PREFETCH_BYTES, argument_address=ARG_START,
                                           control=frozen["metrics"], candidates=candidates),
                                      indent=2) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
