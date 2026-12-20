"""Lease the unused first spatial-result slot to real LTX raw ingress."""

import argparse
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path

from check_ltx_physical_result_layout import PAGE, QUEUE, allocate, result_layout
from ltx_direct_ring_capture import CONTROL, PRIOR, direct_capture
from ltx_nonstallable_ingress import fifo_peak
from ltx_spatial_pair_service import ARENA, BF16_BYTES, FP32_BYTES, LHS, N, RHS, VECTOR_LANES, WIDTH, div_up, issue, k_groups


PHYSICAL = PRIOR.parent.parent / "2026-12-20-ltx-physical-result-layout/physical_reuse.json.gz"
BATCH = 12


def contention_witness(writes, result_accesses, argument_words, result_words, lease_end):
    """Allocate stripes that do not bypass, preserving both FIFO clocks."""
    blocked = {tick for first, last in result_accesses for tick in range(first, last)}
    accesses = set()
    releases = []
    pools = [list(range(argument_words)), list(range(result_words))]
    used = [0, 0]
    moved = []
    for arrival, exit_tick in enumerate(writes):
        while releases and releases[0][0] <= arrival:
            _, pool, slot = heapq.heappop(releases)
            heapq.heappush(pools[pool], slot)
        if arrival == exit_tick:
            continue
        conflict = (arrival in blocked or exit_tick in blocked or arrival in accesses or exit_tick in accesses)
        if pools[0]:
            pool = 0
        elif (pools[1] and exit_tick < lease_end and
              not conflict):
            pool = 1
            accesses.update((arrival, exit_tick))
        else:
            return dict(feasible=False, failed_at=arrival, queued_until=exit_tick,
                        result_conflict=conflict,
                        result_credit=len(pools[1]))
        slot = heapq.heappop(pools[pool])
        heapq.heappush(releases, (exit_tick, pool, slot))
        used[pool] = max(used[pool], (argument_words, result_words)[pool] - len(pools[pool]))
        if pool:
            moved.append((arrival, exit_tick, slot))
    assert len(accesses) == 2 * len(moved) and not accesses & blocked
    return dict(feasible=True, peak_words=used, last_result_read=max(accesses, default=-1),
                result_bytes=2 * len(moved) * WIDTH,
                result_schedule_sha256=sha256(json.dumps(moved, separators=(",", ":")).encode()).hexdigest())


def mandatory_local_peak(writes, result_accesses, lease_end):
    """Relax result slot counts and pairwise conflicts to bound forced local stripes."""
    blocked = {tick for first, last in result_accesses for tick in range(first, last)}
    arrivals = [0] * len(writes)
    retirements = [0] * len(writes)
    for incoming, sent in enumerate(writes):
        if incoming == sent:
            continue
        if incoming in blocked or sent in blocked or sent >= lease_end:
            arrivals[incoming] += 1
            if sent < len(writes):
                retirements[sent] += 1
    live = 0
    max_live, peak_tick = 0, 0
    for t, (entered, left) in enumerate(zip(arrivals, retirements, strict=True)):
        live += entered - left
        if live > max_live:
            max_live, peak_tick = live, t
    return dict(words=max_live, tick=peak_tick)


def audit_layer(call, archived, transform_ticks, inverse_terms):
    channels = call["channels"]
    assert call["layer"] == archived["layer"]
    groups = k_groups(channels)
    modes = call["modes"][0]
    patches = modes["patches"]
    planes, rest = divmod(call["cold_rhs_bytes"], (channels // N) * len(groups) * RHS)
    assert patches == 4 * BATCH and rest == 0
    stripes = modes["words_per_bank"]
    writes = []
    batch = direct_capture(BATCH, groups, transform_ticks, planes, depth=stripes // 3,
                           arrival_period=1, writes=writes, stripes_per_patch=stripes)
    available, holding, ring, _, details = batch
    existing = archived["plans"][0]["records"]
    assert all(record["trace_sha256"] == details["bank_schedule_sha256"] for record in existing)
    fifo = fifo_peak(writes, 1) * WIDTH
    assert all(record["raw_fifo"] == fifo for record in existing)
    encoded = BATCH * len(groups) * planes * LHS
    residual = call["output_scalars"] * BF16_BYTES
    result, peak, _ = result_layout(BATCH, planes, channels, residual, 0, True, PAGE, QUEUE)
    spatial = next(end - start for name, start, end in result if name == "spatial_first")
    reordered, ready_peak = allocate(tuple((name, end - start, PAGE) for name, start, end in result
                                           if name != "spatial_first") + (("spatial_first", spatial, PAGE),))
    spatial_start = reordered[-1][1]
    assert ready_peak == peak and reordered[0] == result[0]
    inverse_ticks = div_up(2 * inverse_terms * channels, VECTOR_LANES)
    inverse_ticks += div_up(inverse_terms * channels * FP32_BYTES, WIDTH)
    max_borrow = ARENA - spatial_start
    static_borrow = ARENA - ready_peak
    trials = []
    for credit in sorted({record["credit"] for record in existing} | {2}):
        def argument(size):
            return allocate((("raw_ring", ring, PAGE), ("captured_group", holding, PAGE),
                             ("encoded_arguments", encoded, PAGE), ("raw_fifo", size, PAGE),
                             ("input_staging", WIDTH, PAGE),
                             *((f"rhs{i}", RHS, PAGE) for i in range(credit))))

        lo, hi = 0, fifo // WIDTH
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if argument(mid * WIDTH)[1] <= ARENA:
                lo = mid
            else:
                hi = mid - 1
        remaining, borrow = lo * WIDTH, fifo - lo * WIDTH
        plan, argument_peak = argument(remaining)
        assert argument_peak <= ARENA and (remaining == fifo or argument(remaining + WIDTH)[1] > ARENA)
        for order in ("plane-major", "K-major"):
            used_result = []
            metrics = issue(available, planes, order, credit, True, WIDTH, rhs_rate=256,
                            channels_out=channels, parts=len(groups), result_accesses=used_result)
            end = metrics["finish"]
            assert end >= available[-1][-1] > writes[-1]
            witness = None
            forced_local = mandatory_local_peak(writes, used_result, end)
            if borrow <= max_borrow:
                witness = contention_witness(writes, used_result, lo, borrow // WIDTH, end)
                assert not witness["feasible"] or forced_local["words"] <= lo

            finish = end + BATCH * (inverse_ticks + 1)
            trials.append(dict(credit=credit, order=order, pooled_bytes=borrow, result_static_tail=static_borrow,
                               result_preinverse_tail=max_borrow, argument_plan=plan, argument_peak=argument_peak,
                               inverse_start=end, raw_queue_release=writes[-1], ideal_four_pass_ticks=4 * finish,
                               local_fifo_words=lo, forced_local=forced_local,
                               result_layout=reordered, witness=witness))
    return dict(layer=call["layer"], geometric_passes=archived["plans"][0]["loads"],
                geometric_ticks=archived["plans"][0]["finish"], raw_fifo=fifo, trials=trials)


def run():
    control = json.loads(gzip.decompress(CONTROL.read_bytes()))
    archived_hash = PHYSICAL.read_bytes()
    physical = json.loads(gzip.decompress(archived_hash))
    evidence = next(row for row in json.loads(gzip.decompress(PRIOR.read_bytes()))["evidence"]
                    if row["resolution"] == 256)
    native = next(row for row in evidence["configurations"] if row["case"] == "spatial-sfc46")
    layers = [audit_layer(native["calls"][i], ref, control["transform_ticks"], control["inverse_terms"])
              for i, ref in zip((12, 13), physical["layers"], strict=True)]
    best = [min((trial["ideal_four_pass_ticks"] for trial in layer["trials"]
                 if trial["witness"] and trial["witness"]["feasible"]), default=None) for layer in layers]
    reference = physical["pair"]
    comparison = None
    if None not in best:
        deltas = [ticks - layer["geometric_ticks"] for ticks, layer in zip(best, layers, strict=True)]
        comparison = dict(bridge_ready=reference["bridge_ready"] + deltas[0],
                          finish=reference["finish"] + sum(deltas))
    return dict(layers=layers, reference=reference, raw_pair=comparison,
                physical_sha256=sha256(archived_hash).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":"), sort_keys=True) + "\n")
