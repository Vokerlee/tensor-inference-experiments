"""Price source evacuation and cold RHS on two adjacent encoded LTX convolutions."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ltx_decoder_bank_transfer import DEPTH, REPORTS, RHS_PORT, VECTOR_LANES, WIDTH, div_up
from symbolic_fourier_46 import sfc4_46


PRIOR = REPORTS / "2026-12-20-ltx-decoder-bank-transfer/result.json.gz"
K = 256
N = 128
CHANNELS = 1024
ARENA = 2 * 1024**2
BF16_BYTES = 2
FP32_BYTES = 4
SPATIAL = 36
TAPS = 3
PARTS = TAPS * CHANNELS // K
STRIPES_PER_SITE = CHANNELS // (WIDTH // BF16_BYTES)
STRIPES = SPATIAL * TAPS * STRIPES_PER_SITE
LHS = K + FP32_BYTES
RHS = N * LHS
RETURN = N * FP32_BYTES


def k_groups(channels=CHANNELS):
    stripes_per_site = channels // (WIDTH // BF16_BYTES)
    groups = [[] for _ in range(TAPS * channels // K)]
    for row in range(SPATIAL * TAPS * stripes_per_site):
        frame, lane = divmod(row, SPATIAL * stripes_per_site)
        groups[frame * (channels // K) + (lane % stripes_per_site) // 2].append(row)
    assert set(map(len, groups)) == {SPATIAL * 2}
    return groups


def source_schedule(mode, groups):
    """Emit the fixed raster writes and a legal read for each 256 B stripe."""
    write = [None] * STRIPES
    read = [None] * STRIPES
    done = 0
    readers_per_group = [list(g) for g in groups]
    if mode == "striped":
        groups_in_flight = 0
        for tick in range(STRIPES):
            write[tick] = tick
            assert tick < DEPTH or read[tick - DEPTH] is not None
            if done < tick:
                groups_in_flight += 4
                if groups_in_flight == 8:
                    read[done] = tick
                    done += 1
                    groups_in_flight = 0
        assert groups_in_flight in (0, 4)
        # Finish a half read with a full-width read after ingress. Charge the
        # whole cycle and the same complete output reservation.
        time = STRIPES
    elif mode == "paused":
        time = 0
        for row in range(STRIPES):
            if row >= DEPTH:
                read[done] = time
                assert done == row - DEPTH
                done += 1
                time += 1
            write[row] = time
            time += 1
    elif mode == "tap-paused":
        time = 0
        tap = STRIPES // TAPS
        for start in range(0, STRIPES, tap):
            for row in range(start, start + tap):
                write[row] = time
                time += 1
            for group in readers_per_group[start // tap * (PARTS // TAPS):(start // tap + 1) * (PARTS // TAPS)]:
                for row in group:
                    read[row] = time
                    time += 1
    else:
        write = list(range(STRIPES))
        time = STRIPES
    for group in readers_per_group:
        for row in group:
            if read[row] is None:
                read[row] = time
                time += 1
    depth = STRIPES if mode == "deep" else DEPTH
    assert all(w < r < (write[i + depth] if i + depth < STRIPES else time)
               for i, (w, r) in enumerate(zip(write, read, strict=True)))
    assert len(set(read)) == len(read) and len(set(write)) == len(write)
    if mode != "striped":
        assert set(write).isdisjoint(read)
    return dict(write_finish=max(write) + 1, copy_finish=time, read=read, write=write, ring_bytes=depth * WIDTH)


def raw_peak(events):
    live = peak = 0
    for when in sorted(events):
        live += events[when]
        assert live >= 0
        peak = max(peak, live)
    assert not live
    return peak * WIDTH


def prepare(patches, schedule, groups, transform_ticks, planes, budget, *, admissions=None):
    """Use the earliest finite-credit patch admission in the fixed group order."""
    reservation = Counter()
    read, copy_finish = schedule["read"], schedule["copy_finish"]
    available = []
    time = released = 0
    packet_bytes = planes * LHS
    for _ in range(patches):
        def candidate(start):
            pending = reservation.copy()
            finish = time
            times = []
            for group in groups:
                arrivals = [start + read[row] + 1 for row in group]
                pending.update(arrivals)
                first = max(finish, *arrivals)
                captured = first + div_up(len(group) * WIDTH, WIDTH)
                pending[captured] -= len(group)
                finish = captured + transform_ticks + div_up(packet_bytes, WIDTH)
                times.append(finish)
            return pending, times

        # No earlier patch adds raw bytes after the current admission.
        # Delaying the new patch can only free old bytes earlier relative
        # to its new writes and reduce vector backlog in its own groups.
        low, high = released, max(released, time)
        ceiling, _ = candidate(high)
        if raw_peak(ceiling) > budget:
            return None
        while low < high:
            middle = (low + high) // 2
            pending, _ = candidate(middle)
            if raw_peak(pending) <= budget:
                high = middle
            else:
                low = middle + 1
        reservation, times = candidate(low)
        assert raw_peak(reservation) <= budget
        if admissions is not None:
            admissions.append(low)
        released = low + copy_finish
        available.append(times)
        time = times[-1]
    return available, raw_peak(reservation)


def issue(available, blocks, order, credit, cold, result_rate, *, rhs_rate=RHS_PORT, prefill_ticks=0,
          channels_out=CHANNELS, parts=PARTS, result_accesses=None):
    """Compare two static traversals with a finite prefetch ring."""
    panels, planes, patches = channels_out // N, blocks, len(available)
    if order == "plane-major":
        requests = [(plane, panel, group) for plane in range(planes) for panel in range(panels)
                    for group in range(parts)]
    else:
        requests = [(plane, panel, group) for group in range(parts) for plane in range(planes)
                    for panel in range(panels)]
    rhs_ticks = div_up(RHS, rhs_rate)
    prefilled = min(credit, prefill_ticks // rhs_ticks) if cold else 0
    rhs_free = array_free = returns = 0
    released = []
    feedback_ticks = div_up(RETURN, result_rate)
    spilled = 0
    accounts = Counter()
    for i, (plane, panel, group) in enumerate(requests):
        if cold and i >= prefilled:
            rhs_free = max(rhs_free, released[i - credit] if i >= credit else 0) + rhs_ticks
        assert accounts[plane, panel] == group
        accounts[plane, panel] += 1
        first = max(array_free, rhs_free)
        for patch in range(patches):
            first = max(first, available[patch][group])
            if order == "K-major" and group:
                first = max(first, returns) + feedback_ticks
                returns = first
                if result_accesses is not None:
                    result_accesses.append((returns - feedback_ticks, returns))
                spilled += RETURN
            first += 1
            if order == "K-major" or group == parts - 1:
                returns = max(returns, first) + feedback_ticks
                if result_accesses is not None:
                    result_accesses.append((returns - feedback_ticks, returns))
                if order == "K-major" and group < parts - 1:
                    spilled += RETURN
        array_free = first
        released.append(first)
    assert all(group == parts for group in accounts.values())
    return dict(finish=max(array_free, returns), issue_count=len(requests) * patches,
                metadata_feedback_bytes=spilled, rhs_blocks=len(requests),
                **({"prefilled_rhs": prefilled} if prefill_ticks else {}))


def batch(call, patches, total_patches, mode, cold, planes, transform_ticks, inverse_ticks, residual_bytes,
          *, schedule=None, argument_limit=ARENA, direct_capture=None,
          rhs_rate=RHS_PORT, prefill_ticks=0):
    if schedule is None and direct_capture is None:
        schedule = source_schedule(mode, k_groups())
    encoded = patches * PARTS * planes * LHS
    if direct_capture is None:
        # Provision the raw bank capacity and complete encoded patch batch.
        ring = schedule["ring_bytes"]
        budget = argument_limit - ring - encoded - WIDTH - 2 * RHS
        if budget < 0:
            return None
        prepared = prepare(patches, schedule, k_groups(), transform_ticks, planes, budget)
        if prepared is None:
            return None
        available, copies = prepared
        copy_finish = schedule["copy_finish"]
        extra = {}
    else:
        ready = direct_capture(patches, k_groups(), transform_ticks, planes)
        if ready is None:
            return None
        available, copies, ring, copy_finish, extra = ready
    input_space = ring + copies + encoded + WIDTH
    credit = (argument_limit - input_space) // RHS
    if credit < 2:
        return None
    result_space = planes * patches * CHANNELS * FP32_BYTES + patches * 16 * CHANNELS * FP32_BYTES + residual_bytes
    assert result_space <= ARENA
    menus = {order: issue(available, planes, order, credit, cold, WIDTH, rhs_rate=rhs_rate, prefill_ticks=prefill_ticks)
             for order in ("plane-major", "K-major")}
    assert all(r["issue_count"] * total_patches == call["dense_issue_ticks"] * patches for r in menus.values())
    assert all(r["rhs_blocks"] * RHS == call["cold_rhs_bytes"] for r in menus.values())
    best = min(menus, key=lambda mode: menus[mode]["finish"])
    return dict(finish=menus[best]["finish"] + patches * inverse_ticks,
                output_ready=menus[best]["finish"] + patches * inverse_ticks,
                copy_finish=copy_finish, first_k_ready=available[0][0],
                last_k_ready=available[-1][-1], raw_ring=ring,
                copy_peak=copies, encoded=encoded, arg_reserved=input_space + credit * RHS,
                minimum_arg=input_space + 2 * RHS, credit=credit, result_reserved=result_space,
                order=best, schedules=menus, **extra)


def layer(call, patches, mode, cold, planes, transform_ticks, inverse_ticks, residual_bytes,
          *, schedule=None, argument_limit=ARENA, direct_capture=None,
          rhs_rate=RHS_PORT, prefill_ticks=0):
    result_per_patch = (planes + 16) * CHANNELS * FP32_BYTES
    limit = min(patches, (ARENA - residual_bytes) // result_per_patch)
    candidates = []
    cache = {}
    for size in range(1, limit + 1):
        widths = [min(size, patches - i) for i in range(0, patches, size)]
        plan = []
        for i, width in enumerate(widths):
            lead = prefill_ticks if i == 0 else 0
            key = width, lead
            if key not in cache:
                cache[key] = batch(call, width, patches, mode, cold, planes, transform_ticks, inverse_ticks,
                                   residual_bytes, schedule=schedule, argument_limit=argument_limit,
                                   direct_capture=direct_capture, rhs_rate=rhs_rate, prefill_ticks=lead)
            plan.append(cache[key])
        if any(row is None for row in plan):
            continue
        candidates.append(dict(finish=sum(row["finish"] for row in plan),
                               minimum_arg=max(row["minimum_arg"] for row in plan), widths=widths, batches=plan))
    if not candidates:
        return None
    best = min(candidates, key=lambda row: (row["finish"], row["minimum_arg"]))
    best["candidate_finishes"] = [{key: value for key, value in row.items() if key != "batches"}
                                  for row in candidates]
    return best


def run():
    data = PRIOR.read_bytes()
    archived = json.loads(gzip.decompress(data))
    forms = sfc4_46()
    source_terms = int(np.count_nonzero(forms.source))
    inverse_terms = int(np.count_nonzero(forms.output))
    planes = forms.products
    # Explicit, conservative, unfused linear transform with no coefficient
    # broadcast saving. Each term charges a multiply and add. Per prepared
    # value the vector then charges absmax and scale/round work.
    transform_ticks = div_up((2 * source_terms + 3 * planes) * K, VECTOR_LANES)
    transform_ticks += div_up(source_terms * K * BF16_BYTES, WIDTH)
    inverse_ticks = div_up(2 * inverse_terms * CHANNELS, VECTOR_LANES)
    inverse_ticks += div_up(inverse_terms * CHANNELS * FP32_BYTES, WIDTH)
    rows = []
    for case in archived["evidence"]:
        spatial = next(c for c in case["configurations"] if c["case"] == "spatial-sfc46")
        first, second = spatial["calls"][1:3]
        assert first["layer"].endswith(".0.conv1.conv") and second["layer"].endswith(".0.conv2.conv")
        patches = first["modes"][0]["patches"]
        assert patches == second["modes"][0]["patches"]
        assert first["modes"][0]["words_per_bank"] == second["modes"][0]["words_per_bank"] == STRIPES
        output = first["output_scalars"]
        residual = output * BF16_BYTES
        # Paid layer barrier: materialize the normalized and modulated BF16
        # output before its convolution's source patch loop. Then read both
        # residual operands and write the resulting vector once.
        bridge = div_up(6 * output, VECTOR_LANES) + div_up(2 * residual, WIDTH)
        join = div_up(output, VECTOR_LANES) + div_up(3 * residual, WIDTH)
        for cold in (True, False):
            for mode in ("deep", "paused", "tap-paused", "striped"):
                a = layer(first, patches, mode, cold, planes, transform_ticks, inverse_ticks, residual)
                b = layer(second, patches, mode, cold, planes, transform_ticks, inverse_ticks, residual)
                finish = a["finish"] + bridge + b["finish"] + join
                print(case["resolution"], cold, mode, finish, a["minimum_arg"],
                      a["widths"], a["batches"][0]["first_k_ready"], flush=True)
                rows.append(dict(resolution=case["resolution"], cold=cold, mode=mode,
                                 finish=finish, bridge=bridge, join=join, first=a, second=b))
    return dict(prior_sha256=sha256(data).hexdigest(), source_terms=source_terms, inverse_terms=inverse_terms,
                transform_ticks=transform_ticks, inverse_ticks=inverse_ticks, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
