"""Addressed port replay of a frozen GLUMBConv stripe and halo plan."""

import argparse
from collections import Counter, deque
import gzip
from hashlib import sha256
import json
from pathlib import Path


WIDTH = 32
HEIGHT = 32
SOURCE_ROWS = 12 * WIDTH
HALO_GROUPS = 12
GROUPS = 45
CHANNEL_TILES = 9
K_GROUPS = 23
OUTPUT_PANELS = 9
BEAT = 256
PIPELINE = 1
RESULT_QUEUE = 2
STRIPES = ((0, 11), (11, 21), (21, 32))


class Calendar:
    def __init__(self, arg_banks, res_banks):
        self.banks = {"arg": tuple(set() for _ in range(arg_banks)),
                      "res": tuple(set() for _ in range(res_banks))}
        self.work = Counter()
        self.closed = {"arg": 0, "res": 0}

    def xfer(self, tier, lines, ready, kind):
        banks = self.banks[tier]
        assert ready >= self.closed[tier]
        done = ready
        for line in lines:
            busy = banks[line % len(banks)]
            earliest = ready
            while earliest in busy:
                earliest += 1
            busy.add(earliest)
            done = max(done, earliest + 1)
            self.work[kind] += 1
        return done

    def drain(self, through):
        # Drains occur only at a graph cut. There is no outstanding bank
        # operation at or after this tick, so discarded bookings cannot recur.
        for banks in self.banks.values():
            assert all(max(bank, default=-1) < through for bank in banks)
            for bank in banks:
                bank.clear()
        for tier in self.closed:
            self.closed[tier] = through


def pair(line):
    return line, line + 1


def program(cal, time, rhs, load):
    # A single declared weight-program context. DMA writes 128 bytes/tick;
    # bank writes follow each assembled 256-byte word. Programming reads the
    # context after it is ready, at one 256-byte word per tick.
    if load:
        done = time
        for beat in range(128):
            done = max(done, cal.xfer("arg", (rhs + beat,), time + 2 * (beat + 1), "rhs_write"))
        time = done
    t = time
    for beat in range(128):
        t = cal.xfer("arg", (rhs + beat,), t, "rhs_program")
    cal.drain(t)
    return t


def sweep(cal, time, rows, input_address, state_address, read, target, result_hook=None):
    """Issue one matrix vector per tick after paid reads, with two pending returns."""
    fifo = deque()
    next_issue = time
    last = time
    for row in rows:
        requested = next_issue
        if len(fifo) == RESULT_QUEUE:
            requested = max(requested, fifo.popleft())
        lhs_ready = cal.xfer("arg", (input_address(row),), requested, "matrix_lhs")
        state_ready = (cal.xfer("res", pair(state_address(row)), requested, "partial_read")
                       if read else requested)
        issue = max(lhs_ready, state_ready)
        available = issue + PIPELINE
        tier, address, name = target(row)
        done = cal.xfer(tier, pair(address), available, name)
        fifo.append(done)
        next_issue = issue + 1
        last = max(last, done)
        cal.work["issues"] += 1
        if result_hook is not None:
            horizon = result_hook(row, done)
            if horizon is not None:
                last = max(last, horizon)
    cal.drain(last)
    return last


class Halo:
    def __init__(self):
        self.slots = [None] * (2 * HALO_GROUPS + 2)
        self.live = {}
        self.peak = 0

    def reserve(self, group, y):
        key = group, y
        assert key not in self.live
        index = self.slots.index(None)
        self.slots[index] = key
        self.live[key] = index
        self.peak = max(self.peak, len(self.live))

    def address(self, group, row):
        y, x = divmod(row, WIDTH)
        index = self.live[group, y]
        assert self.slots[index] == (group, y)
        return (index * WIDTH + x) * 2

    def discard(self, group, y):
        index = self.live.pop((group, y))
        self.slots[index] = None


def source_load(cal, time, top, rows, base):
    # Overlapping original input rows keep their circular addresses.
    dma_ready = time
    end = time
    for row in rows:
        if top and row < (top + 1) * WIDTH:
            continue
        physical = base + (row % SOURCE_ROWS) * CHANNEL_TILES
        for k in range(CHANNEL_TILES):
            dma_ready += 2
            end = max(end, cal.xfer("arg", (physical + k,), dma_ready, "source_write"))
    cal.drain(end)
    return end


def simulate(mode, arg_banks, res_banks, color, receiver_factory=None):
    cal = Calendar(arg_banks, res_banks)
    keep = mode != "recompute"
    pinned_count = 18 if keep else 32
    halo = Halo()
    pinned = set()
    time, first, last_stripe = 0, None, []
    # Fixed disjoint ARG subregions, in 256B lines. RES scratch precedes
    # the partial-output region. The previous report charges both regions
    # plus ordinary staging against the same 2 MiB budgets.
    carry_lines = len(halo.slots) * WIDTH * 2 if keep else 0
    source = carry_lines + color
    gate = source + SOURCE_ROWS * CHANNEL_TILES
    rhs_base = gate + 11 * WIDTH + (114 + color) + (2 if keep else 0)
    expansion = 0
    output = SOURCE_ROWS * 2 + color
    arg_lines = rhs_base + (pinned_count + 1) * 128
    receiver = receiver_factory(cal, arg_lines, 11 * WIDTH) if receiver_factory else None
    if receiver is not None:
        time = receiver.time

    def setup(context, tick):
        allowed = context[0] == "expand" and context[1] * CHANNEL_TILES + context[2] < pinned_count
        new = context not in pinned
        if allowed:
            pinned.add(context)
        pinned_index = context[1] * CHANNEL_TILES + context[2] if allowed else pinned_count
        return program(cal, tick, rhs_base + pinned_index * 128, load=new)

    for top, bottom in STRIPES:
        low = max(0, top - 1) * WIDTH
        high = min(HEIGHT, bottom + 1) * WIDTH
        pixels = range(top * WIDTH, bottom * WIDTH)
        in_rows = range(low, high)
        prev = {top - 1, top} if top else set()
        nxt = {bottom - 1, bottom} if bottom < HEIGHT else set()
        time = source_load(cal, time, top, in_rows, source)
        ready = {}
        for pair_index in range(K_GROUPS):
            for group in range(2 * pair_index, min(2 * pair_index + 2, GROUPS)):
                retains = keep and group < HALO_GROUPS
                if retains:
                    for y in sorted(nxt - prev):
                        halo.reserve(group, y)
                compute = [row for row in in_rows if not retains or row // WIDTH not in prev]
                for k in range(CHANNEL_TILES):
                    time = setup(("expand", group, k), time)

                    def expand_target(row):
                        if mode == "direct" and retains and k == CHANNEL_TILES - 1 and row // WIDTH in nxt:
                            return "arg", halo.address(group, row), "direct_halo_write"
                        name = "expansion_return" if k == CHANNEL_TILES - 1 else "partial_write"
                        return "res", expansion + 2 * (row - low), name

                    time = sweep(cal, time, compute,
                                 lambda row: source + (row % SOURCE_ROWS) * CHANNEL_TILES + k,
                                 lambda row: expansion + 2 * (row - low), k > 0, expand_target)
                if mode == "staged" and retains:
                    for y in sorted(nxt - prev):
                        for row in range(y * WIDTH, (y + 1) * WIDTH):
                            time = cal.xfer("res", pair(expansion + 2 * (row - low)), time, "halo_copy_read")
                            time = cal.xfer("arg", pair(halo.address(group, row)), time, "halo_copy_write")
                # The common line store receives each expansion pixel once per
                # stripe. One vector-stage input position per tick is granted.
                clock = time
                for row in in_rows:
                    stored = retains and row // WIDTH in prev | nxt
                    tier = "arg" if stored else "res"
                    address = halo.address(group, row) if stored else expansion + 2 * (row - low)
                    clock = cal.xfer(tier, pair(address), clock, "halo_read" if stored else "dw_input")
                time = clock
                cal.drain(time)
                if retains:
                    for y in sorted(prev - nxt):
                        halo.discard(group, y)
            # Packing after depthwise/SiLU and exact gate multiplication.
            # Issue the declared K128 BF16 plane to the same ARG service.
            for row in pixels:
                time = cal.xfer("arg", (gate + row - pixels.start,), time, "gate_write")
            cal.drain(time)
            for panel in range(OUTPUT_PANELS):
                time = setup(("contract", panel, pair_index), time)

                def output_address(row):
                    return output + 2 * ((row - pixels.start) * OUTPUT_PANELS + panel)

                def committed(row, tick):
                    if pair_index != K_GROUPS - 1:
                        return None
                    if panel == OUTPUT_PANELS - 1:
                        ready[row] = tick
                    if receiver is not None:
                        return receiver.arrive(row - pixels.start, panel, output_address(row), tick)
                    return None

                time = sweep(cal, time, pixels, lambda row: gate + row - pixels.start,
                             output_address, pair_index > 0,
                             lambda row: ("res", output_address(row), "output_partial_write"), committed)
        # Read the first and all final vectors through the same RES bank service
        # after the final projection panel closes. No unstated downstream port.
        assert len(ready) == len(pixels)
        if receiver is None:
            for row in pixels:
                for panel in range(OUTPUT_PANELS):
                    address = output + 2 * ((row - pixels.start) * OUTPUT_PANELS + panel)
                    time = cal.xfer("res", pair(address), max(time, ready[row]), "next_reader")
                if first is None:
                    first = time
        else:
            time = receiver.drain(time, len(pixels))
            first = receiver.first
        cal.drain(time)
        last_stripe.append(time)
    assert not halo.live
    # Audit the concrete reservations, including the two-vector result queue.
    if receiver is not None:
        arg_lines += receiver.lines
    res_lines = output + 11 * WIDTH * OUTPUT_PANELS * 2 + RESULT_QUEUE * 2
    assert max(arg_lines, res_lines) * BEAT <= 2 * 1024**2
    return dict(first=first, final=time, stripe_done=last_stripe,
                peak_halo_bytes=halo.peak * WIDTH * 2 * BEAT, counters=dict(cal.work),
                arg_layout_bytes=arg_lines * BEAT, res_layout_bytes=res_lines * BEAT,
                **({} if receiver is None else receiver.metrics()))


def materialized_reference(arg_banks, res_banks, parent, receiver_factory=None, cache_bytes=None):
    # Strong context-order control: retain the archive's finite bytes,
    # grant all source and inter-stage transfers fully overlapped, and
    # issue against a free argument staging view of the cache.
    rows = range(WIDTH * HEIGHT)
    cal = Calendar(arg_banks, res_banks)
    cal_end = 0
    first = None
    rhs_lane = len(rows)
    # The cache budget excludes ordinary input/destination staging. Charge
    # epilogue state in that same ARG arena before leasing the rest to cache.
    receiver = receiver_factory(cal, rhs_lane + 128, len(rows), materialized=True) if receiver_factory else None
    if receiver is not None:
        cal_end = receiver.time
    for group in range(GROUPS):
        for k in range(CHANNEL_TILES):
            cal_end = program(cal, cal_end, rhs_lane, load=True)

            def exp_address(row):
                return 2 * row

            cal_end = sweep(cal, cal_end, rows, lambda row: row, exp_address, k > 0,
                            lambda row: ("res", exp_address(row), "expansion_return"))
    for panel in range(OUTPUT_PANELS):
        for k in range(K_GROUPS):
            cal_end = program(cal, cal_end, rhs_lane, load=True)

            def returned(row, tick):
                nonlocal first
                if row == 0 and k == K_GROUPS - 1 and panel == OUTPUT_PANELS - 1:
                    first = tick
                if receiver is not None and k == K_GROUPS - 1:
                    return receiver.arrive(row, panel, 2 * row, tick)
                return None

            cal_end = sweep(cal, cal_end, rows, lambda row: row, lambda row: 2 * row, k > 0,
                            lambda row: ("res", 2 * row, "output_partial_write"), returned)
    if receiver is not None:
        cal_end = receiver.drain(cal_end, len(rows))
        first = receiver.first
    assert cal.work["issues"] == parent["materialized"]["vectors"]
    rhs_beats = cal.work["rhs_write"]
    raw_other = (parent["materialized"]["general"] - rhs_beats * BEAT
                 if cache_bytes is None else cache_bytes)
    assert raw_other >= 0
    # The envelope grants overlap of the named intermediate-cache DMA bytes.
    # The optional receiver charges its own reads, writes, and arithmetic.
    dma_ticks = (raw_other + rhs_beats * BEAT + 127) // 128
    return dict(first_at_last_panel=first, core=cal_end,
                optimistic=max(cal_end, dma_ticks),
                with_serial_cache_transfers=cal_end + (raw_other + 127) // 128,
                counters=dict(cal.work), **({} if receiver is None else receiver.metrics()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arg-banks", type=int, required=True, choices=(1, 2))
    parser.add_argument("--res-banks", type=int, required=True, choices=(1, 2))
    args = parser.parse_args()
    parent = json.loads(gzip.decompress(args.parent.read_bytes()))["cases"][0]
    assert parent["best"]["any_retained"]["general"]["placement"] == [HALO_GROUPS, 0]
    assert parent["best"]["recomputed"]["general"]["pinned"] == 32
    assert parent["best"]["any_retained"]["general"]["pinned"] == 18
    assert [tuple(x) for x in parent["best"]["any_retained"]["general"]["batches"][0]["stripes"]] == list(STRIPES)
    assert [tuple(x) for x in parent["best"]["recomputed"]["general"]["batches"][0]["stripes"]] == list(STRIPES)
    cases = {}
    for mode in ("recompute", "staged", "direct"):
        cases[mode] = [simulate(mode, args.arg_banks, args.res_banks, color) for color in (0, 1)]
        for row in cases[mode]:
            c = row["counters"]
            template = parent["best"]["recomputed" if mode == "recompute" else "any_retained"]["general"]
            assert c["issues"] == template["vectors"]
            assert c["rhs_write"] * BEAT + c["source_write"] * BEAT == template["general"]
            assert c["next_reader"] == WIDTH * HEIGHT * OUTPUT_PANELS * 2
            assert c.get("halo_read", 0) * BEAT == template["arg_halo_read_bytes"]
            if mode != "recompute":
                writes = c["direct_halo_write" if mode == "direct" else "halo_copy_write"]
                assert writes * BEAT == template["arg_halo_write_bytes"]
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(args.parent.read_bytes()).hexdigest(),
                                          arg_banks=args.arg_banks, res_banks=args.res_banks, cases=cases,
                                          materialized=materialized_reference(args.arg_banks, args.res_banks,
                                                                                parent)), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
