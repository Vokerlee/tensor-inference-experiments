"""Pay the early FC2 schedule when exact gradient packets retire two rows at a time."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from gradient_reversible_retention import (
    ALIGNMENT, ARENA, LANE_RATE, PANEL, PORT, RAW_BYTES, ROOT, ROWS,
    align, exact_source, independent_source, make_slab, packets, ticks,
)
from residual_k_service_calendar import Calendar, PRIORITIES


PARENT = ROOT / "reports/statistics/2026-12-20-gradient-reversible-retention/result.json"
ROWS_PER_PACKET = 2
SLAB_ROWS = 8
RHS_BYTES = 32 * 1024
RESULT_RATE = 256
ARGUMENT_RATE = 256
PARTIAL_WORD = PANEL * 4
BACKING_RATES = (4, 8, 16, 32)


def prepare(source, *, slab_rows=SLAB_ROWS, line_bytes=ALIGNMENT, across_panels=False,
            raw_packets=()):
    assert ROWS % slab_rows == slab_rows % ROWS_PER_PACKET == 0
    raw = packets(source, ROWS_PER_PACKET, PANEL)
    by_slab = defaultdict(list)
    for packet in sorted(raw, key=lambda item: (item.panels[0], item.start)):
        identity = packet.panels[0], packet.start
        key = (0, 0) if across_panels else (identity[0], identity[1] // slab_rows)
        by_slab[key].append(packet)
    lengths = {}
    transferred = {}
    final = {}
    for key, items in by_slab.items():
        total, sizes, _ = make_slab(items, line_bytes, raw_packets=raw_packets)
        offset = 0
        for i, (packet, size) in enumerate(zip(items, sizes, strict=True)):
            end = offset + size + 2
            completed = end // line_bytes * line_bytes if i + 1 < len(items) else total
            identity = packet.panels[0], packet.start
            lengths[identity] = size
            transferred[identity] = completed - offset // line_bytes * line_bytes
            offset = end
        final[key] = total
        assert sum(transferred[p.panels[0], p.start] for p in items) == total
    return raw, by_slab, lengths, transferred, final


def slab_records(slabs, lengths, line_bytes):
    frame = {}
    for key, items in slabs.items():
        offset = 0
        for index, packet in enumerate(items):
            identity = packet.panels[0], packet.start
            end = offset + lengths[identity] + 2
            frame[identity] = (key, align(end, line_bytes) - align(offset, line_bytes),
                               index == len(items) - 1, offset % line_bytes + end - offset)
            offset = end
    return frame


def backing_layout(order, slots, placement, capacity=ARENA, max_resident=None):
    count = len(order)
    limit = count if max_resident is None else max_resident
    for retained in range(min(count, limit, capacity // RAW_BYTES), -1, -1):
        spills = count - retained
        if placement == "prefix":
            selected = range(spills)
        elif placement == "suffix":
            selected = range(retained, count)
        else:
            selected = ((i * count) // spills for i in range(spills))
        spilled = {order[i] for i in selected}
        before = 0
        peak = 0
        for index, identity in enumerate(order):
            peak = max(peak, (before + min(slots, count - index)) * RAW_BYTES)
            before += identity not in spilled
        if peak <= capacity:
            return dict(peak=peak, settled=retained * RAW_BYTES, spill_count=spills,
                        spilled=spilled, descriptor=0)
    raise ValueError("the activation arena cannot even hold the ingress slots")


def storage(order, lengths, committed, final, packed, slots, placement, *,
            frames, line_bytes=ALIGNMENT, ordered_lines=False, directory=True, retention_capacity=ARENA,
            packed_spills=(), max_resident=None):
    if not packed:
        return backing_layout(order, slots, placement, retention_capacity, max_resident)
    descriptor = align(4 * len(final), line_bytes) if directory else 0
    directory_scratch = descriptor if ordered_lines else 0
    closed = 0
    peak = descriptor
    active = {}
    tails = 0
    for pane, row in order:
        key, _, last, _ = frames[pane, row]
        prior = active.get(key, 0)
        # One raw packet, one reserved tail per open slab and the physical
        # transactions just appended coexist until this packet retires.
        activated = prior == 0
        tails += int(activated)
        appending = committed[pane, row]
        peak = max(peak, descriptor + directory_scratch + closed + tails * line_bytes
                   + slots * RAW_BYTES + appending)
        if key not in packed_spills:
            closed += appending
        size = prior + lengths[pane, row] + 2
        if last:
            assert final[key] == align(size, line_bytes)
            active.pop(key, None)
            tails -= 1
        else:
            active[key] = size
    assert not active and tails == 0 and closed == sum(size for key, size in final.items() if key not in packed_spills)
    settled = descriptor + closed
    read_ahead = line_bytes if ordered_lines else 0
    return dict(peak=max(peak, settled + 2 * RAW_BYTES + read_ahead,
                         settled + directory_scratch), settled=settled, spill_count=0,
                spilled=set(), descriptor=descriptor)


def make_calendar(source, prepared, traversal, backing_rate, packed, slots, placement, *,
                  result_rate=RESULT_RATE, spill_port="dma", calendar_type=Calendar,
                  line_bytes=ALIGNMENT, ordered_lines=False, control_ticks=0, directory=True,
                  carry_byte=False, early_reuse=None, owner_before_capture=False, rhs_chunk=None,
                  lhs_slots=None, handoff="issued", policies=PRIORITIES,
                  second_gradient=None, second_gradient_order=None, retention_capacity=ARENA,
                  packed_spills=(), max_resident=None):
    assert handoff in ("issued", "captured", "relayed-issued", "relayed", "fanned", "fanned-pipeline")
    assert lhs_slots is None or lhs_slots > 0 and not early_reuse
    assert handoff == "issued" or lhs_slots is not None
    raw, slabs, lengths, committed, final = prepared
    assert early_reuse in (None, "whole", "halves")
    assert not early_reuse or packed and ordered_lines and not directory
    assert not owner_before_capture or early_reuse
    assert rhs_chunk is None or rhs_chunk > 0 and RHS_BYTES % rhs_chunk == 0
    identities = [(packet.panels[0], packet.start) for packet in raw]
    order = sorted(identities) if traversal == "K-major" else identities
    assert set(order) == set(lengths) and len(order) == len(lengths)
    assert directory or ordered_lines and len(slabs) == 1 and traversal == "K-major"
    assert not carry_byte or ordered_lines and not directory and line_bytes == RAW_BYTES
    frames = slab_records(slabs, lengths, line_bytes)
    layout = storage(order, lengths, committed, final, packed, slots, placement,
                     frames=frames, line_bytes=line_bytes, ordered_lines=ordered_lines, directory=directory,
                     retention_capacity=retention_capacity, packed_spills=packed_spills, max_resident=max_resident)
    spilled = layout.pop("spilled")
    cal = calendar_type(backing_rate, result_rate, ARGUMENT_RATE)
    cal.rates["local"] = PORT
    cal.rates["argument"] = ARGUMENT_RATE
    def stage_rhs(name, *dependencies):
        if rhs_chunk is None:
            return cal.add("argument", RHS_BYTES, name, *dependencies)
        staged = None
        for _ in range(0, RHS_BYTES, rhs_chunk):
            staged = cal.add("argument", rhs_chunk, name, *dependencies, staged,
                             ticks=ticks(rhs_chunk, ARGUMENT_RATE) + 1)
        return staged

    prog = release = after_rhs = None
    fc2_state = {}
    landed = {}
    forward_slabs = {}
    stats_ready = cal.add("vector", 0, "grn_root_available", ticks=0)
    descriptors = None
    if not ordered_lines:
        descriptors = cal.add("local", layout["descriptor"], "directory_write", stats_ready)
    prior_pane = None
    last_panel = len(source[0]) // PANEL - 1
    retired_prefix = []
    previous_landing = capture_free = latch_free = None
    copied = []
    lhs_release = []
    half = RAW_BYTES // 2
    for i, (pane, row) in enumerate(order):
        frontier = retired_prefix[i - slots] if i >= slots else None
        if early_reuse:
            ownership = copied[i - slots] if i >= slots else (None, None)
            if early_reuse == "whole":
                ownership = (cal.join(*ownership),) * 2
            left = cal.add("local", half, "raw_land_first", ownership[0], stats_ready, previous_landing)
            raw_ready = cal.add("local", half, "raw_land_second", ownership[1], left)
        else:
            raw_ready = cal.add("local", RAW_BYTES, "raw_landing", frontier, stats_ready, previous_landing)
        previous_landing = raw_ready
        normalized = cal.add("vector", 0, "grn_epilogue", raw_ready, ticks=2 * ticks(PANEL * ROWS_PER_PACKET, LANE_RATE))
        reuse_argument = lhs_release[i - lhs_slots] if lhs_slots is not None and i >= lhs_slots else None
        fanned = handoff.startswith("fanned") and (packed or (pane, row) in spilled)
        pipeline = handoff == "fanned-pipeline"
        free = latch_free if pipeline else capture_free
        argument = cal.add("argument", RAW_BYTES, "fc2_argument", normalized, reuse_argument,
                           free if fanned else None)
        if pane != prior_pane:
            # The weights are already in operand SRAM. The array still has
            # to load its physical tile. Row-major revisits every K block.
            rhs = stage_rhs("fc2_rhs_stage", after_rhs, stats_ready)
            prog = cal.add("matrix", RHS_BYTES, "fc2_program", rhs, prog)
            after_rhs = prog
        partial = fc2_state.get(row)
        if pane and traversal == "K-major":
            partial = cal.add("result", ROWS_PER_PACKET * PARTIAL_WORD, "partial_read", partial)
        prog = cal.add("matrix", RAW_BYTES, "fc2_issue", prog, argument, partial, ticks=ROWS_PER_PACKET)
        last_k = pane == last_panel
        if last_k or traversal == "K-major":
            kind = "fc2_result" if last_k else "partial_write"
            partial = cal.add("result", ROWS_PER_PACKET * PARTIAL_WORD, kind, prog)
        else:
            # Two FP32 rows stay in the local array context across K
            # reprogramming. This is the optimistic row-major control.
            partial = prog
        fc2_state[row] = partial
        previous_retirement = retired_prefix[-1] if retired_prefix else None
        earlier_commit = previous_retirement if lhs_slots is not None else None
        source_reader = prog if handoff in ("issued", "relayed-issued") else argument
        argument_reader = None
        relay = None
        if handoff.startswith("relayed") and (packed or (pane, row) in spilled):
            argument_reader = cal.add("argument", RAW_BYTES, "retention_capture_read",
                                      argument, source_reader, capture_free, earlier_commit)
            relay = cal.add("argument", RAW_BYTES, "retention_capture_store", argument_reader)
        elif fanned:
            # Tap the existing argument write stream into one live latch.
            # The normal retention destination still needs a serial write.
            relay = cal.add("argument", RAW_BYTES, "retention_capture_store", argument, earlier_commit,
                            capture_free if pipeline else None)
            if pipeline:
                latch_free = cal.add("vector", 0, "retention_latch_release", relay, ticks=0)
        if packed:
            size = lengths[pane, row]
            key, _, _, live_assembly = frames[pane, row]
            owner = None
            if ordered_lines:
                owner = release if traversal == "K-major" else forward_slabs.get(key)
            if early_reuse:
                first = cal.add("local", half, "capture_first", prog, capture_free,
                                owner if owner_before_capture else None)
                copied0 = cal.add("argument", half, "copy_first", first)
                second = cal.add("local", half, "capture_second", first)
                copied1 = cal.add("argument", half, "copy_second", second)
                copied.append((copied0, copied1))
                reread = cal.add("argument", RAW_BYTES, "encoder_stage_read", copied0, copied1)
            else:
                reread = (relay if relay is not None else
                          cal.add("local", RAW_BYTES, "retention_encoder_read", source_reader, earlier_commit))
            encode_passes = 2 if size < RAW_BYTES else 1
            handled = cal.add("vector", 0, "encode_or_raw", reread, owner,
                              ticks=encode_passes * ticks(PANEL * ROWS_PER_PACKET, LANE_RATE)
                              + control_ticks)
            capture_free = handled
            port = "dma" if key in packed_spills else "local"
            release = cal.add(port, committed[pane, row], "slab_append", handled, descriptors)
            if carry_byte and live_assembly > 2 * line_bytes:
                assert live_assembly == 2 * line_bytes + 1
                release = cal.add("vector", 0, "tail_carry_byte", release, ticks=1)
            forward_slabs[key] = release
        elif (pane, row) in spilled:
            local = (relay if relay is not None else
                     cal.add("local", RAW_BYTES, "raw_spill_read", source_reader, earlier_commit))
            release = cal.add(spill_port, RAW_BYTES, "raw_spill", local)
        else:
            release = source_reader
        if relay is not None:
            capture_free = (cal.add("vector", 0, "retention_fanout_release", release, ticks=0)
                            if fanned else release)
        if lhs_slots is not None:
            lhs_release.append(cal.add("vector", 0, "fc2_argument_release", prog, argument_reader, ticks=0))
        retired_prefix.append(cal.join(previous_retirement, release))
        landed[pane, row] = release
        prior_pane = pane

    # A possible future gradient is not available before the exact
    # forward cut. The horizon between phases is excluded for all paths.
    late_ready = cal.join(retired_prefix[-1], *fc2_state.values())
    cal.gradient_fence = late_ready
    if packed and ordered_lines:
        late_ready = cal.add("local", layout["descriptor"], "directory_write", late_ready)
    index_ready = cal.add("local", layout["descriptor"], "directory_read", late_ready)
    gradient_weights = stage_rhs("gradient_rhs_stage", index_ready)
    if second_gradient is not None and second_gradient_order == "input_first":
        prog = second_gradient(cal, gradient_weights, prog)
    prog = cal.add("matrix", RHS_BYTES, "gradient_program", gradient_weights, prog)
    stage_free = decode_free = None
    for pane in range(last_panel + 1):
        staged = []
        if packed:
            # Each physical line is fetched once. A suffix already fetched
            # stays in read-ahead scratch even when the consumer changes K.
            for row in range(0, ROWS, ROWS_PER_PACKET):
                key, physical, _, _ = frames[pane, row]
                size = lengths[pane, row]
                port = "dma" if key in packed_spills else "local"
                ready = cal.add(port, physical, "slab_read", stage_free, index_ready,
                                forward_slabs[key], decode_free)
                if size < RAW_BYTES:
                    ready = cal.add("vector", 0, "decode_packet", ready,
                                    ticks=ticks(PANEL * ROWS_PER_PACKET, LANE_RATE) + control_ticks)
                elif control_ticks:
                    ready = cal.add("vector", 0, "decode_raw_header", ready, ticks=control_ticks)
                decode_free = cal.add("argument", RAW_BYTES, "gradient_operand_stage", ready)
                staged.append(decode_free)
        else:
            for row in range(0, ROWS, ROWS_PER_PACKET):
                key = pane, row
                resource = spill_port if key in spilled else "local"
                resident = cal.add(resource, RAW_BYTES, "raw_gradient_operand",
                                   landed[key], stage_free, late_ready)
                staged.append(cal.add("argument", RAW_BYTES, "gradient_operand_stage", resident))
        padding = cal.add("argument", (PANEL - ROWS) * PANEL * 2, "gradient_padding", stage_free)
        prog = cal.add("matrix", RHS_BYTES, "gradient_issue", prog, padding, *staged, ticks=PANEL)
        returned = cal.add("result", PANEL * PARTIAL_WORD, "gradient_return", prog)
        stage_free = prog
        cal.add("vector", 0, "row_ready", returned, ticks=0)
        if second_gradient is not None and second_gradient_order == "first_weight_then_input" and pane == 0:
            previous = second_gradient(cal, gradient_weights, prog)
            prog = cal.add("matrix", RHS_BYTES, "gradient_reprogram", gradient_weights, previous)

    if second_gradient is not None and second_gradient_order == "weight_first":
        second_gradient(cal, gradient_weights, prog)

    scores = [cal.simulate(p) for p in policies]
    best = min(scores, key=lambda score: (score["finish"], score["policy"]), default={})
    expected = len(source[0]) // PANEL
    assert cal.bytes["fc2_issue"] == expected * ROWS * PANEL * 2
    assert cal.bytes["fc2_program"] == RHS_BYTES * (expected if traversal == "K-major" else len(order))
    if traversal == "K-major":
        assert cal.bytes["partial_read"] == (expected - 1) * ROWS * PARTIAL_WORD
        assert cal.bytes["partial_write"] == cal.bytes["partial_read"]
    capture_bytes = RAW_BYTES if early_reuse else 0
    lhs_bytes = RAW_BYTES * (lhs_slots or 1)
    if handoff.startswith("relayed"):
        lhs_bytes += RAW_BYTES
    if handoff.startswith("fanned"):
        lhs_bytes += 2 * RAW_BYTES
    assert RHS_BYTES * (expected + 1) + RHS_BYTES + lhs_bytes + capture_bytes <= 2 * 1024**2
    assert ROWS * PARTIAL_WORD + expected * PANEL * PARTIAL_WORD <= 2 * 1024**2
    extra = dict(early_reuse=early_reuse, capture_bytes=capture_bytes) if early_reuse else {}
    return dict(traversal=traversal, packed=packed, backing_rate=backing_rate,
                slots=slots, placement=placement, **layout,
                bytes=dict(cal.bytes), **extra, **best)


def compare(source):
    prepared = prepare(source)
    return [
        make_calendar(source, prepared, traversal, rate, packed, slots, placement)
        for traversal in ("K-major", "row-major")
        for rate in BACKING_RATES
        for slots in (1, 2)
        for packed, placement in ((True, "slab"), (False, "prefix"),
                                  (False, "suffix"), (False, "interleaved"))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = PARENT.read_bytes()
    offsets = [c["offset"] for c in json.loads(prior)["results"]]
    inputs, capture = exact_source(offsets)
    other, independent = independent_source()
    cohorts = [dict(offset=offset, cases=compare(source))
               for offset, source in zip(offsets, inputs, strict=True)]
    output = dict(status="complete", capture=capture, independent=independent, arena=ARENA,
                  parent_sha256=sha256(prior).hexdigest(), cohorts=cohorts, transfer=compare(other))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for item in [*cohorts, dict(offset="transfer", cases=output["transfer"])]:
        best = [
            min((r for r in item["cases"] if r["packed"] == packed and r["backing_rate"] == rate
                 and r["peak"] <= ARENA), key=lambda r: (r["finish"], r["peak"]))
            for rate in BACKING_RATES for packed in (True, False)
        ]
        print(item["offset"], [(r["packed"], r["backing_rate"], r["slots"], r["placement"], r["peak"], r["finish"])
                               for r in best])


if __name__ == "__main__":
    main()
