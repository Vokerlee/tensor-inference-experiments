"""Price packet-format readiness before a common spatial-normalization fence."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import struct

from residual_k_service_calendar import PRIORITIES
from sdxl_groupnorm_cohort import CohortCalendar, gather, joined_batches, load_shortcut, tail
from sdxl_groupnorm_prefix_calendar import DEPENDENCY, SOURCE_CHANNELS, reference_control
from sdxl_groupnorm_stream import BANKS, CHANNELS, PanelPreparation, STRIDE_WORDS, WORD
from sdxl_shortcut_layer_calendar import (
    ARGUMENT_CAPACITY, CHUNK, HALO, PACKED_WORD, PARTIAL_WORD, RESULT_CAPACITY, SIDE, Projection, configure,
)
from sdxl_shortcut_retention_frontier import PANEL, TILE, WEIGHT_BLOCK


FORMATS = ("bf16", "fp8", "padded_fp8", "one_bf16", "bf16_prefix")
EMISSIONS = (128, 512, TILE)
PRICES = ((2, 64), (2, 0), (0, 0))
OUTPUT_PANEL_COUNT = 2


@dataclass(frozen=True)
class Packet:
    start: int
    count: int
    kind: str

    @property
    def end(self):
        return self.start + self.count


def packetize(kind, ready, total):
    packets = []

    def add(begin, end, size, mode):
        packets.extend(Packet(start, min(size, end - start), mode) for start in range(begin, end, size))

    if kind == "bf16":
        add(0, total, 1, "bf16")
    elif kind == "fp8":
        add(0, total, 2, "fp8")
    elif kind == "padded_fp8":
        add(0, ready, 2, "fp8")
        add(ready, total, 2, "fp8")
    else:
        boundary = 1 if kind == "one_bf16" else ready
        add(0, boundary, 1, "bf16")
        add(boundary, total, 2, "fp8")
    assert [i for p in packets for i in range(p.start, p.end)] == list(range(total))
    return packets


def phase(contract, packet):
    return {p for block in contract["panels"][packet.start:packet.end] for p in block["producer_panels"]}


@lru_cache(maxsize=None)
def reads(order, packet, first_row, rows):
    terms = []
    for i in range(packet.start * PANEL, packet.end * PANEL):
        if order == "channel_first":
            channel, tap = divmod(i, 9)
        else:
            tap, channel = divmod(i, 256)
        terms.append((channel // CHANNELS, *divmod(tap, 3)))
    support = tuple(set(terms))
    previous = set()
    line_count, ticks, peak = 0, 0, 0
    for pixel in range(first_row, first_row + rows):
        y, x = divmod(pixel, SIDE)
        needed = {group * STRIDE_WORDS + (y + dy) * HALO + x + dx for group, dy, dx in support}
        added = needed - previous
        line_count += len(added)
        ticks += max(Counter(word % BANKS for word in added).values(), default=0)
        peak = max(peak, len(needed))
        previous = needed
    return ticks, line_count, peak


def contract_packets(cal, array, order, packets, rows, available, ready, *, first_row=0,
                     resume=None, open_result=False, parts=None, prepare=None, pack_ticks=2):
    if not packets:
        raise ValueError("the requested reduction has no physical packets")

    def gather_cost(block, batch, size):
        ticks, words, peak = reads(order, packets[block], first_row + batch * CHUNK, size)
        cal.bytes["bank_gather"] += words * WORD
        assert peak * WORD <= 2 * 18 * WORD
        return ticks

    def pack(block, _index, size, staged):
        packet = packets[block]
        if packet.kind == "bf16" or not pack_ticks:
            return staged
        # The gather sees original BF16 operands. A vector path packs each
        # declared physical K256 input at 128 lane conversions per tick.
        # Padded positions are created locally and still occupy LHS/RHS lanes.
        return cal.add("vector", size * PACKED_WORD, "fp8_pack", staged, ticks=pack_ticks * size)

    return array.contract(sum(p.count for p in packets) * PANEL, PANEL, rows, available,
                          block_ready=ready, resume=resume, open_result=open_result, prepare_after=prepare,
                          lhs_extra=gather_cost, lhs_transform=pack, input_start=first_row,
                          completed_parts=parts, tile_formats=tuple(p.kind for p in packets))


def replay(contract, dma, kind, emit, early, *, prepare, early_shortcut, switch_ticks, pack_ticks,
           calendar_type=CohortCalendar):
    eligible = contract["issuable_prefix_by_producer_panels"][0]
    packets = packetize(kind, eligible, len(contract["panels"]))
    prefix = sum(p.end <= eligible for p in packets)
    assert all(phase(contract, p) == {0} for p in packets[:prefix])
    if prefix < len(packets):
        # The first waiter may be followed by usable packets in spatial-outer
        # order. They cannot jump it inside this FP32 state.
        assert 1 in phase(contract, packets[prefix])
    if early and not prefix:
        return None
    assert TILE % emit == 0 and 0 <= early <= emit and early % CHUNK == 0
    cal = configure(dma, reader=0, calendar_type=calendar_type)
    array = Projection(cal, reader=0, mode_switch_ticks=switch_ticks)
    load_panel = PanelPreparation(cal, "fused", banked=True)
    stats0 = cal.add("vector", 0, "first_stats", ticks=0)
    low = load_panel(None, stats0, "conv2_first", late=False) if prepare else None
    producer_free = result_free = early_state = None
    shortcut0 = []
    stats_tasks, writes = [], []
    for i in range(2):
        if i == 1 and early_shortcut:
            raw = load_shortcut(cal, emit, producer_free, "early_shortcut")
            producer_free = array.contract(SOURCE_CHANNELS, 2 * PANEL, emit, raw,
                                           shortcut=True, lhs_extra=gather(cal, shortcut=True),
                                           completed_parts=shortcut0)
        if i == 1 and early:
            assert low is not None
            early_state = contract_packets(cal, array, contract["order"], packets[:prefix],
                                           early, low, (low,) * prefix, open_result=True, pack_ticks=pack_ticks)
            early_state = cal.add("vector", 0, "early_prefix_end", early_state, ticks=0)
        producer_free, stats, backed = tail(cal, array, producer_free, result_free, f"tail{i}")
        stats_tasks.append(stats)
        writes.append(backed)
        result_free = cal.join(stats, backed)
    stats1 = cal.add("vector", 0, "second_stats", *stats_tasks, ticks=16)
    if low is None:
        low = load_panel(producer_free, stats1, "conv2_first", late=False)
    high = load_panel(cal.join(producer_free, *writes), stats1, "conv2_second", late=True)
    ready = tuple(cal.join(*(low if p == 0 else high for p in phase(contract, b))) for b in packets)
    gate = cal.join(stats1, producer_free)
    raw = load_shortcut(cal, TILE - (emit if early_shortcut else 0), producer_free, "raw_shortcut")
    previous = None
    for origin in range(0, TILE, emit):
        shortcut, main = [], []
        root = cal.join(gate, previous)
        if origin == 0 and early:
            used = prefix
            if early < emit:
                catchup = contract_packets(cal, array, contract["order"], packets[:prefix], emit - early,
                                           root, ready[:prefix], first_row=early, open_result=True,
                                           pack_ticks=pack_ticks)
                resumed = (early_state,) * (early // CHUNK) + (catchup,) * ((emit - early) // CHUNK)
            else:
                resumed = early_state
        else:
            used, resumed = 0, None
        staged = cal.join(producer_free, previous)
        contract_packets(cal, array, contract["order"], packets[used:], emit, root, ready[used:],
                         first_row=origin, resume=resumed, parts=main, prepare=staged, pack_ticks=pack_ticks)
        contract_packets(cal, array, contract["order"], packets, emit, root, ready, first_row=origin,
                         parts=main, prepare=staged, pack_ticks=pack_ticks)
        if early_shortcut and origin == 0:
            shortcut = shortcut0
        else:
            array.contract(SOURCE_CHANNELS, 2 * PANEL, emit, cal.join(root, raw), shortcut=True,
                           lhs_extra=gather(cal, first_row=origin, shortcut=True), completed_parts=shortcut)
        previous = joined_batches(cal, main, shortcut, emit, previous=previous)

    reserve = early * PARTIAL_WORD
    producer_peak = (TILE * (PACKED_WORD + PARTIAL_WORD) + 2 * CHUNK * PARTIAL_WORD
                     + reserve + (emit * 2 * PACKED_WORD if early_shortcut else 0))
    result_peak = max(producer_peak, emit * (4 * PACKED_WORD + PARTIAL_WORD) + 2 * CHUNK * PARTIAL_WORD)
    # Both plans receive the same addressed source buffers. Extra rolling
    # state and a two-line FP8 input scratch are named separately.
    halo = HALO * HALO * 2
    arg_peak = (max(2 * halo * PANEL + halo * SOURCE_CHANNELS + SIDE * SOURCE_CHANNELS * 2,
                    2 * halo * PANEL + TILE * SOURCE_CHANNELS * 2) + 2 * CHUNK * PACKED_WORD
                + 2 * WEIGHT_BLOCK + PanelPreparation.extra_argument_bytes + 36 * WORD + 2 * PACKED_WORD)
    if result_peak > RESULT_CAPACITY or arg_peak > ARGUMENT_CAPACITY:
        return None
    assert cal.bytes["main_issue"] == (2 * (9 * SOURCE_CHANNELS // PANEL) +
                                       OUTPUT_PANEL_COUNT * len(packets)) * TILE * PACKED_WORD
    assert cal.bytes["shortcut_issue"] == SOURCE_CHANNELS // PANEL * OUTPUT_PANEL_COUNT * TILE * PACKED_WORD
    counts = dict(cal.bytes)
    results = [cal.simulate(p) for p in PRIORITIES]
    for r in results:
        if early:
            assert r["events"]["early_prefix_end"] <= r["events"]["second_stats"]
    return dict(order=contract["order"], format=kind, emit=emit, early=early, prefix=prefix,
                prepare=prepare, early_shortcut=early_shortcut,
                packets=len(packets), padded=sum(p.count == 1 and p.kind == "fp8" for p in packets),
                arg_peak=arg_peak, result_peak=result_peak, checkpoint=reserve,
                switches=sum(name == "format_switch" for _, _, name, _ in cal.tasks),
                bytes=counts, calendars=results)


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def e4m3_value(code):
    sign = -1 if code & 128 else 1
    exponent = (code >> 3) & 15
    fraction = code & 7
    if not exponent:
        return sign * fraction * 2.0**-9
    return sign * (1 + fraction / 8) * 2.0**(exponent - 7)


def numerical_control():
    controls = 0
    alphabet = (-8.0, -4.0, -2.0, -0.5, 0.0, 0.5, 1.0, 2.0, 8.0)
    encodings = {e4m3_value(code): code for code in range(255) if code not in (127, 128)}
    for seed in range(12):
        lhs = [alphabet[(i * 3 + seed + i // 128) % len(alphabet)] for i in range(18 * PANEL)]
        rhs = [alphabet[(i * 7 + seed * 5 + i // 256) % len(alphabet)] for i in range(len(lhs))]

        def run(packets):
            state = 0.0
            for packet in packets:
                for i in range(packet.start * PANEL, packet.end * PANEL):
                    a, b = lhs[i], rhs[i]
                    if packet.kind == "fp8":
                        a, b = e4m3_value(encodings[a]), e4m3_value(encodings[b])
                    state = fp32(state + a * b)
            return struct.pack("<f", state)

        for available in (1, 9):
            old = run(packetize("bf16", available, 18))
            assert all(run(packetize(kind, available, 18)) == old for kind in FORMATS)
            controls += len(FORMATS)
    # All products below come from exactly shared operands. The same
    # FP32 stream differs from summing two half-tiles independently.
    def accumulate(values, state=0.0):
        for value in values:
            state = fp32(state + value)
        return state
    left = [256.0 * 256.0] * PANEL
    right = [0.5 * 1.0, -256.0 * 256.0] + [0.0] * (PANEL - 2)
    assert all(v in encodings for v in (256.0, -256.0, 0.5, 1.0, 0.0))
    continuous = accumulate(left + right)
    grouped = fp32(accumulate(left) + accumulate(right))
    assert continuous != grouped
    return dict(compared=controls, exact_operands=len(alphabet), continuous=continuous, regrouped=grouped)


def compare(rows):
    flat = []
    for row in rows:
        meta = {k: v for k, v in row.items() if k != "calendars"}
        for calendar in row["calendars"]:
            flat.append(dict(**meta, policy=calendar["policy"], first=calendar["first_full_row"],
                             finish=calendar["finish"], fence=calendar["events"]["second_stats"]))
    uniform = [r for r in flat if r["format"] in ("bf16", "fp8")]
    alternative = [r for r in flat if r["format"] not in ("bf16", "fp8")]
    result = {}
    for objective, other in (("first", "finish"), ("finish", "first")):
        baseline = min((r for r in uniform if not r["early"]), key=lambda r: (r[objective], r[other]))
        def eligible(row):
            return row["fence"] <= baseline["fence"] and row["first"] <= baseline["first"]
        def pick(rows):
            return min((r for r in rows if eligible(r)), key=lambda r: (r[objective], r[other]),
                       default=None)
        result[objective] = dict(wait=baseline, uniform=pick(uniform), alternative=pick(alternative))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", required=True, type=int, choices=(32, 128))
    parser.add_argument("--order", required=True, choices=("channel_first", "spatial_first"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = DEPENDENCY.read_bytes()
    cut, = (r for r in json.loads(prior)["cases"] if r["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == args.order)
    scenarios = []
    for pack_ticks, switch_ticks in PRICES:
        rows = []
        for kind in FORMATS:
            for emit in EMISSIONS:
                for early_shortcut in (False, True):
                    for prepare in (False, True):
                        result = replay(contract, args.dma, kind, emit, 0, prepare=prepare,
                                        early_shortcut=early_shortcut, switch_ticks=switch_ticks,
                                        pack_ticks=pack_ticks)
                        if result:
                            rows.append(result)
                    for early in ({emit, 512} if emit == TILE else (emit,)):
                        result = replay(contract, args.dma, kind, emit, early, prepare=True,
                                        early_shortcut=early_shortcut, switch_ticks=switch_ticks,
                                        pack_ticks=pack_ticks)
                        if result:
                            rows.append(result)
        scenarios.append(dict(pack_ticks=pack_ticks, switch_ticks=switch_ticks, records=rows,
                              comparison=compare(rows)))
    args.output.write_text(json.dumps(dict(dma=args.dma, order=args.order, scenarios=scenarios,
                                          finite=numerical_control(), reference_control=reference_control(),
                                          dependency_sha256=sha256(prior).hexdigest()),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
