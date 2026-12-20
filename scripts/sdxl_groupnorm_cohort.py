"""Price row-selective Conv2 prefixes against matched post-fence row release."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

from residual_k_service_calendar import PRIORITIES
from sdxl_groupnorm_prefix_calendar import DEPENDENCY, SOURCE_CHANNELS, reference_control
from sdxl_groupnorm_stream import PanelPreparation, StreamCalendar, WORD, bank_window
from sdxl_shortcut_layer_calendar import (
    ARGUMENT_CAPACITY, CHUNK, HALO, PACKED_WORD, PARTIAL_WORD, RESULT_CAPACITY, SIDE,
    Projection, configure, layout, steps,
)
from sdxl_shortcut_retention_frontier import MIB, PANEL, TILE, WEIGHT_BLOCK


PLAN_ROWS = (128, 256, 512, TILE)
PREFIX_ROWS = (128, 256, 512, TILE)
TAILS = 2


class CohortCalendar(StreamCalendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for i, (_, _, name, _) in enumerate(self.tasks):
            if name in ("early_prefix_end", "resume_start"):
                self.markers[name] = finished[i]


def gather(cal, *, first_k=0, first_row=0, shortcut=False):
    assert first_row % CHUNK == 0

    def cost(block, batch, rows):
        if shortcut:
            work, traffic = rows, rows * 8
        else:
            work, traffic, _ = bank_window(first_k + block, first_row // CHUNK + batch, rows)
        cal.bytes["bank_gather"] += traffic * WORD
        return work
    return cost


def tail(cal, array, incoming_free, result_free, tag):
    staged = layout(cal, SOURCE_CHANNELS, True, incoming_free, tag)
    source = cal.add("vector", HALO * HALO * SOURCE_CHANNELS * 2, tag + "_gn_silu", staged,
                     ticks=HALO * HALO * SOURCE_CHANNELS * 3 // 128)
    producer = array.contract(9 * SOURCE_CHANNELS, PANEL, TILE, cal.join(source, result_free),
                              lhs_extra=gather(cal))
    stats = cal.add("vector", TILE * PACKED_WORD, tag + "_group_stats", producer)
    backed = cal.add("dma", TILE * PACKED_WORD, tag + "_conv1_backing", producer)
    return producer, stats, backed


def joined_batches(cal, main, shortcut, rows, *, previous, output_roots=None):
    assert len(main) == len(shortcut) == 2
    for index, batch in enumerate(steps(rows)):
        amount = batch * 2 * PACKED_WORD
        # Both exact branches must reach the same spatial rows. No
        # receiver starts from a single output-channel panel.
        main_read = cal.add("result", amount, "main_read", *(panel[index] for panel in main), previous)
        skip_read = cal.add("result", amount, "skip_read", *(panel[index] for panel in shortcut), previous)
        add = cal.add("vector", amount, "residual_add_scale", main_read, skip_read, ticks=batch * 4)
        previous = cal.add("dma", amount, "output_store", add)
        cal.add("vector", 0, "row_ready", previous, ticks=0)
        if output_roots is not None:
            output_roots.append(previous)
    return previous


def replay(contract, dma, cap, emit, early, placement, backing, prepare, shortcut_first, early_shortcut,
           *, receiver=None, calendar_type=CohortCalendar):
    # The first N128 producer panel is spatially complete before this
    # cut. Preserve the channel-outer order for every comparison.
    prefix = contract["issuable_prefix_by_producer_panels"][0]
    assert prefix == 9
    assert TILE % emit == 0 and emit % CHUNK == 0
    assert not early or early % CHUNK == 0
    assert early <= emit or placement == "merge"
    prep_bytes = PanelPreparation.extra_argument_bytes + 18 * WORD
    halo = HALO * HALO * 2
    working_slots = 2 * CHUNK * PACKED_WORD + 2 * WEIGHT_BLOCK
    arg_peak = max(2 * halo * PANEL + halo * SOURCE_CHANNELS + SIDE * SOURCE_CHANNELS * 2,
                   2 * halo * PANEL + TILE * SOURCE_CHANNELS * 2) + working_slots + prep_bytes
    parked = early * PARTIAL_WORD
    # Parked rows share the first consumer panel's addresses when it
    # resumes; they cannot also occupy a tail producer's active panel.
    before = TILE * (PACKED_WORD + PARTIAL_WORD) + 2 * CHUNK * PARTIAL_WORD
    shortcut_held = emit * 2 * PACKED_WORD if early_shortcut else 0
    before += shortcut_held
    if early:
        active_prefix = TILE * PACKED_WORD + parked + 2 * CHUNK * PARTIAL_WORD + shortcut_held
        before = max(active_prefix, before + (0 if backing else parked))
    after = emit * (4 * PACKED_WORD + PARTIAL_WORD) + 2 * CHUNK * PARTIAL_WORD
    result_peak = max(before, after)
    if receiver is not None:
        arg_peak, result_peak = receiver.reservation(arg_peak, result_peak)
    if arg_peak > ARGUMENT_CAPACITY or result_peak > cap:
        return None

    cal = configure(dma, reader=0, calendar_type=calendar_type)
    array = Projection(cal, reader=0)
    load_panel = PanelPreparation(cal, "fused", banked=True)
    stats0 = cal.add("vector", 0, "first_stats", ticks=0)
    low = load_panel(None, stats0, "conv2_first", late=False) if prepare else None
    producer_free = result_free = early_state = None
    visible_shortcut = []
    stats_tasks, writes = [], []
    for i in range(TAILS):
        if early_shortcut and i == TAILS - 1:
            raw = load_shortcut(cal, emit, producer_free, "early_shortcut")
            producer_free = array.contract(SOURCE_CHANNELS, 2 * PANEL, emit, raw, shortcut=True,
                                           lhs_extra=gather(cal, shortcut=True), completed_parts=visible_shortcut)
        if early and i == TAILS - 1:
            assert low is not None
            partial = array.contract(prefix * PANEL, PANEL, early, low, open_result=True,
                                     lhs_extra=gather(cal))
            early_state = cal.add("vector", 0, "early_prefix_end", partial, ticks=0)
            if backing:
                snapshot = cal.add("result", parked, "checkpoint_read", early_state)
                early_state = cal.add("dma", parked, "checkpoint_spill", snapshot)
                result_free = cal.join(result_free, early_state)
        producer_free, stats, backed = tail(cal, array, producer_free, result_free, f"tail{i}")
        stats_tasks.append(stats)
        writes.append(backed)
        result_free = cal.join(stats, backed)
    stats1 = cal.add("vector", 0, "second_stats", *stats_tasks, ticks=16)
    if low is None:
        low = load_panel(producer_free, stats1, "conv2_first", late=False)
    high = load_panel(cal.join(producer_free, *writes), stats1, "conv2_second", late=True)
    ready = tuple(cal.join(*(low if p == 0 else high for p in r["producer_panels"]))
                  for r in contract["panels"])
    gate = cal.join(stats1, producer_free)
    if backing:
        fetched = cal.add("dma", parked, "checkpoint_reload", early_state, gate)
        early_state = cal.add("result", parked, "checkpoint_restore", fetched)
    if early:
        gate = cal.add("vector", 0, "resume_start", gate, early_state, ticks=0)
    # A single staged shortcut input is available to every output split.
    raw = load_shortcut(cal, TILE - (emit if early_shortcut else 0), producer_free, "raw_shortcut")
    previous = None
    for origin in range(0, TILE, emit):
        already_projected = early_shortcut and origin == 0
        shortcut, main = (visible_shortcut if already_projected else []), []
        root = cal.join(gate, previous)
        if shortcut_first and not already_projected:
            array.contract(SOURCE_CHANNELS, 2 * PANEL, emit, cal.join(root, raw), shortcut=True,
                           lhs_extra=gather(cal, first_row=origin, shortcut=True), completed_parts=shortcut)
        used, resume = 0, None
        if origin == 0 and early:
            if early < emit:
                # The remaining rows catch up to the exact same K boundary.
                # All rows then share one suffix context sequence.
                other = array.contract(prefix * PANEL, PANEL, emit - early, cal.join(root, low),
                                       open_result=True, lhs_extra=gather(cal, first_row=early))
                resume = (early_state,) * (early // CHUNK) + (other,) * ((emit - early) // CHUNK)
            else:
                assert early == emit
                resume = early_state
            used = prefix
        array.contract((len(ready) - used) * PANEL, PANEL, emit, root, block_ready=ready[used:],
                       resume=resume, lhs_extra=gather(cal, first_k=used, first_row=origin),
                       prepare_after=cal.join(producer_free, previous), completed_parts=main)
        array.contract(len(ready) * PANEL, PANEL, emit, root, block_ready=ready,
                       lhs_extra=gather(cal, first_row=origin), prepare_after=cal.join(producer_free, previous),
                       completed_parts=main)
        if not shortcut_first and not already_projected:
            array.contract(SOURCE_CHANNELS, 2 * PANEL, emit, cal.join(root, raw), shortcut=True,
                           lhs_extra=gather(cal, first_row=origin, shortcut=True), completed_parts=shortcut)
        roots = [] if receiver is not None else None
        previous = joined_batches(cal, main, shortcut, emit, previous=previous, output_roots=roots)
        if receiver is not None:
            receiver.release(cal, array, roots)
    if receiver is not None:
        receiver.finish(cal, array)
    expected = TAILS * (9 * SOURCE_CHANNELS // PANEL) + len(ready) * 2 + SOURCE_CHANNELS // PANEL * 2
    receiver_issue = receiver.matrix_issue if receiver is not None else 0
    assert cal.bytes["main_issue"] + cal.bytes["shortcut_issue"] == expected * TILE * PACKED_WORD + receiver_issue
    assert cal.bytes["checkpoint_spill"] == cal.bytes["checkpoint_reload"] == (parked if backing else 0)
    outcomes = [cal.simulate(p) for p in PRIORITIES]
    for result in outcomes:
        assert len(result["events"]["output_ready"]) == TILE // CHUNK
        assert result["first_full_row"] == result["events"]["output_ready"][0]
    return dict(emit=emit, early=early, placement=placement, backing=backing, prepare=prepare,
                shortcut_first=shortcut_first, early_shortcut=early_shortcut, arg_peak=arg_peak, result_peak=result_peak,
                reserved_checkpoint=parked, schedules=outcomes)


def load_shortcut(cal, rows, available, name):
    if not rows:
        return None
    amount = rows * SOURCE_CHANNELS * 2
    raw = cal.add("dma", amount, name + "_source", available)
    packed = cal.add("vector", amount, name + "_nchw_pack", raw)
    return cal.add("argument", amount, name + "_stage", packed)


def model_rows(contract, dma, cap):
    results = []
    for emit in PLAN_ROWS:
        for first, early_shortcut in ((False, False), (True, False), (False, True)):
            for prepare in (False, True):
                result = replay(contract, dma, cap, emit, 0, "wait", False, prepare, first, early_shortcut)
                if result:
                    results.append(result)
            for backing in (False, True):
                result = replay(contract, dma, cap, emit, emit, "split", backing, True, first, early_shortcut)
                if result:
                    results.append(result)
                if emit == TILE:
                    for early in PREFIX_ROWS[:-1]:
                        result = replay(contract, dma, cap, emit, early, "merge", backing, True, first, early_shortcut)
                        if result:
                            results.append(result)
    return results


def flatten(records, placement=None):
    rows = []
    for r in records:
        if placement is None or r["placement"] == placement:
            rows.extend(dict(**{k: v for k, v in r.items() if k != "schedules"},
                             first=s["first_full_row"], finish=s["finish"],
                             policy=s["policy"],
                             events=s["events"], bytes=s["bytes"])
                        for s in r["schedules"])
    return rows


def frontier(rows):
    results = []
    previous = float("inf")
    for record in sorted(rows, key=lambda x: (x["first"], x["finish"], x["result_peak"])):
        if record["finish"] < previous:
            results.append(record)
            previous = record["finish"]
    return results


def finite_control():
    def rounded(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    rows = ([2**24, 1.0, -2**24, 3.0], [1.0, 2**-10, 4.0, -2.0], [2**24, -2**24, 1.0, 3.0])
    def advance(state, values):
        for v in values:
            state = rounded(state + v)
        return state

    direct = [advance(0.0, row) for row in rows]
    split = [advance(advance(0.0, row[:2]), row[2:]) if i < 2 else advance(0.0, row)
             for i, row in enumerate(rows)]
    assert struct.pack("<3f", *direct) == struct.pack("<3f", *split)
    assert advance(0.0, [rows[0][i] for i in (0, 2, 1, 3)]) != direct[0]
    return dict(replayed=len(rows), cohort=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", required=True, type=int, choices=(32, 128, 256))
    parser.add_argument("--cap-mib", required=True, type=int, choices=(1, 2))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prior = DEPENDENCY.read_bytes()
    cut, = (r for r in json.loads(prior)["cases"] if r["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    rows = model_rows(contract, args.dma, args.cap_mib * MIB)
    fronts = {name: frontier(flatten(rows, name)) for name in ("wait", "split", "merge")}
    args.output.write_text(json.dumps(dict(dma=args.dma, cap_mib=args.cap_mib, records=rows,
                                          fronts=fronts, finite=finite_control(),
                                          reference_control=reference_control(),
                                          dependency_sha256=sha256(prior).hexdigest()),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
