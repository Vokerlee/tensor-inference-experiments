"""Compare GroupNorm preparation and partial GEMM on one paid SDXL tail."""

import argparse
from hashlib import sha256
from pathlib import Path
import json

from residual_k_service_calendar import Calendar, PRIORITIES
from sdxl_shortcut_layer_calendar import (
    ARGUMENT_CAPACITY, CHUNK, HALO, PACKED_WORD, PARTIAL_WORD, RESULT_CAPACITY, SIDE,
    Projection, configure, layout, replay as previous_replay,
)
from sdxl_shortcut_retention_frontier import PANEL, ROOT, TILE, WEIGHT_BLOCK


DEPENDENCY = ROOT / "reports/statistics/2026-12-20-sdxl-groupnorm-k-dependency/result.json"
PREVIOUS = ROOT / "reports/statistics/2026-12-20-sdxl-shortcut-layer-calendar/result.json"
TAIL_TILES = 2
SOURCE_CHANNELS = 512
CONV_CHANNELS = 256
PARTIAL_BYTES = TILE * PARTIAL_WORD


class TailCalendar(Calendar):
    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, events=self.markers)

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.markers = {kind: finished[i] for i, (_, _, kind, _) in enumerate(self.tasks)
                        if kind in {"first_stats", "second_stats", "first_ready", "second_ready",
                                    "early_contraction_complete", "conv2_complete"}}


def activate(cal, channels, staged, root, name):
    return cal.add("vector", HALO * HALO * channels * 2, name, staged, root,
                   ticks=HALO * HALO * channels * 3 // 128)


def prepare_tail(cal, incoming_free, tag):
    staged = layout(cal, SOURCE_CHANNELS, True, incoming_free, tag)
    return activate(cal, SOURCE_CHANNELS, staged, None, tag + "_gn_silu")


def tail_panel(cal, array, incoming_free, result_free, tag, *, prepared_source=None):
    source = prepare_tail(cal, incoming_free, tag) if prepared_source is None else prepared_source
    producer = array.contract(9 * SOURCE_CHANNELS, PANEL, TILE, cal.join(source, result_free))
    stats = cal.add("vector", TILE * PACKED_WORD, tag + "_group_stats", producer)
    backed = cal.add("dma", TILE * PACKED_WORD, tag + "_conv1_backing", producer)
    return producer, stats, backed


def early_checkpoint(cal, array, source, prefix, spill, *, lhs_extra=None, return_sink=None, before_return=None):
    partial = array.contract(prefix * PANEL, PANEL, TILE, source, open_result=True, lhs_extra=lhs_extra,
                             return_sink=return_sink, before_return=before_return)
    visible = cal.add("vector", 0, "early_contraction_complete", partial, ticks=0)
    if not spill:
        return visible
    read = cal.add("result", PARTIAL_BYTES, "checkpoint_read", visible)
    return cal.add("dma", PARTIAL_BYTES, "checkpoint_spill", read)


def final_join(cal, array, output, source_slot, shortcut_before, early_shortcut):
    if early_shortcut is not None:
        main, shortcut = output(), early_shortcut
    else:
        skip = layout(cal, SOURCE_CHANNELS, False, source_slot, "shortcut")
        if shortcut_before:
            shortcut = array.contract(SOURCE_CHANNELS, CONV_CHANNELS, TILE, skip, shortcut=True)
            main = output()
        else:
            main = output()
            shortcut = array.contract(SOURCE_CHANNELS, CONV_CHANNELS, TILE, skip, shortcut=True)
    first = cal.add("result", TILE * CONV_CHANNELS * 2, "conv2_join_read", main)
    other = cal.add("result", TILE * CONV_CHANNELS * 2, "shortcut_join_read", shortcut)
    joined = cal.add("vector", TILE * CONV_CHANNELS * 2, "residual_add_scale", first, other,
                     ticks=TILE * (CONV_CHANNELS // PANEL) * 2)
    stored = cal.add("dma", TILE * CONV_CHANNELS * 2, "output_store", joined)
    cal.add("vector", 0, "row_ready", stored, ticks=0)


def replay(contract, dma, placement, prefix=0, after=0, spill=False, shortcut_before=False,
           early_skip_at=None):
    """The first half of the producer and its spatial statistics predate this cut."""
    users = contract["panels"]
    assert prefix <= contract["issuable_prefix_by_producer_panels"][0]
    cal = configure(dma, reader=0, calendar_type=TailCalendar)
    array = Projection(cal, reader=0)
    first_root = cal.add("vector", 0, "first_stats", ticks=0)
    first_load = None
    if placement != "barrier":
        first_load = layout(cal, PANEL, True, None, "norm2_first")
    first = None
    if placement in ("normalize", "prefix"):
        first = activate(cal, PANEL, first_load, first_root, "first_ready")

    producer_free = result_free = None
    checkpoint = early_shortcut = None
    results = []
    for tile in range(TAIL_TILES):
        if early_skip_at == tile:
            skip = layout(cal, SOURCE_CHANNELS, False, producer_free, "early_shortcut")
            early_shortcut = array.contract(SOURCE_CHANNELS, CONV_CHANNELS, TILE, skip, shortcut=True)
            producer_free = early_shortcut
        if prefix and after == tile:
            checkpoint = early_checkpoint(cal, array, first, prefix, spill)
        producer_free, stats, backed = tail_panel(cal, array, producer_free, result_free, f"tail{tile}")
        results.append((stats, backed))
        result_free = cal.join(stats, backed)
    assert not prefix or checkpoint is not None
    root = cal.add("vector", 0, "second_stats", *(stats for stats, _ in results), ticks=16)
    late_backed = cal.join(*(backed for _, backed in results))
    if first_load is None:
        first_load = layout(cal, PANEL, True, root, "norm2_first")
    if first is None:
        first = activate(cal, PANEL, first_load, root, "first_ready")
    # Both raw panels are read only after their source words exist.
    # Raw prefetch into the second panel does not depend on GroupNorm.
    second_load = layout(cal, PANEL, True, late_backed, "norm2_second")
    second = activate(cal, PANEL, second_load, root, "second_ready")
    ready = tuple(cal.join(*(first if producer == 0 else second for producer in p["producer_panels"]))
                  for p in users)

    def finish_conv2():
        state = checkpoint
        if spill:
            fetched = cal.add("dma", PARTIAL_BYTES, "checkpoint_reload", root, checkpoint)
            state = cal.add("result", PARTIAL_BYTES, "checkpoint_restore", fetched)
        output0 = array.contract((len(users) - prefix) * PANEL, PANEL, TILE, root,
                                 block_ready=ready[prefix:], resume=state, prepare_after=first_root)
        output1 = array.contract(len(users) * PANEL, PANEL, TILE, root, block_ready=ready,
                                 prepare_after=first_root)
        return cal.add("vector", 0, "conv2_complete", output0, output1, ticks=0)

    # This tile's raw skip remains in backing in every mode. Its argument
    # reservation begins after the last producer frees its input slot.
    final_join(cal, array, finish_conv2, producer_free, shortcut_before, early_shortcut)

    # Reserve both normalized Conv2 channel panels, one working input
    # tile, its normalization row scratch and the common stage slots.
    halo = HALO * HALO * 2
    working_slots = 2 * CHUNK * PACKED_WORD + 2 * WEIGHT_BLOCK
    argument_peak = halo * CONV_CHANNELS + halo * SOURCE_CHANNELS + SIDE * SOURCE_CHANNELS * 2 + working_slots
    assert argument_peak <= ARGUMENT_CAPACITY
    # Reserve shortcut/main outputs and one active reduction panel.
    output_peak = 2 * TILE * CONV_CHANNELS * 2 + TILE * PARTIAL_WORD + 2 * CHUNK * PARTIAL_WORD
    # The parked early state can coexist with a tail Conv1 result
    # and its active partial, but is reused by Conv2's own partial.
    producer_peak = TILE * PACKED_WORD + PARTIAL_BYTES + 2 * CHUNK * PARTIAL_WORD
    parked = PARTIAL_BYTES if prefix and not spill else 0
    retained_shortcut = TILE * CONV_CHANNELS * 2 if early_shortcut is not None else 0
    result_peak = max(output_peak, producer_peak + parked + retained_shortcut)
    assert result_peak <= RESULT_CAPACITY
    expected = TAIL_TILES * (9 * SOURCE_CHANNELS // PANEL) + len(users) * 2 + SOURCE_CHANNELS // PANEL * 2
    assert cal.bytes["main_issue"] + cal.bytes["shortcut_issue"] == expected * TILE * PACKED_WORD
    assert (cal.bytes["checkpoint_spill"], cal.bytes["checkpoint_reload"]) == ((PARTIAL_BYTES,) * 2 if spill else (0, 0))

    schedules = [cal.simulate(p) for p in PRIORITIES]
    best = min(schedules, key=lambda x: (x["finish"], x["policy"]))
    return dict(mode=placement, prefix=prefix, after=after, spill=spill, shortcut_before=shortcut_before,
                early_skip_at=early_skip_at, parked_bytes=parked, retained_shortcut=retained_shortcut,
                argument_peak=argument_peak, result_peak=result_peak, **best)


def reference_control():
    archived = next(row for row in json.loads(PREVIOUS.read_bytes())["cases"]
                    if row["dma"] == 32 and row["reader"] == 0)
    expected = archived["best"]
    early, projected, raw = expected["static_counts"]
    placement = dict(early=early, projected_resident=projected, raw_resident=raw)
    current = previous_replay(dict(k=SOURCE_CHANNELS, n=CONV_CHANNELS), 32, 0,
                              archived["retained_bytes"], placement, expected["order"], expected["late_runs_first"])
    assert current["completions_sha256"] == expected["completions_sha256"]
    return current["completions_sha256"]


def compare(cut):
    cases = []
    for contract in cut["contracts"]:
        extent = contract["issuable_prefix_by_producer_panels"][0]
        for dma in (32, 128, 256):
            shortcut_orders = ((None, False), (None, True), (0, False), (1, False))
            control = [replay(contract, dma, mode, shortcut_before=first, early_skip_at=early)
                       for mode in ("barrier", "prefetch", "normalize") for early, first in shortcut_orders]
            candidate = [replay(contract, dma, "prefix", size, after, spill, first, early)
                         for size in sorted({1, extent}) for after in range(TAIL_TILES)
                         for spill in (False, True) for early, first in shortcut_orders]
            winners = {mode: min((r for r in control + candidate if r["mode"] == mode),
                                 key=lambda r: (r["finish"], r["parked_bytes"]))
                       for mode in ("barrier", "prefetch", "normalize", "prefix")}
            print(contract["order"], dma, [(k, r["finish"], r["prefix"], r["after"], r["parked_bytes"])
                                           for k, r in winners.items()], flush=True)
            cases.append(dict(order=contract["order"], dma=dma, best=winners, calendars=control + candidate))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = DEPENDENCY.read_bytes()
    cut, = (c for c in json.loads(prior)["cases"] if c["k"] == SOURCE_CHANNELS)
    result = dict(status="complete", dependency_sha256=sha256(prior).hexdigest(),
                  archived_completion=reference_control(), cases=compare(cut))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
