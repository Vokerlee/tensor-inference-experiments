"""Price more than one early Conv2 prefix through the same SDXL spatial fence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES
from sdxl_groupnorm_prefix_calendar import (
    CONV_CHANNELS, DEPENDENCY, PARTIAL_BYTES, SOURCE_CHANNELS, TailCalendar,
    activate, early_checkpoint, prepare_tail, reference_control, tail_panel,
)
from sdxl_shortcut_layer_calendar import (
    ARGUMENT_CAPACITY, CHUNK, HALO, PACKED_WORD, PARTIAL_WORD, RESULT_CAPACITY,
    SIDE, Projection, configure, layout, steps,
)
from sdxl_shortcut_retention_frontier import MIB, PANEL, ROOT, TILE, WEIGHT_BLOCK


ALLOCATION = ROOT / "reports/statistics/2026-12-20-sdxl-barrier-allocation/result.json"
GRN = ROOT / "reports/statistics/2026-12-20-grn-shared-producer/result.json"
OUTPUTS = 2


def restore(cal, checkpoint, root):
    fetched = cal.add("dma", PARTIAL_BYTES, "checkpoint_reload", root, checkpoint)
    return cal.add("result", PARTIAL_BYTES, "checkpoint_restore", fetched)


class QueueCalendar(TailCalendar):
    """Expose the release, service start and completion of the injected DMA."""

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        markers = {name: i for i, (_, _, name, _) in enumerate(self.tasks)
                   if name in ("shared_dma", "admission_guard")}
        for name, i in markers.items():
            self.markers[name] = (started[i], finished[i])
        if "admission_guard" in markers:
            guard = markers["admission_guard"]
            cutoff = finished[guard]
            # Restrict the signature to issued prefix work and observable
            # completions. A descriptor released later is not an observation.
            prefix = [(self.tasks[i][:3], started[i], finished[i] if finished[i] <= cutoff else None)
                      for i in range(guard) if started[i] < cutoff]
            self.markers["guard_prefix_sha256"] = sha256(str(prefix).encode()).hexdigest()
            request = markers.get("shared_dma")
            pending = 0
            if request is not None:
                ready = max((finished[i] for i in self.tasks[request][3]), default=0)
                if ready <= cutoff < finished[request]:
                    pending = finished[request] - max(cutoff, started[request])
            self.markers["observed_dma_ticks"] = pending


class CreditCalendar(TailCalendar):
    """Audit the neighbor's last read and the second allocation boundary."""

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for i, (_, _, name, _) in enumerate(self.tasks):
            if name in ("neighbor_last_read", "credit_guard", "credit_decision", "second_result_credit"):
                self.markers[name] = (started[i], finished[i])
            if name == "credit_guard":
                cutoff = finished[i]
                history = [(self.tasks[j][:3], started[j], finished[j] if finished[j] <= cutoff else None)
                           for j in range(i) if started[j] < cutoff and self.tasks[j][0] != "clock"]
                self.markers["credit_prefix_sha256"] = sha256(str(history).encode()).hexdigest()


def queue_arrival(cal, dependency, traffic):
    # A ready descriptor takes the same exclusive DMA as model operands.
    cal.add("dma", traffic, "shared_dma", dependency)


def replay(contract, dma, tails, admissions, spilled, prepared, shortcut_before, early_shortcut,
           compact=False, *, probe=None, priorities=PRIORITIES, credit=None, calendar_type=None,
           prepare_panel=None, checkpoint_tail_rows=0, bind_tail=None, hoist_producer=False,
           tail_addresses=None, before_schedule=None):
    """Emit two output tiles after one common spatial barrier."""
    assert len(set(admissions)) == len(admissions) <= OUTPUTS
    prefix = contract["issuable_prefix_by_producer_panels"][0]
    assert prefix == 9
    if calendar_type is None:
        calendar_type = credit.calendar if credit else QueueCalendar if probe else TailCalendar
    cal = configure(dma, reader=0, calendar_type=calendar_type)
    neighbor_release = credit.release(cal) if credit else None
    array = Projection(cal, reader=0)
    first_root = cal.add("vector", 0, "first_stats", ticks=0)
    if probe and probe["arrival"] == "entry":
        queue_arrival(cal, first_root, probe["bytes"])
    prep = prepare_panel(cal) if prepare_panel is not None else None
    first = []
    for tile in range(prepared):
        if prep is None:
            staged = layout(cal, PANEL, True, None, f"first_input_{tile}")
            first.append(activate(cal, PANEL, staged, first_root, f"first_ready_{tile}"))
        else:
            first.append(prep(None, first_root, f"first_input_{tile}", late=False))
    producer_free = result_free = None
    results = []
    checkpoints = []
    buffered_batches = {}
    if checkpoint_tail_rows:
        assert credit and spilled == (False, False) and compact and not early_shortcut
        assert checkpoint_tail_rows % CHUNK == 0 and 0 < checkpoint_tail_rows < TILE
    assert bind_tail in (None, "resident", "spill")
    assert bind_tail is None or checkpoint_tail_rows
    assert not hoist_producer or bind_tail is not None or tail_addresses is not None
    if tail_addresses is not None:
        assert bind_tail is None and checkpoint_tail_rows
        assert len(tail_addresses) == checkpoint_tail_rows // CHUNK
        local = [slot for slot in tail_addresses if slot is not None]
        assert len(set(local)) == len(local) and all(0 <= slot < len(cal.tail_regions) for slot in local)
    first_backed_batch = (TILE - checkpoint_tail_rows) // CHUNK
    observed_tail = None

    def before_return(index, issued):
        nonlocal observed_tail
        if index < first_backed_batch:
            return None
        if tail_addresses is not None:
            slot = tail_addresses[index - first_backed_batch]
            if slot is None:
                return None
            return cal.add("vector", 0, f"tail_reuse_slot_{slot}", cal.tail_regions[slot], ticks=0)
        if observed_tail is None:
            observed_tail = cal.add("vector", 0, "tail_destination_guard", issued, ticks=16)
        if bind_tail == "resident":
            return cal.add("vector", 0, "tail_resident_write", observed_tail, neighbor_release, ticks=0)
        return observed_tail

    def checkpoint_sink(index, batch, returned):
        if index < first_backed_batch:
            return returned
        if tail_addresses is not None and tail_addresses[index - first_backed_batch] is not None:
            return returned
        amount = batch * PARTIAL_WORD
        read = cal.add("result", amount, "split_checkpoint_read", returned)
        stored = cal.add("dma", amount, "split_checkpoint_spill", read)
        buffered_batches[index] = amount, stored
        return stored

    cached_shortcut = None
    for i in range(tails):
        last_producer = i == tails - 1
        if probe and last_producer and probe["arrival"] == "before_last_producer":
            queue_arrival(cal, result_free, probe["bytes"])
        guard = None
        if probe and last_producer and probe["fork"]:
            # The descriptor read may overlap an outstanding DMA. Gate
            # only the next tile and the choice to start a second prefix.
            guard = cal.add("vector", 0, "admission_guard", result_free,
                            ticks=probe["observation_ticks"])
            producer_free = result_free = guard
        if credit and last_producer and credit.inspect:
            guard = cal.add("vector", 0, "credit_guard", producer_free, ticks=credit.inspect)
            producer_free = guard
            result_free = cal.join(result_free, guard)
        if credit and last_producer and credit.hold:
            # The next producer can load operands while the credit is
            # pending. Matrix issue and local result writes wait for dispatch.
            cal.rates["credit_clock"] = 1
            hold = cal.add("credit_clock", 0, "credit_decision", guard, ticks=credit.hold)
            result_free = cal.join(result_free, hold)
            guard = hold
        if early_shortcut and i == tails - 1:
            raw_skip = layout(cal, SOURCE_CHANNELS, False, producer_free, "early_skip")
            cached_shortcut = array.contract(SOURCE_CHANNELS, CONV_CHANNELS, TILE, raw_skip, shortcut=True,
                                             compact_output=compact)
            producer_free = cached_shortcut
        producer_source = prepare_tail(cal, producer_free, f"tail{i}") if last_producer and hoist_producer else None
        if i in admissions:
            tile = admissions.index(i)
            source = cal.join(first[tile], guard) if guard is not None else first[tile]
            if credit and tile == 1 and not any(spilled) and not checkpoint_tail_rows:
                source = cal.add("vector", 0, "second_result_credit", source, neighbor_release, ticks=0)
            gather = prep.gather_cost(0) if prep is not None else None
            sink = checkpoint_sink if tile == 1 and checkpoint_tail_rows and bind_tail != "resident" else None
            bind = before_return if tile == 1 and (bind_tail is not None or tail_addresses is not None) else None
            checkpoint = early_checkpoint(cal, array, source, prefix, spilled[tile],
                                          lhs_extra=gather, return_sink=sink, before_return=bind)
            checkpoints.append(checkpoint)
            if spilled[tile]:
                result_free = cal.join(result_free, checkpoint)
        producer_free, stats, backed = tail_panel(cal, array, producer_free, result_free, f"tail{i}",
                                 prepared_source=producer_source)
        results.append((stats, backed))
        result_free = cal.join(stats, backed)
    assert len(checkpoints) == len(admissions)
    stats_root = cal.add("vector", 0, "second_stats", *(stats for stats, _ in results), ticks=16)
    late_backed = cal.join(*(backed for _, backed in results))
    if probe and probe["arrival"] == "after_stats":
        queue_arrival(cal, stats_root, probe["bytes"])
    out_slot = producer_free

    for tile in range(OUTPUTS):
        if prep is None:
            low = first[tile] if tile < prepared else activate(
                cal, PANEL, layout(cal, PANEL, True, out_slot, f"low_input_{tile}"), stats_root, f"low_ready_{tile}")
            # Preserve the archived insertion order for the two layouts.
            high_release = cal.join(out_slot, late_backed)
            high_load = layout(cal, PANEL, True, high_release, f"high_input_{tile}")
            high = activate(cal, PANEL, high_load, stats_root, f"high_ready_{tile}")
        else:
            low = first[tile] if tile < prepared else prep(out_slot, first_root, f"low_input_{tile}", late=False)
            high_release = cal.join(out_slot, late_backed)
            high = prep(high_release, stats_root, f"high_input_{tile}", late=True)
        ready = tuple(cal.join(*(low if panel == 0 else high for panel in p["producer_panels"]))
                      for p in contract["panels"])
        gate = cal.join(stats_root, out_slot)
        shortcut = cached_shortcut if tile == 0 else None
        skip = layout(cal, SOURCE_CHANNELS, False, out_slot, f"skip_{tile}") if shortcut is None else None
        if shortcut is None and shortcut_before:
            shortcut = array.contract(SOURCE_CHANNELS, CONV_CHANNELS, TILE, skip, shortcut=True,
                                      compact_output=compact)
        existing = checkpoints[tile] if tile < len(checkpoints) else None
        if existing is not None and spilled[tile]:
            existing = restore(cal, existing, gate)
        if tile == 1 and checkpoint_tail_rows and bind_tail != "resident":
            live = [existing] * len(steps(TILE))
            for index, (amount, stored) in buffered_batches.items():
                fetched = cal.add("dma", amount, "split_checkpoint_reload", gate, array.retired, stored)
                live[index] = cal.add("result", amount, "split_checkpoint_restore", fetched)
            existing = tuple(live)
        used = prefix if existing is not None else 0
        gather0 = prep.gather_cost(used) if prep is not None else None
        gather1 = prep.gather_cost(0) if prep is not None else None
        output0 = array.contract((len(ready) - used) * PANEL, PANEL, TILE, gate,
                                 block_ready=ready[used:], resume=existing, prepare_after=out_slot,
                                 compact_output=compact, lhs_extra=gather0)
        output1 = array.contract(len(ready) * PANEL, PANEL, TILE, gate,
                                 block_ready=ready, prepare_after=out_slot, compact_output=compact,
                                 lhs_extra=gather1)
        if shortcut is None:
            shortcut = array.contract(SOURCE_CHANNELS, CONV_CHANNELS, TILE, skip, shortcut=True,
                                      compact_output=compact)
        main = cal.add("result", TILE * CONV_CHANNELS * 2, "conv2_join_read", output0, output1)
        other = cal.add("result", TILE * CONV_CHANNELS * 2, "shortcut_join_read", shortcut)
        # Input and result arenas can rotate after the join consumes them.
        # The next tile waits for the store as well, so no extra egress
        # slot appears when this comparison is concatenated.
        joined = cal.add("vector", TILE * CONV_CHANNELS * 2, "residual_add_scale", main, other,
                         ticks=TILE * (CONV_CHANNELS // PANEL) * 2)
        out_slot = cal.add("dma", TILE * CONV_CHANNELS * 2, "output_store", joined)
        cal.add("vector", 0, "row_ready", out_slot, ticks=0)

    slots = 2 * CHUNK * PACKED_WORD + 2 * WEIGHT_BLOCK
    per_half = HALO * HALO * PANEL * 2
    during_producer = 2 * per_half + HALO * HALO * SOURCE_CHANNELS * 2 + SIDE * SOURCE_CHANNELS * 2 + slots
    during_output = 3 * per_half + TILE * SOURCE_CHANNELS * 2 + slots
    argument_peak = max(during_producer, during_output)
    if credit:
        argument_peak += getattr(credit, "argument_scratch", 0)
    if prep is not None:
        argument_peak += prep.extra_argument_bytes
    if argument_peak > ARGUMENT_CAPACITY:
        return None
    if tail_addresses is None:
        split_backing = checkpoint_tail_rows * PARTIAL_WORD if bind_tail != "resident" else 0
    else:
        split_backing = tail_addresses.count(None) * CHUNK * PARTIAL_WORD
    parked = sum(not move for move in spilled) * PARTIAL_BYTES - split_backing
    restore_pad = PARTIAL_BYTES if any(spilled) else 0
    shortcut_bytes = TILE * CONV_CHANNELS * 2 if early_shortcut else 0
    producer_peak = TILE * PACKED_WORD + PARTIAL_BYTES + 2 * CHUNK * PARTIAL_WORD + parked + shortcut_bytes
    output_peak = 2 * TILE * CONV_CHANNELS * 2 + PARTIAL_BYTES + 2 * CHUNK * PARTIAL_WORD
    # Consume any locally parked state before restoring a backing copy.
    # With two resident prefixes, the other tile still has one exact
    # panel during this output. Compacting the final BF16 rows by
    # ascending batch reuses their retired FP32 addresses.
    if parked > PARTIAL_BYTES:
        assert compact and not early_shortcut and parked == 2 * PARTIAL_BYTES - split_backing
        output_peak += parked - PARTIAL_BYTES - TILE * PACKED_WORD
    assert not (spilled and len(spilled) == 2 and spilled == (True, False))
    result_peak = max(producer_peak, output_peak, TILE * CONV_CHANNELS * 2 + restore_pad)
    assert result_peak <= RESULT_CAPACITY
    if checkpoint_tail_rows and bind_tail != "resident":
        local_reuse = 0 if tail_addresses is None else checkpoint_tail_rows * PARTIAL_WORD - split_backing
        if result_peak - local_reuse > credit.base_capacity:
            return None
    if bind_tail == "resident":
        # Before the conflicting returns, the common branch reserves
        # only the nonoverlapping part of the second checkpoint.
        assert result_peak - checkpoint_tail_rows * PARTIAL_WORD <= credit.base_capacity
    if credit:
        peak_while_leased = output_peak if parked <= PARTIAL_BYTES else output_peak - PARTIAL_BYTES + TILE * PACKED_WORD
        producer_while_leased = producer_peak - PARTIAL_BYTES if parked > PARTIAL_BYTES else producer_peak
        if max(peak_while_leased, producer_while_leased, TILE * CONV_CHANNELS * 2 + restore_pad) > credit.base_capacity:
            return None

    assert cal.bytes["checkpoint_spill"] == cal.bytes["checkpoint_reload"] == sum(spilled) * PARTIAL_BYTES
    if checkpoint_tail_rows and bind_tail != "resident":
        assert sum(amount for amount, _ in buffered_batches.values()) == split_backing
        assert all(cal.bytes[key] == split_backing for key in
                   ("split_checkpoint_read", "split_checkpoint_spill", "split_checkpoint_reload", "split_checkpoint_restore"))
    expected = tails * (9 * SOURCE_CHANNELS // PANEL) + OUTPUTS * (len(contract["panels"]) * 2
                                                                   + SOURCE_CHANNELS // PANEL * 2)
    assert cal.bytes["main_issue"] + cal.bytes["shortcut_issue"] == expected * TILE * PACKED_WORD
    if before_schedule is not None:
        before_schedule(cal, argument_peak, result_peak)
    best = min((cal.simulate(p) for p in priorities), key=lambda r: (r["finish"], r["policy"]))
    return dict(prepared=prepared, admissions=admissions, spilled=spilled, shortcut_before=shortcut_before,
                early_shortcut=early_shortcut, compact=compact, parked=parked, argument_peak=argument_peak, result_peak=result_peak, **best)


def compare(contract):
    cases = []
    for tails in (2, 4):
        for dma in (32, 128, 256):
            control = [replay(contract, dma, tails, (), (), prepared, first, early)
                       for prepared in (0, 1, 2) for first in (False, True) for early in (False, True)]
            control += [replay(contract, dma, tails, (), (), prepared, first, early, compact=True)
                        for prepared in (0, 1, 2) for first in (False, True) for early in (False, True)]
            candidate = [replay(contract, dma, tails, slots, spills, OUTPUTS, first, early)
                         for slots in ((tails - 1,), (0, tails - 1))
                         for spills in (((False,), (True,)) if len(slots) == 1
                                        else ((False, True), (True, True)))
                         for first in (False, True) for early in (False, True)]
            candidate += [replay(contract, dma, tails, (0, tails - 1), (False, False), OUTPUTS,
                                 first, False, compact=True) for first in (False, True)]
            selected = {
                "prepared": min(control, key=lambda x: (x["finish"], x["prepared"])),
                "single": min((p for p in candidate if len(p["admissions"]) == 1), key=lambda x: x["finish"]),
                "pair_spill": min((p for p in candidate if len(p["admissions"]) == 2 and any(p["spilled"])),
                                  key=lambda x: x["finish"]),
                "pair_resident": min((p for p in candidate if p["spilled"] == (False, False)),
                                     key=lambda x: x["finish"]),
            }
            print(tails, dma, [(k, row["finish"], row["events"]["second_stats"], row["spilled"])
                               for k, row in selected.items()], flush=True)
            cases.append(dict(tails=tails, dma=dma, best=selected, calendars=control + candidate))
    return cases


def capacity_envelope(cut, allocation, grn):
    # The upper bound from capacity alone applies to a single output
    # panel and grants every unreserved global byte to continuations.
    profile = next(r for r in allocation["results"] if r["k"] == SOURCE_CHANNELS and r["reader"] == 0)
    capacities = []
    tile_count = cut["rows"] // TILE
    for budget in profile["profiles"]:
        plan = budget["pooled"]
        free = 64 * MIB - plan["persistent_bytes"]
        # Grant even the entire local result arena to early continuations
        # for a conservative physical ceiling, before other live results.
        capacities.append(dict(shortcut_mib=budget["quota_mib"], tiles=tile_count,
                              global_only_upper=min(tile_count, free // PARTIAL_BYTES),
                              global_and_local_no_spill_upper=min(tile_count, (free + RESULT_CAPACITY) // PARTIAL_BYTES),
                              scale_reference=plan["ticks"]))
    raw = min((row for row in grn["cases"] if row["shared_matrix"] and row["attempt_budget"] == 0
               and row["roots_per_tick"] == 2), key=lambda row: row["finish"])
    assert raw["head_ready"] < raw["scalar_ready"] <= raw["first_full"]
    return dict(sdxl=capacities, grn=dict(
        independent_normalized_prefix=False,
        justification="The cross-channel mean of spatial norms feeds every normalized channel.",
        archived_control={key: raw[key] for key in ("first_full", "finish", "head_ready", "scalar_ready")}))


def compaction_control():
    """Check that the BF16 output addresses do not overwrite unread rows."""
    ahead = PARTIAL_BYTES
    for start in range(0, TILE, CHUNK):
        next_row = start + CHUNK
        output_end = next_row * PACKED_WORD
        first_unread = next_row * PARTIAL_WORD
        assert output_end <= first_unread <= ahead
    return dict(fp32_bytes=PARTIAL_BYTES, compact_bytes=TILE * PACKED_WORD, batches=TILE // CHUNK)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = DEPENDENCY.read_bytes()
    cut, = (c for c in json.loads(prior)["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    result = dict(status="complete", dependency_sha256=sha256(prior).hexdigest(),
                  archived_completion=reference_control(), compaction=compaction_control(),
                  envelope=capacity_envelope(cut, json.loads(ALLOCATION.read_bytes()), json.loads(GRN.read_bytes())),
                  results=compare(contract))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
