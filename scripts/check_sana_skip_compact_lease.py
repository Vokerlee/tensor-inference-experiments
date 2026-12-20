"""Check whether shrinking an exact SANA skip frees a usable next-client lease."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from retained_bf16_packet import decode, encode_exponent
from sana_residual_bank_last_read import LANES, PANELS, ROOT, ROWS, WORD, bank_map, calendars, panel_arrays
from sana_skip_continuation_budget import ARCHIVE, LINE


PRIOR = ROOT / "reports/statistics/2026-12-20-sana-residual-bank-last-read/result.json"


def compact_bank(indices, sizes):
    """Pack left, reading each old span before overwriting it."""
    address, bank_ticks = 0, 0
    packed = {}
    for ordinal, index in enumerate(indices):
        previous = ordinal * WORD
        size = sizes[index]
        if previous != address or size != WORD:
            bank_ticks += 2
        assert address <= previous and address + size <= previous + WORD
        packed[index] = address, address + size
        address += size
    return packed, bank_ticks


def first_gap(allocated, capacity, size):
    offset = 0
    for left, right in sorted(allocated.values()):
        assert offset <= left <= right <= capacity
        if offset + size <= left:
            return offset, offset + size
        offset = right
    return (offset, offset + size) if offset + size <= capacity else None


def pre_drain_bound(sizes, plan):
    """Relax pending reads while retaining write order and the row drain barrier."""
    mapping = bank_map(2, "stream")
    pressure = []
    for written in range(PANELS + 1):
        consumed = written + plan["stages"]
        pressure.append([WORD * (1 + sum(b == bank for b in mapping[:written]))
                         + sum(size for b, size in zip(mapping[consumed:], sizes[consumed:], strict=True)
                               if b == bank)
                         for bank in range(2)])
    return pressure[-1], [max(bank) for bank in zip(*pressure, strict=True)]


def place(sizes, plan, with_client, output_sizes=None):
    mapping = bank_map(2, "stream")
    if output_sizes is None:
        output_sizes = [WORD] * len(sizes)
    capacity = plan["per_bank_bytes"]
    release_client = plan["row_ready_ticks"]["0"]
    banks, copy_ticks, starting = [], [], []
    for bank, budget in enumerate(capacity):
        live, ticks = compact_bank([i for i, b in enumerate(mapping) if b == bank], sizes)
        banks.append(live)
        copy_ticks.append(ticks)
        settled = sum(end - start for start, end in live.values())
        starting.append(budget - settled)
        if with_client:
            live["client"] = budget - WORD, budget
    # Ignore actual addresses first. At a failed point postpone allocation
    # only in a changed schedule, never in this frozen-order byte screen.
    remaining = [dict((key, right - left) for key, (left, right) in bank.items()) for bank in banks]
    max_pressure = [sum(resident.values()) for resident in remaining]
    valid_address = all(not with_client or start >= WORD for start in starting)
    pressure = []
    for tick, events in enumerate(plan["events"]):
        if tick == release_client and with_client:
            for i, resident in enumerate(remaining):
                del resident["client"]
                if valid_address:
                    del banks[i]["client"]
        seen = set()
        for action, index in events:
            bank = mapping[index]
            assert bank not in seen
            seen.add(bank)
            if action == "write":
                key = f"out{index}"
                width = output_sizes[index]
                remaining[bank][key] = width
                if valid_address:
                    location = first_gap(banks[bank], capacity[bank], width)
                    valid_address = location is not None
                    if valid_address:
                        banks[bank][key] = location
            else:
                assert action in ("read", "drain")
                key = index if action == "read" else f"out{index}"
                del remaining[bank][key]
                if valid_address:
                    del banks[bank][key]
        live = [sum(resident.values()) for resident in remaining]
        max_pressure = [max(before, after) for before, after in zip(max_pressure, live, strict=True)]
        if with_client and tick < release_client:
            pressure.append(live)
    assert all(not resident for resident in remaining)
    return dict(settled_free=starting, max_pressure=max_pressure, bank_copy_service=copy_ticks,
                first_row_pressure=pressure[-1] if pressure else None,
                feasible_bytes=all(p <= c for p, c in zip(max_pressure, capacity, strict=True)),
                fixed_address_witness=valid_address)


@lru_cache(maxsize=None)
def retime(sizes, budgets, deadline):
    """Exhaustive shared-bank search with a logical byte cap and frozen issue order."""
    mapping = bank_map(2, "stream")
    prefixes = {
        bank: [sum(WORD for b in mapping[:n] if b == bank) for n in range(len(sizes) + 1)]
        for bank in range(2)
    }

    @lru_cache(maxsize=None)
    def bank_capacity(previous_write, read, write, drain):
        for bank, budget in enumerate(budgets):
            outputs = prefixes[bank]
            live = outputs[write] - sum(outputs[row * PANELS + n] - outputs[row * PANELS]
                                        for row, n in enumerate(drain))
            live += sum(amount for b, amount in zip(mapping[read:], sizes[read:], strict=True) if b == bank)
            if live + WORD * (previous_write < PANELS) > budget:
                return False
        return True

    if not bank_capacity(0, 0, 0, (0, 0)):
        return dict(feasible=False)
    return calendars(2, ("stream", "stream", 0), True, 1, True, 2, 2,
                     deadline=deadline, bank_capacity=bank_capacity)


def record_sizes(words):
    bits = words.view(np.uint32)
    assert not np.any(bits & 65535)
    sizes = []
    for panel in (bits >> 16).tolist():
        exact = tuple(panel)
        record = encode_exponent(exact)
        assert tuple(decode(record, lanes=LANES)) == exact
        sizes.append(min(WORD, (len(record) + LINE - 1) // LINE * LINE))
    return sizes


def run():
    previous = PRIOR.read_bytes()
    archive_path = ARCHIVE / "report.json.gz"
    archive_bytes = archive_path.read_bytes()
    parent = json.loads(previous)
    archive = json.loads(gzip.decompress(archive_bytes))
    assert sha256(archive_bytes).hexdigest() == parent["archive_sha256"]
    plan, = [p for p in parent["plans"] if p.get("feasible") and p["alias"] and p["banks"] == 2
             and p["input_striping"] == "stream" and p["drains"] and p["queue_limit"] == 2
             and p["interval"] == 1 and p["stages"] == 2]
    raw = [WORD] * (ROWS * PANELS)
    assert plan["ticks"] == 32 and plan["row_ready_ticks"]["0"] == 10
    assert not retime(tuple(raw), tuple(plan["per_bank_bytes"]), plan["ticks"])["feasible"]
    raw_baseline = place(raw, plan, False)
    assert raw_baseline["fixed_address_witness"]
    raw_with_client = place(raw, plan, True)
    assert not raw_with_client["feasible_bytes"]
    slot = WORD - LINE
    uniform = [slot] * len(raw)
    uniform_layout = place(uniform, plan, True, uniform)
    assert uniform_layout["fixed_address_witness"]
    summary = Counter()
    inventory = Counter()
    output_inventory = Counter()
    rows = []
    for index, call in enumerate(archive["calls"]):
        skip, projection, gate = panel_arrays(ARCHIVE, call)
        results = round_bf16(skip + round_bf16(projection * gate))
        for start in range(0, len(skip), ROWS):
            cohort = skip[start:start + ROWS].reshape(-1, LANES)
            outputs = results[start:start + ROWS].reshape(-1, LANES)
            sizes = record_sizes(cohort)
            result_sizes = record_sizes(outputs)
            summary["uniform_slot_fit"] += max(*sizes, *result_sizes) <= slot
            inventory.update(sizes)
            output_inventory.update(result_sizes)
            packed = place(sizes, plan, True)
            lower, pre_drain = pre_drain_bound(sizes, plan)
            assert all(x <= y for x, y in zip(lower, packed["first_row_pressure"], strict=True))
            bound_passes = all(p <= c for p, c in zip(pre_drain, plan["per_bank_bytes"], strict=True))
            summary["cohorts"] += 1
            summary["start_fit"] += min(packed["settled_free"]) >= WORD
            summary["pre_drain_bound_fit"] += bound_passes
            summary["first_row_fit"] += max(packed["first_row_pressure"]) <= min(plan["per_bank_bytes"])
            summary["whole_calendar_byte_fit"] += packed["feasible_bytes"]
            summary["address_witness"] += packed["fixed_address_witness"]
            if bound_passes:
                changed = retime(tuple(sizes), tuple(plan["per_bank_bytes"]), plan["ticks"])
                summary["retimed_byte_fit"] += changed["feasible"]
                if changed["feasible"]:
                    changed["row_ready_ticks"] = {str(k): v for k, v in changed["row_ready_ticks"].items()}
                    audited = place(sizes, changed, True)
                    assert audited["feasible_bytes"]
                    summary["retimed_address_witness"] += audited["fixed_address_witness"]
                    packed["retimed"] = dict(ticks=changed["ticks"], ready=changed["row_ready_ticks"], **audited)
            assert not packed["fixed_address_witness"] or packed["feasible_bytes"]
            both = place(sizes, plan, True, result_sizes)
            summary["both_fixed_byte_fit"] += both["feasible_bytes"]
            summary["both_fixed_address_witness"] += both["fixed_address_witness"]
            assert not both["fixed_address_witness"] or both["feasible_bytes"]
            rows.append(dict(both_ends=both, call=index, first_row=start, optimistic_row_ready_pressure=lower, optimistic_pre_drain_peak=pre_drain, **packed))
    assert summary["cohorts"] * ROWS == parent["arithmetic_checks_by_layout"][0]["rows"]
    return dict(summary=dict(summary), uniform_slot_bytes=slot, uniform_layout=uniform_layout, panel_bytes=dict(inventory), rounded_output_bytes=dict(output_inventory), raw=raw_baseline, raw_with_client=raw_with_client,
                rows=rows, prior_sha256=sha256(previous).hexdigest(), archive_sha256=sha256(archive_bytes).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":"), sort_keys=True) + "\n")
