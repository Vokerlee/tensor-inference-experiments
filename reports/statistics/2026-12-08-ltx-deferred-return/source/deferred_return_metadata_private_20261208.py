"""Finite return FIFO with explicit input backpressure and per-row update hazards.

One abstract update opportunity includes the complete declared update logic;
its realizability/energy is not inferred. No same-row update forwarding is
assumed within a tick. The output queue owns complete512-byte packet copies.
"""

from collections import deque
import hashlib
import json


def program(lengths, groups, mode):
    rows, panels = len(lengths), len(lengths[0])
    result = []
    for panel in range(panels):
        for group in range(groups):
            for row in range(rows):
                prefix = lengths[row][panel]
                outputs = []
                update = mode != "raw" and (mode == "fp32-full" or group < prefix or (mode == "integer" and group == prefix))
                if mode == "raw":
                    outputs.append((panel, row, group, group + 1))
                elif mode == "fp32-full":
                    if group == groups - 1:
                        outputs.append((panel, row, 0, groups))
                elif mode == "integer":
                    if group == prefix and prefix < groups:
                        if prefix:
                            outputs.append((panel, row, 0, prefix))
                        outputs.append((panel, row, group, group + 1))
                    elif group > prefix:
                        outputs.append((panel, row, group, group + 1))
                    elif prefix == groups and group == groups - 1:
                        outputs.append((panel, row, 0, groups))
                elif mode == "fp32-compact":
                    if group == prefix - 1:
                        outputs.append((panel, row, 0, prefix))
                    elif group >= prefix:
                        outputs.append((panel, row, group, group + 1))
                else:
                    raise ValueError("explicit declared return mode required")
                result.append((row, update, outputs))
    return result


def simulate(inputs, *, offered, updates, capacity, trace=False, header_bytes=0, control_bytes=8):
    assert offered >= 1 and updates >= 1 and capacity >= 1 and header_bytes >= 0 and control_bytes >= 1
    fifo, pending = deque(), deque()
    cursor, tick, emitted, update_count = 0, 0, 0, 0
    blocked, hazard, update_stall = 0, 0, 0
    peak_fifo, peak_pending = 0, 0
    events = []
    header_remaining, header_wait = 0, 0
    checks = hashlib.sha256()
    while cursor < len(inputs) or fifo or pending:
        sent = []
        if fifo:
            if header_remaining == 0:
                header_remaining = header_bytes
            header_remaining = max(0, header_remaining - control_bytes)
            if header_remaining == 0:
                sent = [fifo.popleft()]
            else:
                header_wait += 1
        for packet in sent:
            checks.update(json.dumps(packet, separators=(",", ":")).encode() + b"\n")
        emitted += len(sent)
        accepted = []
        queued = []
        while pending and len(fifo) < capacity:
            packet = pending.popleft()
            fifo.append(packet)
            queued.append(packet)
        active_rows, used = set(), 0
        for _ in range(offered):
            if pending:
                blocked += 1
                break
            if cursor == len(inputs):
                break
            row, needed, outputs = inputs[cursor]
            if needed and used == updates:
                update_stall += 1
                break
            if needed and row in active_rows:
                hazard += 1
                break
            if needed:
                active_rows.add(row)
                used += 1
                update_count += 1
            accepted.append(cursor)
            cursor += 1
            pending.extend(outputs)
            peak_pending = max(peak_pending, len(pending))
            while pending and len(fifo) < capacity:
                packet = pending.popleft()
                fifo.append(packet)
                queued.append(packet)
            peak_fifo = max(peak_fifo, len(fifo))
        assert len(fifo) <= capacity and len(pending) <= 2
        assert len(active_rows) <= updates
        if trace:
            events.append(dict(tick=tick, sent=sent, accepted=accepted, enqueued=queued,
                               queued=len(fifo), pending=len(pending), header_remaining=header_remaining))
        tick += 1
        assert tick <= (4 + 2 * ((header_bytes + control_bytes - 1) // control_bytes)) * len(inputs) + 32
    expected = sum(len(item[2]) for item in inputs)
    assert emitted == expected and cursor == len(inputs)
    record = dict(opportunities=tick, received=cursor, returns=emitted,
                  update_events=update_count, maximum_fifo=peak_fifo,
                  maximum_pending=peak_pending, output_backpressure_ticks=blocked,
                  row_hazard_ticks=hazard, update_capacity_ticks=update_stall,
                  output_order_sha256=checks.hexdigest(), header_bytes_per_packet=header_bytes, control_bytes_per_opportunity=control_bytes, header_wait_opportunities=header_wait)
    if trace:
        record["trace"] = events
    return record
