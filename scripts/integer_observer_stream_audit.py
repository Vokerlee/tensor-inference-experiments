"""Independent clock-step replay of the prepared-code observer contract.

No producer scheduler, reservations builder or lookup observer is imported.
Only this declared read/tree/feedback graph is checked, not hardware mapping
or the source quantizer, memory-bank refill, controller or full network.
"""

import hashlib
import json


def reference_events(lengths, contract):
    lanes, contexts = contract["lanes"], contract["contexts"]
    latency = contract["adder_latency"]
    front = contract["lookup_latency"] + (lanes.bit_length() - 1) * latency
    occupied = {}
    incoming = iter(enumerate(lengths))
    finished = 0
    tick = cursor = 0
    events, ready = [], [None] * len(lengths)
    while finished < len(lengths):
        for context in range(contexts):
            slot = occupied.get(context)
            if (
                slot is not None
                and slot["offset"] == lengths[slot["group"]]
                and slot["written"] <= tick
            ):
                del occupied[context]
            if context not in occupied:
                group = next(incoming, None)
                if group is not None:
                    occupied[context] = dict(group=group[0], offset=0, written=0)
        winner = None
        for distance in range(contexts):
            context = (cursor + distance) % contexts
            slot = occupied.get(context)
            if slot is None or slot["offset"] == lengths[slot["group"]]:
                continue
            gap = int(bool(slot["offset"]) and not contract["same_tick_forwarding"])
            if tick + front >= slot["written"] + gap:
                winner = context
                break
        if winner is not None:
            slot = occupied[winner]
            group, offset = slot["group"], slot["offset"]
            count = min(lanes, lengths[group] - offset)
            written = tick + front + latency
            events.append([group, winner, tick, offset, count, tick + front, written])
            slot.update(offset=offset + count, written=written)
            if slot["offset"] == lengths[group]:
                ready[group] = written
                finished += 1
                if contract.get("early_reuse", False):
                    del occupied[winner]
            cursor = (winner + 1) % contexts
        tick += 1
    return events, ready


def inventory(lengths, contract):
    lanes, contexts = contract["lanes"], contract["contexts"]
    latency = contract["adder_latency"]
    depth = lanes.bit_length() - 1
    tag = max(1, (contexts - 1).bit_length())
    front = contract["lookup_latency"] + depth * latency
    registers = 0
    for level in range(1, depth + 1):
        terms = 2**level
        widths = sum((peak * terms).bit_length() for peak in (16129, 225, 9))
        registers += (lanes // terms) * widths * latency
    result = dict(
        logical_lookup_contents_bits=lanes * (128 * 14 + 16 * 7 + 8 * 8 + 4 * 3),
        joint_table_control_contents_bits=lanes * 256 * 26,
        source_code_fixed_slot_bytes=256 * len(lengths),
        source_exponent_bytes=2 * len(lengths),
        final_summary_bytes=9 * len(lengths),
        context_accumulator_bits=contexts * (22 + 16 + 12),
        context_tag_counter_bits=contexts
        * (max(1, (len(lengths) - 1).bit_length()) + 20),
        round_robin_cursor_bits=tag,
        lookup_pipeline_field_bits=lanes * (14 + 8 + 4) * contract["lookup_latency"],
        reduction_pipeline_field_bits=registers,
        front_pipeline_tag_bits=(tag + 3) * front,
        accumulator_pipeline_bits=(22 + 16 + 12 + tag + 3) * latency,
        instantiated_tree_adders=3 * (lanes - 1),
        instantiated_accumulator_adders=3,
        source_read_ports=1,
        source_read_width_bytes=lanes,
        context_register_read_ports=1,
        context_register_write_ports=1,
        summary_write_ports=1,
        summary_write_width_bytes=9,
    )
    if contract.get("early_reuse", False):
        result["early_reuse_group_tag_bits"] = max(
            1, (len(lengths) - 1).bit_length()
        ) * (front + latency)
    return result


def check_register_lifetimes(events, lengths):
    """Check every pipelined read/write using symbolic group/prefix ownership.

    First partials initialize without reading the old context. Writes precede
    same-tick reads, implementing the declared forwarding option. No value
    cancellation or floating arithmetic is assumed by this prefix proof.
    """
    actions = []
    for event in events:
        actions.append((event[5], 1, event))
        actions.append((event[6], 0, event))
    state = {}
    completed = set()
    for _, action, event in sorted(actions):
        group, context, _, offset, count, _, _ = event
        if action:
            if offset:
                assert state.get(context) == (group, offset)
        else:
            state[context] = (group, offset + count)
            if offset + count == lengths[group]:
                assert group not in completed
                completed.add(group)
    assert completed == set(range(len(lengths)))


def audit(trace, lengths):
    c = trace["contract"]
    events, ready = reference_events(lengths, c)
    checksum = hashlib.sha256(
        json.dumps(events, separators=(",", ":")).encode()
    ).hexdigest()
    assert trace["events_sha256"] == checksum
    if "events" in trace:
        assert trace["events"] == events
    if "group_ready" in trace:
        assert trace["group_ready"] == ready
    if "lengths" in trace:
        assert trace["lengths"] == lengths
    chunks = sum((length + c["lanes"] - 1) // c["lanes"] for length in lengths)
    expected = dict(
        groups=len(lengths),
        valid_codes=sum(lengths),
        issued_reads=chunks,
        source_read_word_bytes=chunks * c["lanes"],
        masked_tail_lanes=chunks * c["lanes"] - sum(lengths),
        scalar_tree_additions=3 * (sum(lengths) - chunks),
        scalar_accumulator_additions=3 * (chunks - len(lengths)),
        first_issue=0,
        last_issue=events[-1][2],
        finish=max(ready),
        idle_before_last_issue=events[-1][2] + 1 - chunks,
    )
    assert trace["totals"] == expected
    assert trace["reservations"] == inventory(lengths, c)
    check_register_lifetimes(events, lengths)
    return dict(groups=len(lengths), events=len(events), finish=max(ready))
