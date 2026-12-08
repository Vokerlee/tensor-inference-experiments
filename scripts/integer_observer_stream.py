"""Finite prepared-code observer with explicit feedback contexts and read ports.

A single L-byte source read feeds L independent lookup lanes and a pipelined
three-field balanced tree. Each active K<=256 group owns one accumulator context.
Groups are interleaved round-robin; default reuse waits for the last write.
An opt-in stronger control carries group tags and initializes the next group
while old operations remain in flight; symbolic prefix ownership is audited.
All input groups already reside in a fixed256-byte-slot source bank. Preparing
or filling that bank, quantization and all subsequent decisions are outside.
Service opportunities here are not target clock cycles or energy estimates.
"""

from dataclasses import asdict, dataclass
import hashlib
import json


@dataclass(frozen=True)
class Contract:
    lanes: int = 32
    contexts: int = 4
    lookup_latency: int = 1
    adder_latency: int = 1
    same_tick_forwarding: bool = True
    early_reuse: bool = False

    def __post_init__(self):
        if (
            type(self.lanes) is not int
            or not 1 <= self.lanes <= 256
            or self.lanes & (self.lanes - 1)
            or any(
                type(value) is not int or value < 1
                for value in (self.contexts, self.lookup_latency, self.adder_latency)
            )
            or type(self.same_tick_forwarding) is not bool
            or type(self.early_reuse) is not bool
        ):
            raise ValueError(
                "power-of-two lanes1..256 and positive bounded service required"
            )

    @property
    def front_latency(self):
        return self.lookup_latency + (self.lanes.bit_length() - 1) * self.adder_latency


def reservations(lengths, contract):
    """Explicit staged graph inventory, not minimum state or mapped area."""
    c = contract
    tag = max(1, (c.contexts - 1).bit_length())
    identity = max(1, (len(lengths) - 1).bit_length())
    depth = c.lanes.bit_length() - 1
    tree_bits = sum(
        (c.lanes >> level) * (26 + 3 * level) * c.adder_latency
        for level in range(1, depth + 1)
    )
    result = dict(
        logical_lookup_contents_bits=c.lanes * 1980,
        joint_table_control_contents_bits=c.lanes * 256 * 26,
        source_code_fixed_slot_bytes=len(lengths) * 256,
        source_exponent_bytes=len(lengths) * 2,
        final_summary_bytes=len(lengths) * 9,
        context_accumulator_bits=c.contexts * 50,
        context_tag_counter_bits=c.contexts * (identity + 9 + 9 + 2),
        round_robin_cursor_bits=tag,
        lookup_pipeline_field_bits=c.lanes * 26 * c.lookup_latency,
        reduction_pipeline_field_bits=tree_bits,
        front_pipeline_tag_bits=(tag + 3) * c.front_latency,
        accumulator_pipeline_bits=(50 + tag + 3) * c.adder_latency,
        instantiated_tree_adders=3 * (c.lanes - 1),
        instantiated_accumulator_adders=3,
        source_read_ports=1,
        source_read_width_bytes=c.lanes,
        context_register_read_ports=1,
        context_register_write_ports=1,
        summary_write_ports=1,
        summary_write_width_bytes=9,
    )
    if c.early_reuse:
        # A reused descriptor no longer identifies older in-flight results.
        result["early_reuse_group_tag_bits"] = identity * (
            c.front_latency + c.adder_latency
        )
    return result


def event_digest(events):
    return hashlib.sha256(
        json.dumps(events, separators=(",", ":")).encode()
    ).hexdigest()


def schedule(lengths, contract):
    """Deterministic bounded round-robin trace, not an optimal scheduler."""
    lengths = tuple(lengths)
    if not lengths or any(
        type(value) is not int or not 1 <= value <= 256 for value in lengths
    ):
        raise ValueError("nonempty valid K-group lengths1..256 required")
    c = contract
    # Each tuple is [group, next valid offset, last accumulator write].
    slots = [None] * c.contexts
    next_group = cursor = now = 0
    complete = [None] * len(lengths)
    remaining = len(lengths)
    events = []
    while remaining:
        for index, slot in enumerate(slots):
            if slot is not None and slot[1] == lengths[slot[0]] and slot[2] <= now:
                slots[index] = slot = None
            if slot is None and next_group < len(lengths):
                slots[index] = [next_group, 0, 0]
                next_group += 1
        possible = []
        for index, slot in enumerate(slots):
            if slot is None:
                continue
            group, offset, written = slot
            if offset == lengths[group]:
                possible.append((written, index, False))
            else:
                gap = int(not c.same_tick_forwarding) if offset else 0
                possible.append(
                    (max(now, written + gap - c.front_latency), index, True)
                )
        active = [
            index for ready, index, pending in possible if pending and ready <= now
        ]
        if not active:
            future = [ready for ready, _, _ in possible if ready > now]
            if not future:
                raise RuntimeError("no future observer progress")
            now = min(future)
            continue
        index = min(active, key=lambda value: (value - cursor) % c.contexts)
        group, offset, _ = slots[index]
        count = min(c.lanes, lengths[group] - offset)
        partial = now + c.front_latency
        written = partial + c.adder_latency
        last = offset + count == lengths[group]
        # [group,context,issue,offset,valid lanes,partial ready,write ready].
        events.append([group, index, now, offset, count, partial, written])
        slots[index] = [group, offset + count, written]
        if last:
            complete[group] = written
            remaining -= 1
            if c.early_reuse:
                # The next first partial initializes without reading the old
                # state. Older reads/writes stay ordered in the pipeline.
                slots[index] = None
        cursor = (index + 1) % c.contexts
        now += 1
    chunks = len(events)
    totals = dict(
        groups=len(lengths),
        valid_codes=sum(lengths),
        issued_reads=chunks,
        source_read_word_bytes=chunks * c.lanes,
        masked_tail_lanes=chunks * c.lanes - sum(lengths),
        scalar_tree_additions=3 * (sum(lengths) - chunks),
        scalar_accumulator_additions=3 * (chunks - len(lengths)),
        first_issue=events[0][2],
        last_issue=events[-1][2],
        finish=max(complete),
        idle_before_last_issue=events[-1][2] + 1 - chunks,
    )
    return dict(
        contract=asdict(c),
        lengths=list(lengths),
        totals=totals,
        reservations=reservations(lengths, c),
        group_ready=complete,
        events=events,
        events_sha256=event_digest(events),
    )
