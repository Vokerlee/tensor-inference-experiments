"""Constructive receiver schedule for a declared dedicated-inverse option.

Ticks are abstract vector service units, NOT target cycles. Matrix issue,
old-partial reads and final writes each sustain one vector per tick on separate
resources; a common epilogue pipeline has fixed latency and unit throughput.
Inverse operations use a separate pipelined lane pool with explicit latency.
All group/panel epochs drain. Operands/modes are already prepared. No banks,
encoder, SRAM energy, area, source stalls or actual hardware clock are modeled.
"""

from dataclasses import dataclass
import hashlib
import json

from spatial_inverse_program import InverseProgram, compile_inverse


@dataclass(frozen=True)
class Contract:
    product_latency: int = 128
    partial_latency: int = 2
    weight_setup: int = 0
    inverse_lanes: int = 4
    inverse_latency: int = 1
    buffers: int = 2

    def __post_init__(self):
        for name in (
            "product_latency",
            "partial_latency",
            "weight_setup",
            "inverse_lanes",
            "inverse_latency",
            "buffers",
        ):
            value = getattr(self, name)
            lower = 0 if name in ("product_latency", "weight_setup") else 1
            if type(value) is not int or value < lower:
                raise ValueError(
                    "nonnegative latencies/setup and positive lanes/buffers required"
                )
        if self.partial_latency < 2:
            raise ValueError(
                "partial latency must include old-state read and arithmetic"
            )


def list_schedule(program, release, *, earliest, lanes, latency=1):
    """Work-conserving local list schedule; no optimality claim."""
    ready = {0: 0, **release}
    pending = set(range(len(program.operations)))
    events = []
    tick = earliest
    while pending:
        eligible, future = [], []
        for index in sorted(pending):
            op = program.operations[index]
            deps = (abs(op.left), abs(op.right))
            if all(key in ready for key in deps):
                time = max(ready[key] for key in deps)
                (eligible if time <= tick else future).append(
                    index if time <= tick else time
                )
        if not eligible:
            if not future:
                raise ValueError("inverse program has an unresolved dependency")
            tick = max(tick, min(future))
            continue
        for index in eligible[:lanes]:
            identity = program.size**2 + index + 1
            ready[identity] = tick + latency
            events.append((identity, tick, tick + latency))
            pending.remove(index)
        tick += 1
    return ready, events


def receiver(
    masks,
    *,
    size,
    edge_rows,
    groups,
    contract,
    inverse=True,
    fold_normalization=False,
    trace=False
):
    """One N128 panel, K-major reuse, dense-index partial state and final scatter.

    Each block owns disjoint original spatial addresses. Final writes wait until
    ALL its previous coefficient partials have been consumed. This avoids an
    unsafe globally-compacted-state expansion into unread future state.
    Buffers reserve every intermediate register, a loose constructive bound.
    """
    if (
        size not in (2, 4, 8)
        or type(edge_rows) is not int
        or edge_rows < 0
        or type(groups) is not int
        or groups < 1
    ):
        raise ValueError(
            "bounded blocks, real edge count and positive K groups required"
        )
    masks = tuple(int(mask) for mask in masks)
    rows = len(masks) * size**2 + edge_rows
    if rows < 1:
        raise ValueError("nonempty receiver required")
    for mask in masks:
        compile_inverse(size, mask)  # Validate even the bypass option.
    retained = sum(mask.bit_count() for mask in masks) + edge_rows
    c = contract
    nonterminal = (groups - 1) * (
        c.weight_setup + retained + c.product_latency + c.partial_latency + 1
    )
    issue = nonterminal + c.weight_setup
    inverse_free = output = issue
    free = [issue] * c.buffers
    slots, witness, digest = [], [], hashlib.sha256()
    adds = halves = 0
    source_packets = [(size, mask) for mask in masks] + [(1, 1)] * edge_rows
    for index, (block, mask) in enumerate(source_packets):
        count = block**2
        active = [row for row in range(count) if mask & (1 << row)]
        program = (
            compile_inverse(block, mask, fold_normalization)
            if inverse and block > 1
            else InverseProgram(
                block,
                mask,
                (),
                tuple(row + 1 if row in active else 0 for row in range(count)),
            )
        )
        slot = index % c.buffers
        # Reserve a future arrival slot, issuing only early enough to meet it.
        # Known current-layer modes permit this reservation; no future data
        # value is inspected. Internal matrix pipeline/tag state is additional.
        arrival = max(issue + c.product_latency + c.partial_latency, free[slot])
        begin = arrival - c.product_latency - c.partial_latency
        release = {row + 1: arrival + ordinal + 1 for ordinal, row in enumerate(active)}
        barrier = max(release.values(), default=arrival)
        ready, operations = list_schedule(
            program,
            release,
            earliest=inverse_free,
            lanes=c.inverse_lanes,
            latency=c.inverse_latency,
        )
        if operations:
            inverse_free = max(event[2] for event in operations)
        writes = []
        for signal in program.outputs:
            # One bias/output pipeline stage, common to dense and candidate.
            output = max(output, barrier, ready[abs(signal)] + 1)
            writes.append(output)
            output += 1
        record = dict(
            index=index,
            size=block,
            mask=mask,
            slot=slot,
            slot_available=free[slot],
            arrival=arrival,
            issue_begin=begin,
            issue_end=begin + len(active),
            releases=release,
            read_barrier=barrier,
            operations=operations,
            writes=writes,
            end=output,
            register_vectors=program.register_upper_bound,
        )
        digest.update((json.dumps(record, sort_keys=True) + "\n").encode())
        if trace:
            witness.append(record)
        slots.append(program.register_upper_bound)
        free[slot], issue = output, begin + len(active)
        adds += program.adds
        halves += program.halves
    dense = (
        groups * (c.weight_setup + rows + c.product_latency + c.partial_latency + 1) + 1
    )
    return dict(
        schedule_ticks=output,
        dense_pipeline_ticks=dense,
        rows=rows,
        retained_rows=retained,
        k_groups=groups,
        matrix_issues=groups * retained,
        weight_programming_events=groups,
        dense_index_partial_state_vectors=rows,
        inverse_register_upper_bound_vectors=sum(
            sorted(slots, reverse=True)[: c.buffers]
        ),
        inverse_adds=adds,
        inverse_halves=halves,
        nonterminal_result_reads=(groups - 1) * retained,
        nonterminal_result_writes=(groups - 1) * retained,
        final_result_writes=rows,
        schedule_sha256=digest.hexdigest(),
        packets=witness,
    )
