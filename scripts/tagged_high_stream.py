"""HIGH-before-LOW stream with fixed-latency tags and explicit RESULT ports.

Slots are abstract scheduling units, not chip clocks. Source readiness includes
any preparation completed upstream. Both direct and reference controls use the
same FIFO-free dataflow and fixed postprocessing pipeline. Sparse seeds, shared
ARG arbitration, observer circuits and physical energy are outside this model.
"""

from dataclasses import asdict, dataclass
from math import ceil

NO_REFERENCE = 65535


@dataclass(frozen=True)
class Contract:
    source_period: int = 2
    array_latency: int = 128
    join_interval: int = 1
    retirement_delay: int = 3
    result_port: str = "1rw"
    previous_partial: bool = True

    def __post_init__(self):
        if (
            any(
                type(value) is not int or value < 1
                for value in (
                    self.source_period,
                    self.array_latency,
                    self.join_interval,
                    self.retirement_delay,
                )
            )
            or self.result_port not in ("1rw", "1r1w")
            or type(self.previous_partial) is not bool
        ):
            raise ValueError("positive slot counts and a declared RESULT port required")

    @property
    def phase_padding(self):
        return int(
            self.result_port == "1rw"
            and self.previous_partial
            and self.retirement_delay % 2 == 0
        )

    @property
    def write_delay(self):
        return self.retirement_delay + self.phase_padding


@dataclass(frozen=True)
class Packet:
    issue: int
    row: int
    high: bool
    zero_high: bool = False


@dataclass(frozen=True)
class Stream:
    contract: Contract
    references: tuple
    reuse: bool
    packets: tuple
    reads: tuple
    writes: tuple
    phase: int | None
    summary: dict


def checked_references(references):
    references = tuple(references)
    if not 1 <= len(references) <= 128:
        raise ValueError("one M1..128 context required")
    previous = None
    for row, reference in enumerate(references):
        if type(reference) is not int:
            raise ValueError("integer references required")
        if reference == NO_REFERENCE:
            continue
        if reference == row:
            previous = row
        elif previous is None or reference != previous:
            raise ValueError("references must name the last nonzero seed")
    return references


def ready_slot(row, contract):
    # The final source beat makes a row ready. Initial source service is paid.
    return (row + 1) * contract.source_period - 1


def schedule(references, contract=Contract(), *, reuse=True):
    references = checked_references(references)
    if type(reuse) is not bool or not isinstance(contract, Contract):
        raise ValueError("explicit stream contract and boolean reuse required")
    packets, reads, writes = [], [], []
    next_issue, previous_low, phase = 0, None, None
    shared = contract.result_port == "1rw" and contract.previous_partial
    for row, reference in enumerate(references):
        current = max(next_issue, ready_slot(row, contract))
        seed = reference != NO_REFERENCE and (not reuse or reference == row)
        if seed:
            packets.append(Packet(current, row, True))
            current += 1
        if previous_low is not None:
            current = max(current, previous_low + contract.join_interval)
        if shared:
            if phase is None:
                phase = current % 2
            current += (phase - current) % 2
        packets.append(Packet(current, row, False, reference == NO_REFERENCE))
        acceptance = current + contract.array_latency
        if contract.previous_partial:
            reads.append((acceptance, row))
        writes.append((acceptance + contract.write_delay, row))
        previous_low, next_issue = current, current + 1

    low_slots = [packet.issue for packet in packets if not packet.high]
    # Half-open source lifetimes include the LOW issue slot. This is a ready
    # source reservation, not a LOW/HIGH numeric product FIFO.
    source_events = {}
    for row, slot in enumerate(low_slots):
        for time, change in ((ready_slot(row, contract), 1), (slot + 1, -1)):
            source_events[time] = source_events.get(time, 0) + change
    live, peak = 0, 0
    for time in sorted(source_events):
        live += source_events[time]
        peak = max(peak, live)
    pending = ceil(contract.write_delay / contract.join_interval)
    summary = dict(
        rows=len(references),
        high_array_packets=sum(packet.high for packet in packets),
        low_array_packets=len(references),
        total_array_packets=len(packets),
        issue_span_slots=packets[-1].issue + 1,
        isolated_context_finish_slots=writes[-1][0] + 1,
        old_partial_read_frames=len(reads),
        new_partial_write_frames=len(writes),
        intermediate_result_read_frames=0,
        intermediate_result_write_frames=0,
        pending_numeric_fifo_bytes=0,
        high_operand_reservation_bytes=512,
        phase_padding_slots=contract.phase_padding,
        delayed_valid_mode_tag_bits=2 * contract.array_latency,
        row_metadata_reservation_bytes=8 * len(references),
        source_history_bytes=33 if reuse else 0,
        peak_ready_source_rows=peak,
        raw_ready_source_reservation_bytes=512 * peak,
        encoded_ready_source_reservation_bytes=(256 + 32 + 8) * peak,
        # Conservative reservation envelope, not synthesized register area:
        # two vector lanes per in-flight row (contribution and optional C).
        postprocessor_vector_slot_envelope=pending
        * (1 + int(contract.previous_partial)),
        postprocessor_vector_bytes_envelope=512
        * pending
        * (1 + int(contract.previous_partial)),
    )
    return Stream(
        contract,
        references,
        reuse,
        tuple(packets),
        tuple(reads),
        tuple(writes),
        phase,
        summary,
    )


def audit(stream):
    """Replay calendars independently; reject collisions, stale H and bad tags."""
    contract = stream.contract
    references = checked_references(stream.references)
    arrival = {}
    low_acceptances = {}
    current_seed = None
    high_count = 0
    for packet in stream.packets:
        if packet.issue < ready_slot(packet.row, contract):
            raise ValueError("source read before row readiness")
        time = packet.issue + contract.array_latency
        if time in arrival:
            raise ValueError("array issue/output collision")
        arrival[time] = packet
    for time in sorted(arrival):
        packet = arrival[time]
        if packet.high:
            if packet.zero_high or references[packet.row] == NO_REFERENCE:
                raise ValueError("invalid HIGH seed")
            current_seed = packet.row
            high_count += 1
            continue
        if packet.row in low_acceptances:
            raise ValueError("duplicate LOW output")
        low_acceptances[packet.row] = time
        expected_seed = references[packet.row] if stream.reuse else packet.row
        if references[packet.row] == NO_REFERENCE:
            if not packet.zero_high:
                raise ValueError("zero-HIGH row must bypass without clearing H")
        elif packet.zero_high or current_seed != expected_seed:
            raise ValueError("LOW samples the wrong HIGH operand")
    if list(low_acceptances) != list(range(len(references))):
        raise ValueError("LOW outputs are missing or out of row order")
    times = list(low_acceptances.values())
    if any(b - a < contract.join_interval for a, b in zip(times, times[1:])):
        raise ValueError("postprocessing initiation interval violated")
    reads = dict(stream.reads)
    writes = dict(stream.writes)
    if len(reads) != len(stream.reads) or len(writes) != len(stream.writes):
        raise ValueError("same-lane RESULT collision")
    expected_reads = (
        {time: row for row, time in low_acceptances.items()}
        if contract.previous_partial
        else {}
    )
    expected_writes = {
        time + contract.write_delay: row for row, time in low_acceptances.items()
    }
    if reads != expected_reads or writes != expected_writes:
        raise ValueError("incorrect output-partial address or retirement time")
    if contract.result_port == "1rw" and set(reads) & set(writes):
        raise ValueError("shared RESULT read/write collision")
    # Check source occupancy using an independent interval scan at ready times.
    peak = max(
        sum(
            ready_slot(other, contract)
            <= ready_slot(row, contract)
            <= low_acceptances[other] - contract.array_latency
            for other in range(len(references))
        )
        for row in range(len(references))
    )
    if peak != stream.summary["peak_ready_source_rows"]:
        raise ValueError("source reservation mismatch")
    if high_count + len(references) != stream.summary["total_array_packets"]:
        raise ValueError("packet count mismatch")
    return dict(
        calendar_and_tag_replay_exact=True,
        port_transactions=len(reads) + len(writes),
        low_outputs=len(low_acceptances),
        high_seeds=high_count,
    )


def describe(stream):
    return dict(
        contract=asdict(stream.contract),
        **stream.summary,
        audit=audit(stream),
    )
