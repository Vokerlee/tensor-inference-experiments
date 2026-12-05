"""Finite word-service contracts for live code/scale placement.

A proposed cell contains128 INT8 values (64 packed16-bit words) and one16-bit
scale. There are128 independently addressed single-write/single-read banks.
Write and preloaded-read experiments are separate, not a simultaneous pipeline.
No quantizer, arithmetic, physical routing, energy or chip clocks are modeled.
"""

from collections import Counter, deque
from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Format:
    cells: int
    layout: str = "inline"

    def __post_init__(self):
        if self.cells < 1 or self.layout not in ("inline", "planar", "swizzled"):
            raise ValueError("positive cell count and supported layout required")

    @property
    def logical_words(self):
        return 65 * self.cells

    @property
    def reserved_words(self):
        if self.layout == "swizzled":
            return ceil(self.cells * 64 / 128) * 128 + ceil(self.cells / 128) * 128
        return self.logical_words

    def physical(self, word):
        if not 0 <= word < self.logical_words:
            raise ValueError("logical source word outside allocation")
        cell, lane = divmod(word, 65)
        if self.layout == "inline":
            return word
        if lane < 64:
            return cell * 64 + lane
        if self.layout == "planar":
            return self.cells * 64 + cell
        base = ceil(self.cells * 64 / 128) * 128
        # A fixed permutation: scales use the bank half opposite their codes.
        bank = (1 - cell % 2) * 64 + (cell // 2) % 64
        return base + (cell // 128) * 128 + bank


@dataclass(frozen=True)
class Writer:
    words_per_phase: int = 65
    producer_period: int = 1
    ingress_cells: int = 2
    policy: str = "immediate"

    def __post_init__(self):
        if (
            not 64 <= self.words_per_phase <= 128
            or min(self.producer_period, self.ingress_cells) < 1
            or self.policy not in ("immediate", "deferred")
        ):
            raise ValueError("supported bus, finite ingress and writer policy required")


def write_cells(format, contract):
    """Produce each code cell atomically; retain at most one unwritten scale.

    Immediate policy finishes the previous cell before starting another.
    Deferred policy attempts to co-issue a pending scale with the next cell.
    If its one-entry register cannot retain the resulting scale, it drains the
    older scale alone. Arrival holds its cell under backpressure; no drops.
    A committed word becomes visible only after its declared phase.
    """
    ingress = deque()
    next_cell = 0
    pending = None
    trace = []
    completed = set()
    committed = set()
    producer_stalls = ingress_peak = pending_peak = 0
    while len(completed) < format.cells:
        phase = len(trace)
        accepted = None
        if next_cell < format.cells and phase >= next_cell * contract.producer_period:
            if len(ingress) < contract.ingress_cells:
                accepted = next_cell
                ingress.append(next_cell)
                next_cell += 1
            else:
                producer_stalls += 1
        ingress_peak = max(ingress_peak, len(ingress))
        started = None
        words = []
        remaining = [] if pending is None else [pending]
        if ingress and (pending is None or contract.policy == "deferred"):
            candidate = ingress[0]
            codes = list(range(candidate * 65, candidate * 65 + 64))
            banks = {format.physical(w) % 128 for w in codes}
            assert len(banks) == 64
            chosen = list(codes)
            remaining = []
            headers = ([] if pending is None else [pending]) + [candidate * 65 + 64]
            for header in headers:
                bank = format.physical(header) % 128
                if bank not in banks and len(chosen) < contract.words_per_phase:
                    banks.add(bank)
                    chosen.append(header)
                else:
                    remaining.append(header)
            if len(remaining) <= 1:
                words = chosen
                started = ingress.popleft()
            else:
                # The attempted cell stays in ingress; no speculative write.
                words = [pending]
                remaining = []
        elif pending is not None:
            words = [pending]
            remaining = []
        pending = remaining[0] if remaining else None
        pending_peak = max(pending_peak, int(pending is not None))
        assert not committed.intersection(words)
        committed.update(words)
        finished = []
        for cell in {w // 65 for w in words}:
            if cell not in completed and all(
                cell * 65 + j in committed for j in range(65)
            ):
                completed.add(cell)
                finished.append(cell)
        trace.append(
            dict(
                accepted=accepted,
                started=started,
                writes=[[w, format.physical(w)] for w in words],
                completed=sorted(finished),
                pending=pending,
                ingress=list(ingress),
            )
        )
        if phase > format.cells * (contract.producer_period + 4) + 10:
            raise RuntimeError(
                "writer did not drain within conservative progress bound"
            )
    assert not ingress and pending is None and len(committed) == format.logical_words
    return dict(
        phases=len(trace),
        writes=len(committed),
        producer_stalls=producer_stalls,
        ingress_peak=ingress_peak,
        pending_peak=pending_peak,
        reserved_words=format.reserved_words,
        padding_words=format.reserved_words - format.logical_words,
        trace=trace,
    )


def read_pair(format, first_cell, *, cached_scales=False, words_per_phase=128):
    """Read an adjacent source-cell pair from already committed memory.

    Cached scales are a charged-elsewhere diagnostic precondition, not free
    metadata. Routing/reassembly storage and cache service are outside scope.
    A final single cell is allowed, with no reads for its virtual zero partner.
    """
    if not 0 <= first_cell < format.cells or not 1 <= words_per_phase <= 128:
        raise ValueError("valid cell and finite read bus required")
    cells = range(first_cell, min(first_cell + 2, format.cells))
    requested = [
        cell * 65 + lane
        for cell in cells
        for lane in range(64 if cached_scales else 65)
    ]
    pending = list(requested)
    trace = []
    while pending:
        banks = set()
        chosen, remaining = [], []
        for word in pending:
            bank = format.physical(word) % 128
            if bank not in banks and len(chosen) < words_per_phase:
                chosen.append([word, format.physical(word)])
                banks.add(bank)
            else:
                remaining.append(word)
        trace.append(chosen)
        pending = remaining
    counts = Counter(format.physical(w) % 128 for w in requested)
    lower_bound = max(ceil(len(requested) / words_per_phase), max(counts.values()))
    return dict(
        first_cell=first_cell,
        cached_scales=cached_scales,
        words_per_phase=words_per_phase,
        phases=len(trace),
        reads=len(requested),
        simple_lower_bound=lower_bound,
        trace=trace,
    )


def read_cohort(format, *, packet_slots=2, cached_scales=False):
    """Gather concurrent packets from a preloaded cohort with finite storage.

    Each slot reserves130 16-bit words. Ordered retirement sees only earlier
    reads, at most one packet per phase. Routing, masks and cached-scale service
    are unpriced. This does not execute a concurrent writer or matrix unit.
    """
    if packet_slots < 1:
        raise ValueError("finite positive packet capacity required")
    requests = [
        [
            cell * 65 + lane
            for cell in range(first, min(first + 2, format.cells))
            for lane in range(64 if cached_scales else 65)
        ]
        for first in range(0, format.cells, 2)
    ]
    remaining = [list(words) for words in requests]
    resident = deque()
    next_packet = retired = 0
    trace = []
    inflight_peak = staged_peak = 0
    while retired < len(requests):
        delivered = None
        if resident and not remaining[resident[0]]:
            delivered = resident.popleft()
            retired += 1
        admitted = []
        while next_packet < len(requests) and len(resident) < packet_slots:
            admitted.append(next_packet)
            resident.append(next_packet)
            next_packet += 1
        inflight_peak = max(inflight_peak, len(resident))
        banks, reads = set(), []
        for packet in resident:
            later = []
            for word in remaining[packet]:
                physical = format.physical(word)
                bank = physical % 128
                if bank not in banks and len(reads) < 128:
                    reads.append([packet, word, physical])
                    banks.add(bank)
                else:
                    later.append(word)
            remaining[packet] = later
        staged = sum(len(requests[p]) - len(remaining[p]) for p in resident)
        staged_peak = max(staged_peak, staged)
        trace.append(
            dict(admitted=admitted, retired=delivered, reads=reads, staged_words=staged)
        )
    all_words = [w for packet in requests for w in packet]
    loads = Counter(format.physical(w) % 128 for w in all_words)
    return dict(
        packet_slots=packet_slots,
        cached_scales=cached_scales,
        packets=len(requests),
        phases=len(trace),
        reads=len(all_words),
        reserved_packet_words=130 * packet_slots,
        inflight_peak=inflight_peak,
        staged_words_peak=staged_peak,
        read_service_lower_bound=max(ceil(len(all_words) / 128), max(loads.values())),
        trace=trace,
    )
