"""Earliest fixed-order convolution service with independent bank prefetch."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import product

from conv_bank_deadlines import SUPPORT
from conv_circular_feeder import place_reads
from paired_convolution_lowering import OUTPUT
from spatial_receiver_issue_floor import ceil_ratio, dependencies


@dataclass(frozen=True)
class Operand:
    words: tuple
    coordinate: tuple[int, int]
    lanes: int


@dataclass(frozen=True)
class Ring:
    pitch: int
    channels: int
    rows_per_bank: int
    banks: int
    write_width: int
    write_gap: int
    shared_port: bool

    def position(self, word):
        y, x, c = word
        packed = (y * self.pitch + x) * self.channels + c
        packet, lane = divmod(packed, self.write_width)
        return packet, (packet * self.write_width + lane) % self.banks

    def window(self, word):
        packet, bank = self.position(word)
        release = packet * self.write_gap + 1
        recycle = self.rows_per_bank * (self.banks // self.write_width)
        return bank, release, (packet + recycle) * self.write_gap

    def can_read(self, bank, tick):
        write_packet, offset = divmod(tick, self.write_gap)
        return (not self.shared_port or offset != 0
                or write_packet % (self.banks // self.write_width) != bank // self.write_width)


def direct_operands(sites, channels, width, order):
    entries = []
    for y, x in sites:
        words = tuple((y + dy, x + dx, c) for dy, dx, c in product(range(3), range(3), range(channels)))
        entries.extend((part, Operand(words[i:i + width], (y, x), len(words[i:i + width])))
                       for part, i in enumerate(range(0, len(words), width)))
    if order == "interleave":
        entries.sort(key=lambda item: (item[0], item[1].coordinate))
    return tuple(op for _, op in entries)


def winograd_operands(sites, channels, width, order):
    remaining = set(dependencies(sites))
    planes = []
    if order == "receiver":
        for y, x in sites:
            needed = sorted(remaining & dependencies(((y, x),)))
            planes.extend(needed)
            remaining.difference_update(needed)
    planes.extend(sorted(remaining))
    operators = []
    for i, j in planes:
        for start in range(0, channels, width):
            stop = min(start + width, channels)
            words = tuple(product(SUPPORT[i], SUPPORT[j], range(start, stop)))
            operators.append(Operand(words, (i, j), stop - start))
    return tuple(operators)


def bank_reads(operands, ring):
    """Serve the earliest outstanding first use from each independent bank."""
    if ring.shared_port and ring.banks == ring.write_width and ring.write_gap == 1:
        return None
    by_bank = defaultdict(list)
    first = {}
    for i, operand in enumerate(operands):
        for word in operand.words:
            if word in first:
                continue
            first[word] = i
            bank, release, _ = ring.window(word)
            by_bank[bank].append((release, i, word))
    reads = {}
    for bank, incoming in by_bank.items():
        incoming.sort()
        remaining, tick, pending = 0, incoming[0][0], []
        while remaining < len(incoming) or pending:
            if not pending and remaining < len(incoming):
                tick = max(tick, incoming[remaining][0])
            while remaining < len(incoming) and incoming[remaining][0] <= tick:
                _, demand, word = incoming[remaining]
                heappush(pending, (demand, word))
                remaining += 1
            if pending and ring.can_read(bank, tick):
                _, word = heappop(pending)
                if tick >= ring.window(word)[2]:
                    return None
                reads[word] = tick
            tick += 1
    return reads


def output_dependencies(sites, route, operands):
    return {site: tuple(i for i, op in enumerate(operands)
                        if (op.coordinate == site if route == "direct"
                            else OUTPUT[site[0]][op.coordinate[0]] and OUTPUT[site[1]][op.coordinate[1]]))
            for site in sites}


def preparation_cost(op, route, prepare_rate, cast_rate):
    transform = 3 * op.lanes if route == "winograd" else 0
    cast = op.lanes if cast_rate else 0
    return ((ceil_ratio(transform, prepare_rate) if prepare_rate else 0)
            + (ceil_ratio(cast, cast_rate) if cast_rate else 0))


def receive_outputs(order, issues, inverse_duration, matrix_latency, downstream_ticks):
    inverse_free = downstream_free = 0
    outputs = {}
    for packet, site in order:
        inverse_free = max(inverse_free, issues[packet] + matrix_latency) + inverse_duration
        downstream_free = max(downstream_free, inverse_free) + downstream_ticks
        outputs[site] = downstream_free
    return outputs


def service(sites, route, operands, reads, prepare_rate, inverse_rate, cast_rate,
            issue_gap, matrix_latency, downstream_ticks, output_lanes=128):
    """Evaluate ordered preparation, array issues and earliest-ready inverse."""
    ready = [1 + max(reads[word] for word in op.words) for op in operands]
    prepare_starts, prepare_ends, array_issues = [], [], []
    prep_free = issue_free = 0
    input_work, cast_work = 0, 0
    for op, stamp in zip(operands, ready, strict=True):
        transform = 3 * op.lanes if route == "winograd" else 0
        # The same abstract per-lane scale/cast operation on each INT path.
        cast = op.lanes if cast_rate else 0
        prep_start = max(prep_free, stamp)
        prep_free = prep_start + preparation_cost(op, route, prepare_rate, cast_rate)
        issue = max(issue_free, prep_free)
        issue_free = issue + issue_gap
        input_work += transform
        cast_work += cast
        prepare_starts.append(prep_start)
        prepare_ends.append(prep_free)
        array_issues.append(issue)
    required = output_dependencies(sites, route, operands)
    # A matrix command merges a K partial into its coordinate. Ordered
    # issue with fixed return latency preserves those arrival orders.
    order = sorted((indices[-1], site) for site, indices in required.items())
    inverse_per_site = 8 * output_lanes if route == "winograd" else 0
    duration = ceil_ratio(inverse_per_site, inverse_rate) if inverse_rate else 0
    outputs = receive_outputs(order, array_issues, duration, matrix_latency, downstream_ticks)
    return dict(last=max(outputs.values()), first=min(outputs.values()), trips=len(operands),
                input_adds=input_work, inverse_adds=inverse_per_site * len(order), cast_lanes=cast_work,
                reads=len(reads), staged_peak=retained(operands, reads, prepare_ends),
                prepare_starts=prepare_starts, prepare_ends=prepare_ends,
                issues=array_issues, outputs=[[list(site), t] for site, t in sorted(outputs.items())])


def retained(operands, reads, consumed):
    last = {word: stamp for operand, stamp in zip(operands, consumed, strict=True)
            for word in operand.words}
    events = defaultdict(int)
    for word, read in reads.items():
        events[read + 1] += 1
        events[last[word]] -= 1
    peak = live = 0
    for tick in sorted(events):
        live += events[tick]
        assert live >= 0
        peak = max(peak, live)
    assert live == 0
    return peak


def retime_reads(operands, ring, service):
    """Minimize retained words at the given preparation times."""
    first_use = {}
    for operand, stamp in zip(operands, service["prepare_starts"], strict=True):
        for word in operand.words:
            first_use.setdefault(word, stamp)
    jobs = []
    for word, first in first_use.items():
        bank, release, expiry = ring.window(word)
        jobs.append((release, bank, expiry, first, word))
    jobs.sort(reverse=True)
    horizon = max(first_use.values())
    latest = place_reads(jobs, read_calendars(ring, horizon), launch=0)
    assert latest is not None
    validate_reads(latest, ring, first_use)
    return retained(operands, latest, service["prepare_ends"])


@lru_cache(maxsize=32)
def read_calendars(ring, horizon):
    return [[tick for tick in range(horizon) if ring.can_read(bank, tick)]
            for bank in range(ring.banks)]


def validate_reads(reads, ring, deadlines):
    assert set(reads) == set(deadlines)
    occupied = set()
    for word, tick in reads.items():
        bank, release, expiry = ring.window(word)
        assert release <= tick < min(expiry, deadlines[word])
        assert ring.can_read(bank, tick) and (bank, tick) not in occupied
        occupied.add((bank, tick))


def backward_deadline(sites, route, operands, forward, prepare_rate, inverse_rate, cast_rate,
                      issue_gap, matrix_latency, downstream_ticks, extra=0, output_lanes=128):
    """Latest stages for a fixed order and receiver deadline on the chain."""
    dependencies_by_site = output_dependencies(sites, route, operands)
    order = sorted((indices[-1], site) for site, indices in dependencies_by_site.items())
    deadline = forward["last"] + extra
    work = 8 * output_lanes if route == "winograd" else 0
    inverse_duration = ceil_ratio(work, inverse_rate) if inverse_rate else 0
    inverse_end = downstream = deadline
    latest_issues = [deadline] * len(operands)
    for packet, _ in reversed(order):
        downstream -= downstream_ticks
        inverse_start = min(inverse_end, downstream) - inverse_duration
        inverse_end = inverse_start
        latest_issues[packet] = min(latest_issues[packet], inverse_start - matrix_latency)
    starts = [0] * len(operands)
    ends = starts.copy()
    next_issue = deadline + issue_gap
    next_prep = deadline
    for i in reversed(range(len(operands))):
        issue = min(latest_issues[i], next_issue - issue_gap)
        end = min(issue, next_prep)
        start = end - preparation_cost(operands[i], route, prepare_rate, cast_rate)
        next_issue, next_prep = issue, start
        latest_issues[i] = issue
        starts[i], ends[i] = start, end
        assert issue >= forward["issues"][i]
        assert start >= forward["prepare_starts"][i]
    outputs = receive_outputs(order, latest_issues, inverse_duration, matrix_latency, downstream_ticks)
    assert max(outputs.values()) <= deadline
    return dict(prepare_starts=starts, prepare_ends=ends,
                first=min(outputs.values()), last=max(outputs.values()))
