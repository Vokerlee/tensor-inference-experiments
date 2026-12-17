"""Protect wide operand deadlines on a link carrying speculative packed operands."""

from dataclasses import dataclass
from itertools import product


UNIT = 4
WIDE_HALF = 256 // UNIT
PACKED_PAYLOAD = 256 // UNIT
PACKED_HEADER = 4 // UNIT


@dataclass(frozen=True)
class Operand:
    left_ready: int
    right_ready: int
    first_issue: int
    last_issue: int
    decision: int
    admitted: bool
    eligible: bool = True


@dataclass(frozen=True)
class Message:
    operand: int
    part: str
    ready: int
    due: int
    remaining: int


def latest(messages, start, capacity, horizon):
    """Match preemptible units to their latest legal tick, or return infeasible."""
    spare = [capacity] * (horizon - start)
    slots = [[] for _ in spare]
    # Reverse-time EDF uses the negated release as its deadline.
    for message in sorted(messages, key=lambda row: (-row.ready, row.due, row.operand, row.part)):
        rest = message.remaining
        for tick in range(min(horizon, message.due) - 1, max(start, message.ready) - 1, -1):
            index = tick - start
            used = min(rest, spare[index])
            if used:
                slots[index].append((message, used))
                spare[index] -= used
                rest -= used
            if not rest:
                break
        if rest:
            return None
    return slots


def update(messages, sent):
    return [Message(row.operand, row.part, row.ready, row.due, row.remaining - sent.get((row.operand, row.part), 0))
            for row in messages if row.remaining > sent.get((row.operand, row.part), 0)]


def occupy(payload, capacity, aligned):
    """Round bus occupation to a whole beat when packet boundaries prevent sharing."""
    return ((payload + capacity - 1) // capacity * capacity) if aligned else payload


def packed_units(capacity, aligned, sideband):
    return occupy(PACKED_PAYLOAD + (0 if sideband else PACKED_HEADER), capacity, aligned)


def peak(intervals):
    changes = {}
    for born, dies, count in intervals:
        if born < dies:
            changes[born] = changes.get(born, 0) + count
            changes[dies] = changes.get(dies, 0) - count
    live = most = 0
    for stamp in sorted(changes):
        live += changes[stamp]
        assert live >= 0
        most = max(live, most)
    assert live == 0
    return most


def replay(operands, capacity_bytes, mode, cast, aligned=False, sideband=False, included_trace=False):
    """Maintain the same wide issue deadlines after every causal decision.

    Each transmitted unit consumes four link bytes. A packet started as
    optional becomes mandatory only after a feasibility check that keeps
    every other wide deadline, including decisions yet to arrive.
    """
    assert mode in ("wide", "post", "wait", "eager", "cutoff")
    assert capacity_bytes % UNIT == 0 and capacity_bytes > 0 and cast >= 0
    capacity = capacity_bytes // UNIT
    wide = occupy(WIDE_HALF, capacity, aligned)
    packed = packed_units(capacity, aligned, sideband)
    horizon = max(row.last_issue for row in operands) + 1
    messages = [Message(i, part, ready, due, wide)
                for i, row in enumerate(operands)
                for part, ready, due in (("left", row.left_ready, row.first_issue),
                                         ("right", row.right_ready, row.last_issue))]
    assert latest(messages, 0, capacity, horizon) is not None
    counts = {(i, part): 0 for i in range(len(operands)) for part in ("left", "right", "packed")}
    first = {}
    finished = {}
    accepted = set()
    resolved = set()
    transactions = []
    grants = {}
    speculative_sent = 0
    speculative = mode in ("eager", "cutoff")
    due_at = {}
    conversion = {}
    converter_clock = 0
    if speculative:
        for i, row in sorted(enumerate(operands), key=lambda x: (x[1].right_ready, x[0])):
            if row.eligible:
                start = max(converter_clock, row.right_ready)
                conversion[i] = start + cast + int(sideband)
                converter_clock = start + 1
    for i, item in enumerate(operands):
        if mode == "wide" or not item.eligible:
            continue
        if item.decision <= item.first_issue:
            due_at.setdefault(item.decision, []).append(i)
        due_at.setdefault(item.first_issue, [])
    # Retain exact raw operands at the source through their wide
    # transfer or through a committed narrow decision, whichever applies.
    for tick in range(horizon):
        for i in due_at.get(tick, ()):
            row = operands[i]
            resolved.add(i)
            if not row.admitted or tick > row.first_issue:
                continue
            start = converter_clock
            if mode == "post":
                required = row.first_issue - cast
                if tick > required:
                    continue
                proposed = [Message(job.operand, job.part, job.ready,
                                    min(job.due, required) if job.operand == i else job.due, job.remaining)
                            for job in messages]
                if latest(proposed, tick, capacity, horizon) is not None:
                    accepted.add(i)
                    messages = proposed
                continue
            if speculative:
                available = conversion[i]
            else:
                start = max(converter_clock, row.right_ready, tick)
                available = start + cast + int(sideband)
            rest = packed - counts[i, "packed"]
            proposed = [job for job in messages if job.operand != i]
            if rest:
                proposed.append(Message(i, "packed", available, row.first_issue, rest))
            if latest(proposed, tick, capacity, horizon) is not None:
                accepted.add(i)
                grants[i] = tick
                if mode == "wait":
                    conversion[i] = available
                    converter_clock = start + 1
                messages = proposed
        for i, row in enumerate(operands):
            if tick == row.first_issue:
                resolved.add(i)
        next_slots = latest(messages, tick, capacity, horizon)
        assert next_slots is not None
        current = next_slots[0]
        used = sum(n for _, n in current)
        assert used <= capacity
        optional = []
        if speculative and used < capacity:
            credit = capacity - used
            for i, row in sorted(enumerate(operands), key=lambda x: (x[1].first_issue, x[0])):
                remaining = packed - counts[i, "packed"]
                if i not in conversion or i in resolved or not remaining or tick < conversion[i]:
                    continue
                # Cutoff sends a prefix only as the last opportunities before
                # the wide deadline approach; it uses the reservation as seen
                # at the current causal history, not future observations.
                if mode == "cutoff":
                    # Slots that would be free if this operand could consume
                    # its own remaining reservation after the report.
                    future = sum(capacity - sum(units for job, units in next_slots[j] if job.operand != i)
                                 for j in range(max(1, row.decision - tick), row.first_issue - tick))
                    remaining = max(0, remaining - future)
                count = min(credit, remaining)
                if count:
                    optional.append((i, "packed", count))
                    credit -= count
                    speculative_sent += count
        paid = {}
        for i, part, n in [(job.operand, job.part, units) for job, units in current] + optional:
            key = i, part
            counts[key] += n
            paid[key] = paid.get(key, 0) + n
            first.setdefault(key, tick)
            amount = packed if part == "packed" else wide
            assert counts[key] <= amount
            if counts[key] == amount:
                finished[key] = tick + 1
            if included_trace:
                transactions.append((tick, i, part, n))
        messages = update(messages, paid)
    assert not messages

    if mode == "post":
        grants = {i: max(finished[i, "left"], finished[i, "right"], operands[i].decision) + cast for i in accepted}
    arrivals = []
    retained = []
    source_packets = []
    recv = []
    padded = wide_bytes = packed_bytes = 0
    headers = 0
    for i, row in enumerate(operands):
        if i in accepted:
            if mode == "post":
                assert grants[i] <= row.first_issue
                arrivals.append((grants[i],))
                retained.extend(((row.left_ready, finished[i, "left"], 256),
                                 (row.right_ready, finished[i, "right"], 256)))
                recv.extend(((finished[i, "left"], row.first_issue + 1, 256),
                             (finished[i, "right"], row.first_issue + 1, 256)))
            else:
                assert finished[i, "packed"] <= row.first_issue and row.decision <= row.first_issue
                arrivals.append((finished[i, "packed"],))
                for part, ready in (("left", row.left_ready), ("right", row.right_ready)):
                    retained.append((ready, max(conversion[i], grants[i]), 256))
                    if counts[i, part]:
                        recv.append((first[i, part] + 1, grants[i], 256))
                recv.append((first[i, "packed"] + 1, row.first_issue + 1, 260))
        else:
            assert finished[i, "left"] <= row.first_issue and finished[i, "right"] <= row.last_issue
            arrivals.append((finished[i, "left"], finished[i, "right"]))
            cast_end = conversion.get(i, 0)
            retained.extend(((row.left_ready, max(finished[i, "left"], cast_end), 256),
                             (row.right_ready, max(finished[i, "right"], cast_end), 256)))
            recv.extend(((first[i, "left"] + 1, row.first_issue + 1, 256),
                         (first[i, "right"] + 1, row.last_issue + 1, 256)))
            if counts[i, "packed"]:
                recv.append((first[i, "packed"] + 1, min(row.decision, row.first_issue), 260))
        if i in conversion:
            discarded = min(row.first_issue, row.decision)
            source_packets.append((conversion[i], finished[i, "packed"] if i in accepted else discarded, 260))
        wide_bytes += sum(min(WIDE_HALF, counts[i, part]) * UNIT for part in ("left", "right"))
        packed_bytes += min(PACKED_PAYLOAD + (0 if sideband else PACKED_HEADER), counts[i, "packed"]) * UNIT
        padded += sum(counts[i, part] for part in ("left", "right", "packed")) * UNIT
        if sideband and counts[i, "packed"]:
            headers += 4
    result = dict(accepted=sorted(accepted), arrivals=arrivals, data_bytes=wide_bytes + packed_bytes,
                  wide_bytes=wide_bytes, packed_bytes=packed_bytes, sideband_bytes=headers,
                  occupied_bytes=padded, speculation_bytes=speculative_sent * UNIT,
                  raw_retained=peak(retained), source_with_packed=peak([*retained, *source_packets]),
                  receive_reserved=peak(recv), source_conversions=len(conversion))
    if included_trace:
        result["trace"] = transactions
    return result


def controls():
    checked = 0
    for capacity, aligned, sideband in product((128, 256), (False, True), (False, True)):
        w = occupy(WIDE_HALF, capacity // UNIT, aligned) // (capacity // UNIT)
        rows = [Operand(1 + i * 5, 2 + i * 5, 5 + i * 5 + w, 5 + i * 5 + 2 * w,
                        3 + i * 5, False) for i in range(3)]
        for bits in product((False, True), repeat=3):
            values = [Operand(r.left_ready, r.right_ready, r.first_issue, r.last_issue, r.decision, flag)
                      for r, flag in zip(rows, bits, strict=True)]
            for mode in ("wide", "wait", "eager", "cutoff", "post"):
                result = replay(values, capacity, mode, 1, aligned=aligned, sideband=sideband, included_trace=True)
                assert all(bits[i] for i in result["accepted"])
                assert result["occupied_bytes"] == sum(n * UNIT for _, _, _, n in result["trace"])
                if mode == "wide":
                    assert result["data_bytes"] == 3 * 512
                checked += 1
    return checked


def slot_controls():
    """Compare reverse placement with forward EDF on small complete window grids."""
    windows = [(first, stop) for first in range(3) for stop in range(first + 1, 5)]
    checked = 0
    for intervals in product(windows, repeat=3):
        for units, capacity in product((1, 2), (1, 2)):
            messages = [Message(i, "left", start, deadline, units)
                        for i, (start, deadline) in enumerate(intervals)]
            waiting = [(row.due, row.ready)
                       for row in messages for _ in range(row.remaining)]
            feasible = True
            for tick in range(4):
                if any(due <= tick for due, _ in waiting):
                    feasible = False
                    break
                for _ in range(capacity):
                    available = [work for work in waiting if work[1] <= tick]
                    if not available:
                        break
                    waiting.remove(min(available))
            feasible = feasible and not waiting
            assert feasible == (latest(messages, 0, capacity, 4) is not None)
            checked += 1
    return checked


def deadline_witnesses():
    """Cover a useful speculation case and its observationally identical rejection."""
    cases = []
    for admitted in (False, True):
        # By report time 5 the three occupied packed beats no longer
        # fit before the first wide deadline 7. Earlier idle beats exist.
        item = Operand(1, 1, 7, 9, 5, admitted)
        rows = {mode: replay((item,), 128, mode, 1, aligned=True, included_trace=True)
                for mode in ("wide", "wait", "eager", "cutoff")}
        assert not rows["wait"]["accepted"]
        assert bool(rows["eager"]["accepted"]) == admitted
        assert bool(rows["cutoff"]["accepted"]) == admitted
        if not admitted:
            assert rows["eager"]["data_bytes"] == rows["wide"]["data_bytes"] + 260
            assert rows["eager"]["arrivals"] == rows["wide"]["arrivals"]
        cases.append(dict(admitted=admitted, records=rows))
    return cases
