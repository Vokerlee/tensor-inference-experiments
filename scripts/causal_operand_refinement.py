"""Causal operand refinement with a finite serial wide decoder."""

from dataclasses import dataclass
from itertools import product

from operand_link_reservation import Message, Operand, UNIT, latest, occupy, peak, update


@dataclass(frozen=True)
class CodecProfile:
    bandwidth: int
    encode: int
    announce: int
    decode: int
    aligned: bool
    sideband: bool
    screen: bool = False


@dataclass(frozen=True)
class Decoder:
    first: int
    second: int
    duration: int

    def ticks(self):
        return set(range(self.first, self.first + self.duration)) | set(range(self.second, self.second + self.duration))


def free_interval(occupied, start, duration):
    return not any(tick in occupied for tick in range(start, start + duration))


def decoder_slots(occupied, ready, first_due, second_due, duration):
    """Latest two ordered half decodes with older leases frozen."""
    if not duration:
        if ready <= first_due <= second_due:
            return Decoder(first_due, second_due, 0)
        return None
    second = next((t for t in range(second_due - duration, ready - 1, -1)
                   if free_interval(occupied, t, duration)), None)
    if second is None:
        return None
    first = next((t for t in range(min(first_due, second) - duration, ready - 1, -1)
                  if free_interval(occupied, t, duration)), None)
    return None if first is None else Decoder(first, second, duration)


def release_schedule(operands, extensions, profile):
    """Schedule an encode attempt and a separate length notice per eligible operand."""
    codec_clock = announce_clock = 0
    events = {}
    conversion = {}
    for i in sorted(extensions, key=lambda key: (operands[key].right_ready, key)):
        operand = operands[i]
        assert operand.eligible
        start = max(codec_clock, operand.right_ready)
        converted = start + profile.encode
        codec_clock = start + 1
        # The encoded source emits its length notice on a reserved sideband.
        announced = max(announce_clock, converted) + profile.announce
        announce_clock = announced
        events.setdefault(announced, []).append(i)
        conversion[i] = converted
    return events, conversion


def compact_messages(i, operand, suffix, start, decoder, profile):
    sizes = 128 + (0 if profile.sideband else 4), 128
    capacity = profile.bandwidth // UNIT
    if decoder is None:
        return [Message(i, part, start, operand.first_issue, occupy(-(-size // UNIT), capacity, profile.aligned))
                for part, size in zip(("code0", "code1"), sizes, strict=True)]
    jobs = []
    for half, (deadline, count, size) in enumerate(zip((decoder.first, decoder.second), suffix, sizes, strict=True)):
        jobs.append(Message(i, f"code{half}", start, deadline, occupy(-(-size // UNIT), capacity, profile.aligned)))
        if count:
            jobs.append(Message(i, f"suffix{half}", start, deadline,
                                occupy(-(-count // UNIT), capacity, profile.aligned)))
    return jobs



def screen_attempt(i, row, messages, tick, announced, occupied, profile, mode, horizon):
    """Reserve time to learn the length only if some optimistic route can fit."""
    capacity = profile.bandwidth // UNIT
    other = [job for job in messages if job.operand != i]
    held = other + [Message(job.operand, job.part, max(job.ready, announced), job.due, job.remaining)
                    for job in messages if job.operand == i]
    if latest(held, tick, capacity, horizon) is None:
        return None
    can_narrow = mode == "refine" and (row.decision > tick or row.admitted)
    if can_narrow and max(row.decision, announced) <= row.first_issue:
        optimistic = other + compact_messages(i, row, (0, 0), announced, None, profile)
        if latest(optimistic, tick, capacity, horizon) is not None:
            return held
    ready = max(announced, row.decision) if mode == "refine" else announced
    windows = decoder_slots(occupied, ready, row.first_issue, row.last_issue, profile.decode)
    if windows is not None:
        optimistic = other + compact_messages(i, row, (0, 0), announced, windows, profile)
        if latest(optimistic, tick, capacity, horizon) is not None:
            return held
    return None


def simulate(operands, extensions, profile, mode):
    """Reveal each packet length at a causal time and keep exact wide deadlines.

    Older decoder leases and emitted raw beats remain irrevocable.
    In refinement mode suffix messages wait for the format report.
    """
    assert mode in ("lossless", "refine")
    assert profile.bandwidth > 0 and profile.bandwidth % UNIT == 0
    assert min(profile.encode, profile.announce, profile.decode) >= 0
    capacity = profile.bandwidth // UNIT
    horizon = max(row.last_issue for row in operands) + 1
    lengths = dict(left=256, right=256, code0=128 + (0 if profile.sideband else 4), code1=128)
    units = {name: occupy(-(-size // UNIT), capacity, profile.aligned) for name, size in lengths.items()}
    messages = [Message(i, part, ready, due, units[part])
                for i, row in enumerate(operands)
                for part, ready, due in (("left", row.left_ready, row.first_issue),
                                         ("right", row.right_ready, row.last_issue))]
    assert latest(messages, 0, capacity, horizon) is not None
    pending = []
    encode_clock = announce_clock = 0
    if profile.screen:
        events, conversion = {}, {}
        pending = sorted(extensions, key=lambda i: (operands[i].right_ready, i))
    else:
        events, conversion = release_schedule(operands, extensions, profile)
    decisions = {}
    if mode == "refine":
        for i in extensions:
            if operands[i].decision <= operands[i].first_issue:
                decisions.setdefault(operands[i].decision, []).append(i)
    decoders = {}
    accepted = set()
    selected = {}
    occupied = set()
    started = {}
    completed = {}
    transferred = 0

    for tick in range(horizon):
        for i in decisions.get(tick, ()):
            operand = operands[i]
            if i not in decoders or not operand.admitted:
                continue
            assert decoders[i].first >= tick
            proposed = [Message(job.operand, job.part, job.ready,
                                min(job.due, operand.first_issue) if job.operand != i else operand.first_issue,
                                job.remaining)
                        if job.operand == i else job for job in messages
                        if job.operand != i or not job.part.startswith("suffix")]
            if latest(proposed, tick, capacity, horizon) is not None:
                accepted.add(i)
                occupied.difference_update(decoders.pop(i).ticks())
                messages = proposed

        while pending and tick >= encode_clock and operands[pending[0]].right_ready <= tick:
            i = pending.pop(0)
            row = operands[i]
            if (i, "left") in started or (i, "right") in started:
                continue
            converted = tick + profile.encode
            announced = max(announce_clock, converted) + profile.announce
            reservation = screen_attempt(i, row, messages, tick, announced, occupied, profile, mode, horizon)
            if reservation is not None:
                messages = reservation
                conversion[i] = converted
                events.setdefault(announced, []).append(i)
                encode_clock = tick + 1
                announce_clock = announced

        for i in events.get(tick, ()):
            row = operands[i]
            # Once either raw message has started, keep the same route.
            if (i, "left") in started or (i, "right") in started:
                continue
            known = mode == "refine" and row.decision <= tick
            other = [job for job in messages if job.operand != i]
            if known and row.admitted:
                proposed = other + compact_messages(i, row, extensions[i], tick, None, profile)
                if latest(proposed, tick, capacity, horizon) is not None:
                    accepted.add(i)
                    selected[i] = tick
                    messages = proposed
                    continue
            ready = tick if known or mode == "lossless" else max(tick, row.decision)
            lease = decoder_slots(occupied, ready, row.first_issue, row.last_issue, profile.decode)
            if lease is None:
                continue
            compressed = compact_messages(i, row, extensions[i], tick, lease, profile)
            # If rejection is still unknown, suffix data may only leave
            # after that report; the code prefix is common to both paths.
            proposed = other + [
                Message(job.operand, job.part, ready, job.due, job.remaining)
                if job.part.startswith("suffix") else job for job in compressed
            ]
            if latest(proposed, tick, capacity, horizon) is not None:
                reserved = lease.ticks()
                assert not reserved.intersection(occupied)
                occupied.update(reserved)
                selected[i] = tick
                decoders[i] = lease
                messages = proposed

        schedule = latest(messages, tick, capacity, horizon)
        assert schedule is not None
        sent = {}
        for job, count in schedule[0]:
            key = job.operand, job.part
            sent[key] = count
            started.setdefault(key, tick)
            completed[key] = tick + 1
            transferred += count
        messages = update(messages, sent)
    assert not messages and sum(len(job.ticks()) for job in decoders.values()) == len(occupied)

    result, source, receiver = [], [], []
    raw_bytes = suffix_bytes = packed_bytes = 0
    for i, row in enumerate(operands):
        if i not in selected:
            left, right = completed[i, "left"], completed[i, "right"]
            assert left <= row.first_issue and right <= row.last_issue
            result.append((left, right))
            raw_bytes += 512
            source.extend(((row.left_ready, max(left, conversion.get(i, 0)), 256),
                           (row.right_ready, max(right, conversion.get(i, 0)), 256)))
            receiver.extend(((started[i, "left"] + 1, row.first_issue + 1, 256),
                             (started[i, "right"] + 1, row.last_issue + 1, 256)))
            continue
        length = extensions[i]
        left, right = completed[i, "code0"], completed[i, "code1"]
        packed_bytes += lengths["code0"] + lengths["code1"]
        source.extend(((row.left_ready, conversion[i], 256), (row.right_ready, conversion[i], 256),
                       (conversion[i], left, lengths["code0"]), (conversion[i], right, lengths["code1"])))
        if i in accepted:
            delivery = max(left, right, row.decision)
            assert delivery <= row.first_issue
            result.append((delivery,))
            for part in ("code0", "code1"):
                receiver.append((started[i, part] + 1, row.first_issue + 1, lengths[part]))
            for size in length:
                source.append((conversion[i], max(conversion[i], row.decision), size))
            continue
        lease = decoders[i]
        assert left <= lease.first and right <= lease.second
        assert completed.get((i, "suffix0"), 0) <= lease.first
        assert completed.get((i, "suffix1"), 0) <= lease.second
        left_end, right_end = lease.first + lease.duration, lease.second + lease.duration
        assert left_end <= row.first_issue and right_end <= row.last_issue
        result.append((left_end, right_end))
        suffix_bytes += sum(length)
        # Charge the code0 data conservatively through the second decode,
        # since it carries the shared exponent. Keep decoded wide data
        # from allocation at decoder start.
        receiver.extend(((started[i, "code0"] + 1, right_end, lengths["code0"]),
                         (started[i, "code1"] + 1, right_end, lengths["code1"]),
                         (lease.first, row.first_issue + 1, 256),
                         (lease.second, row.last_issue + 1, 256)))
        for half, (size, end) in enumerate(zip(length, (left_end, right_end), strict=True)):
            if size:
                part = f"suffix{half}"
                source.append((conversion[i], completed[i, part], size))
                receiver.append((started[i, part] + 1, end, size))
    data = raw_bytes + packed_bytes + suffix_bytes
    scale_bytes = 4 * len(selected) if profile.sideband else 0
    announce_bytes = 4 * len(conversion)
    return dict(arrivals=result, encoded=sorted(selected), narrow=sorted(accepted), exact=sorted(decoders),
                bytes=data + scale_bytes + announce_bytes, bytes_payload=data,
                bytes_metadata=scale_bytes + announce_bytes, occupied_bytes=transferred * UNIT,
                source_peak=peak(source), receiver_peak=peak(receiver),
                encode_attempts=len(conversion), decoder_ticks=len(occupied))


def controls():
    checked = 0
    for mask, ready, d0, d1, duration in product(range(64), range(4), range(1, 6), range(1, 7), (0, 1, 2)):
        if d0 > d1:
            continue
        blocked = {t for t in range(6) if mask & (1 << t)}
        assigned = decoder_slots(blocked, ready, d0, d1, duration)
        legal = [(first, second) for first in range(ready, d0 - duration + 1)
                 for second in range(first + duration, d1 - duration + 1)
                 if free_interval(blocked, first, duration) and free_interval(blocked, second, duration)]
        assert bool(assigned) == bool(legal)
        if assigned is not None:
            assert (assigned.first, assigned.second) in legal
            assert all(assigned.first >= first and assigned.second >= second for first, second in legal)
        checked += 1
    for mode, accept, cost, notice in product(("refine", "lossless"), (False, True), (0, 1, 3), (0, 1, 4)):
        rows = (Operand(0, 1, 6, 9, 3, accept),)
        profile = CodecProfile(128, 1, notice, cost, True, True)
        result = simulate(rows, {0: (90, 110)}, profile, mode)
        assert not result["narrow"] or (mode == "refine" and accept)
        assert not result["exact"] or result["decoder_ticks"] == 2 * cost
        checked += 1
    tight = (Operand(0, 1, 2, 3, 1, True),)
    profile = CodecProfile(256, 2, 1, 1, True, True, screen=True)
    skipped = simulate(tight, {0: (90, 110)}, profile, "refine")
    assert skipped["encode_attempts"] == 0 and skipped["bytes"] == 512
    flexible = (Operand(0, 1, 12, 16, 5, False),)
    held = simulate(flexible, {0: (64, 64)}, profile, "lossless")
    assert held["encoded"] == [0] and not held["narrow"] and held["bytes"] == 392
    return checked
