"""Reserve an exact reconstruction suffix for a packed BF16 operand."""

from itertools import product

from operand_link_reservation import Message, Operand, UNIT, WIDE_HALF, latest, occupy, packed_units, peak


def reserve(operands, extensions, bandwidth, cast, aligned=False, sideband=False):
    """Compile a robust reservation from declared suffix-length bounds.

    The admission bits are hidden until their report. A prefix can be
    selected only when every companion wide message and its own exact
    extension fit under the deadlines, including if all reports reject.
    """
    assert bandwidth > 0 and bandwidth % UNIT == 0
    capacity = bandwidth // UNIT
    horizon = max(row.last_issue for row in operands) + 1
    wide = occupy(WIDE_HALF, capacity, aligned)
    packed = packed_units(capacity, aligned, sideband)
    messages = [Message(i, part, ready, due, wide)
                for i, row in enumerate(operands)
                for part, ready, due in (("left", row.left_ready, row.first_issue),
                                         ("right", row.right_ready, row.last_issue))]
    schedule = latest(messages, 0, capacity, horizon)
    assert schedule is not None
    selected = {}
    conversion_clock = 0
    for i, suffix in sorted(extensions.items(), key=lambda item: (operands[item[0]].right_ready, item[0])):
        row = operands[i]
        assert row.eligible and len(suffix) == 2 and all(count >= 0 for count in suffix)
        if row.decision > row.first_issue:
            continue
        start = max(conversion_clock, row.right_ready)
        available = start + cast + int(sideband)
        ready = max(available, row.decision)
        proposed = [job for job in messages if job.operand != i]
        proposed.append(Message(i, "prefix", available, row.first_issue, packed))
        for part, count, due in zip(("suffix0", "suffix1"), suffix, (row.first_issue, row.last_issue), strict=True):
            if count:
                units = -(-count // UNIT)
                proposed.append(Message(i, part, ready, due, occupy(units, capacity, aligned)))
        candidate = latest(proposed, 0, capacity, horizon)
        if candidate is not None:
            selected[i] = available
            schedule, messages = candidate, proposed
            conversion_clock = start + 1

    ends = {}
    starts = {}
    occupied = 0
    canceled = 0
    for tick, tasks in enumerate(schedule):
        for job, amount in tasks:
            if job.part.startswith("suffix") and operands[job.operand].admitted:
                assert tick >= operands[job.operand].decision
                canceled += amount
                continue
            key = job.operand, job.part
            starts.setdefault(key, tick)
            ends[key] = tick + 1
            occupied += amount
    arrivals = []
    accepted = []
    data = side = 0
    source = []
    receive = []
    for i, row in enumerate(operands):
        if i not in selected:
            d0, d1 = ends[i, "left"], ends[i, "right"]
            assert d0 <= row.first_issue and d1 <= row.last_issue
            arrivals.append((d0, d1))
            source.extend(((row.left_ready, d0, 256), (row.right_ready, d1, 256)))
            receive.extend(((starts[i, "left"] + 1, row.first_issue + 1, 256),
                            (starts[i, "right"] + 1, row.last_issue + 1, 256)))
            data += 512
            continue
        prefix_end = ends[i, "prefix"]
        available = selected[i]
        source.extend(((row.left_ready, available, 256), (row.right_ready, available, 256),
                       (available, prefix_end, 260)))
        data += 256 if sideband else 260
        side += 4 if sideband else 0
        if row.admitted:
            narrow = max(prefix_end, row.decision)
            assert narrow <= row.first_issue
            accepted.append(i)
            arrivals.append((narrow,))
            receive.append((starts[i, "prefix"] + 1, row.first_issue + 1, 260))
            for length in extensions[i]:
                source.append((available, row.decision, length))
        else:
            d0, d1 = max(prefix_end, ends.get((i, "suffix0"), 0)), max(prefix_end, ends.get((i, "suffix1"), 0))
            assert d0 <= row.first_issue and d1 <= row.last_issue
            arrivals.append((d0, d1))
            receive.append((starts[i, "prefix"] + 1, row.last_issue + 1, 260))
            for part, length, due in zip(("suffix0", "suffix1"), extensions[i],
                                         (row.first_issue, row.last_issue), strict=True):
                if length:
                    source.append((available, ends[i, part], length))
                    receive.append((starts[i, part] + 1, due + 1, length))
                    data += length
    return dict(embedded=sorted(selected), accepted=accepted, arrivals=arrivals, data_bytes=data,
                sideband_bytes=side, occupied_bytes=occupied * UNIT, reserved_suffix_canceled=canceled * UNIT,
                source_with_packed=peak(source), receive_reserved=peak(receive))


def controls():
    tested = 0
    for bandwidth, aligned, sideband in product((128, 256), (False, True), (False, True)):
        for decision in range(1, 6):
            yes = (Operand(0, 1, 7, 9, decision, True),)
            no = (Operand(0, 1, 7, 9, decision, False),)
            first = reserve(yes, {0: (90, 110)}, bandwidth, 1, aligned=aligned, sideband=sideband)
            second = reserve(no, {0: (90, 110)}, bandwidth, 1, aligned=aligned, sideband=sideband)
            assert first["embedded"] == second["embedded"]
            assert not second["accepted"]
            if first["embedded"]:
                assert first["data_bytes"] + first["sideband_bytes"] == 260
                assert second["data_bytes"] + second["sideband_bytes"] == 460
            tested += 1
    # The same exact extension is physically shorter, but cannot
    # preserve the first deadline of a saturated wide two-beat feed.
    early = (Operand(0, 1, 1, 2, 1, False),)
    assert not reserve(early, {0: (64, 64)}, 256, 1)["embedded"]
    late = (Operand(0, 0, 8, 12, 9, True),)
    assert not reserve(late, {0: (0, 0)}, 256, 1)["embedded"]
    return tested + 2


def split_reserve(operands, extensions, bandwidth, cast, aligned=False, sideband=False):
    """Allow the half-zero code prefix and suffix to meet its own deadline."""
    from operand_link_reservation import update

    capacity = bandwidth // UNIT
    assert bandwidth > 0 and bandwidth % UNIT == 0
    horizon = max(row.last_issue for row in operands) + 1
    lengths = dict(left=256, right=256, code0=128 + (0 if sideband else 4), code1=128)
    units = {name: occupy(-(-size // UNIT), capacity, aligned) for name, size in lengths.items()}
    messages = [Message(i, part, ready, due, units[part])
                for i, row in enumerate(operands)
                for part, ready, due in (("left", row.left_ready, row.first_issue),
                                         ("right", row.right_ready, row.last_issue))]
    assert latest(messages, 0, capacity, horizon) is not None
    selected = set()
    converter = 0
    for i, suffix in sorted(extensions.items(), key=lambda item: (operands[item[0]].right_ready, item[0])):
        row = operands[i]
        if row.decision > row.first_issue:
            continue
        start = max(converter, row.right_ready)
        available = start + cast + int(sideband)
        ready = max(available, row.decision)
        proposed = [job for job in messages if job.operand != i]
        for half, (count, due) in enumerate(zip(suffix, (row.first_issue, row.last_issue), strict=True)):
            code = f"code{half}"
            proposed.append(Message(i, code, available, due, units[code]))
            if count:
                proposed.append(Message(i, f"suffix{half}", ready, due, occupy(-(-count // UNIT), capacity, aligned)))
        if latest(proposed, 0, capacity, horizon) is not None:
            messages = proposed
            selected.add(i)
            converter = start + 1
    completed = {}
    accepted = set()
    occupied = 0
    for tick in range(horizon):
        for i in sorted(selected):
            row = operands[i]
            if tick == row.decision and row.admitted:
                proposed = [Message(job.operand, job.part, job.ready,
                                    row.first_issue if job.operand == i and job.part == "code1" else job.due,
                                    job.remaining)
                            for job in messages if job.operand != i or not job.part.startswith("suffix")]
                if latest(proposed, tick, capacity, horizon) is not None:
                    accepted.add(i)
                    messages = proposed
        schedule = latest(messages, tick, capacity, horizon)
        assert schedule is not None
        sent = {}
        for job, count in schedule[0]:
            key = job.operand, job.part
            sent[key] = count
            completed[key] = tick + 1
            occupied += count
        messages = update(messages, sent)
    assert not messages
    arrivals = []
    data = side = 0
    for i, row in enumerate(operands):
        if i not in selected:
            d0, d1 = completed[i, "left"], completed[i, "right"]
            data += 512
        else:
            data += lengths["code0"] + lengths["code1"]
            side += 4 if sideband else 0
            d0, d1 = completed[i, "code0"], completed[i, "code1"]
            if i in accepted:
                common = max(d0, d1, row.decision)
                assert common <= row.first_issue
                arrivals.append((common,))
                continue
            d0 = max(d0, completed.get((i, "suffix0"), 0))
            d1 = max(d0, d1, completed.get((i, "suffix1"), 0))
            data += sum(extensions[i])
        assert d0 <= row.first_issue and d1 <= row.last_issue
        arrivals.append((d0, d1))
    return dict(embedded=sorted(selected), accepted=sorted(accepted), data_bytes=data, sideband_bytes=side,
                occupied_bytes=occupied * UNIT, arrivals=arrivals)


def split_controls():
    # Three beats fit by the first deadline. A full prefix plus left
    # suffix would use four, but one half prefix and its suffix use three.
    for admission in (False, True):
        inputs = (Operand(0, 0, 4, 6, 1, admission),)
        ext = {0: (60, 60)}
        assert not reserve(inputs, ext, 128, 1, aligned=True)["embedded"]
        refined = split_reserve(inputs, ext, 128, 1, aligned=True)
        assert refined["embedded"] == [0] and bool(refined["accepted"]) == admission
        assert refined["data_bytes"] == (260 if admission else 380)
    return 2
