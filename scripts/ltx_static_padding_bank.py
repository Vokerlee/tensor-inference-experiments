"""Price pre-known padding in the same fixed-order bank calendar as learned convolutions."""

from collections import Counter
from functools import lru_cache
from itertools import product

from conv_bank_deadlines import bank_of, bounds, latest
from ltx_banked_lowering_schedule import BANKS, MODES, PATCH, WORD_BYTES, overload, packet_groups, peak, source


def spatial_mask(origin, shape, padding):
    """The valid portion of a complete patch in the stored input coordinates."""
    return tuple(
        all(0 <= start + offset - pad < limit for start, offset, pad, limit
            in zip(origin, (t, y, x), padding, shape, strict=True))
        for t, y, x in product(*(range(n) for n in PATCH))
    )


def visible(word, mask):
    row, col, _ = word
    return mask[row * PATCH[-1] + col]


def bypassed_source(chunks, layout, write_gap, valid):
    birth, overwrite, occupied = source(chunks, layout, write_gap)
    by_bank_slot = {(bank_of(word, BANKS, layout), stamp - 1): word for word, stamp in birth.items()}
    active_birth = {}
    active_overwrite = {}
    active_writes = [set() for _ in occupied]
    for word, release in birth.items():
        if word in valid:
            bank = bank_of(word, BANKS, layout)
            end = overwrite[word]
            while end is not None and by_bank_slot[bank, end] not in valid:
                end = overwrite[by_bank_slot[bank, end]]
            active_birth[word] = release
            active_overwrite[word] = end
            active_writes[bank].add(release - 1)
    return active_birth, active_overwrite, active_writes


@lru_cache(maxsize=256)
def calendar(mode, channels, mask, layout, shared, write_gap):
    chunks = channels // 16
    assert chunks * 16 == channels
    pitch = 1 if mode == MODES[0] else 4
    requests = [tuple(word for word in words if visible(word, mask))
                for group in packet_groups(mode, chunks) for _, words in group]
    active = [words for words in requests if words]
    assert active
    first, last = bounds(active, pitch)
    birth, overwrite, writes = bypassed_source(chunks, layout, write_gap, first.keys())
    assert birth.keys() == first.keys()
    busy = writes if shared else [set() for _ in writes]
    last_ingress = max(stamp for stamp in birth.values())
    ceiling = last_ingress + max(map(len, writes))

    def windows(start):
        jobs = [[] for _ in writes]
        for word, arrival in birth.items():
            stop = start + first[word]
            if overwrite[word] is not None:
                stop = min(stop, overwrite[word])
            jobs[bank_of(word, BANKS, layout)].append((stop, arrival, word))
        return jobs

    def solve(start):
        return latest(windows(start), busy, 0, shared)

    meta = dict(active_packets=len(active), total_packets=len(requests),
                reads=len(birth), writes=sum(map(len, writes)), input_bytes=len(birth) * WORD_BYTES)
    if solve(ceiling) is None:
        failure = overload(windows(ceiling), busy)
        assert failure is not None
        return dict(**meta, failure=failure)
    low, high = 0, ceiling
    while low < high:
        middle = (low + high) // 2
        if solve(middle) is None:
            low = middle + 1
        else:
            high = middle
    reads = solve(low)
    assert reads.keys() == birth.keys() and overload(windows(low), busy) is None
    if low:
        failure = overload(windows(low - 1), busy)
        assert failure is not None
    else:
        failure = None
    copy_peak = peak((slot + 1, low + last[word], WORD_BYTES) for word, slot in reads.items())
    return dict(**meta, first_prepare=low, last_prepare=low + (len(active) - 1) * pitch,
                raw_copy_peak=copy_peak, earlier_failure=failure)


def region_calendars(mode, channels, mask):
    records = []
    no_bypass = (True,) * len(mask)
    for layout, shared, gap in product(("aligned", "rotated"), (False, True), (1, 2)):
        baseline = calendar(mode, channels, no_bypass, layout, shared, gap)
        bypass = calendar(mode, channels, mask, layout, shared, gap)
        assert ("failure" in baseline or "failure" not in bypass)
        records.append(dict(layout=layout, shared=shared, write_gap=gap, baseline=baseline, bypass=bypass))
    return records


def packed_padding(height, width, channels, reduction):
    """Count complete K blocks using one representative per edge class."""
    def axis(size):
        if size == 1:
            return [(0, 1)]
        return [(0, 1), (size - 1, 1)] + ([(1, size - 2)] if size > 2 else [])

    counts = Counter()
    for (row, rows), (column, columns) in product(axis(height), axis(width)):
        valid = {(i, j) for i, j in product(range(3), repeat=2)
                 if 0 <= row + i - 1 < height and 0 <= column + j - 1 < width}
        blocks = set()
        for t, i, j in product(range(3), range(3), range(3)):
            if (i, j) in valid:
                start = ((3 * t + i) * 3 + j) * channels
                blocks.update(range(start // reduction, (start + channels - 1) // reduction + 1))
        count = rows * columns
        counts["active_issues"] += count * len(blocks)
        counts["active_lanes"] += count * len(valid) * 3 * channels
    assert counts["active_lanes"] == 3 * (3 * height - 2) * (3 * width - 2) * channels
    counts["dense_issues"] = height * width * ((27 * channels + reduction - 1) // reduction)
    counts["dense_lanes"] = height * width * 27 * channels
    return dict(counts)
