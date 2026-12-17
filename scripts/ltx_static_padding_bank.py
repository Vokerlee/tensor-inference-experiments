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


def preparation_packets(mode, chunks, mask):
    packets = []
    for group, items in enumerate(packet_groups(mode, chunks)):
        for key, words in items:
            required = tuple(word for word in words if visible(word, mask))
            packets.append((len(packets), group, key, required))
    return packets


def witness_packets(packets, births):
    """Choose two common weight blocks using only geometry and ingress time."""
    by_key = {}
    for index, group, key, words in packets:
        if words:
            ready = max(births[word] for word in words)
            options = by_key.setdefault(key, {})
            options[group] = min((ready, index), options.get(group, (ready, index)))
    common = [(max(ready for ready, _ in options.values()), key, options)
              for key, options in by_key.items() if len(options) == 8]
    if len(common) < 2:
        return ()
    pairs = [value for _, _, options in sorted(common)[:2] for value in options.values()]
    return tuple(index for _, index in sorted(pairs))


@lru_cache(maxsize=256)
def calendar(mode, channels, mask, layout, shared, write_gap, promote=False):
    chunks = channels // 16
    assert chunks * 16 == channels
    pitch = 1 if mode == MODES[0] else 4
    packets = preparation_packets(mode, chunks, mask)
    active = {index: words for index, _, _, words in packets if words}
    assert active
    all_births, _, _ = source(chunks, layout, write_gap)
    proof = witness_packets(packets, all_births)
    early = set(proof) if promote else set()
    order = (*proof, *(index for index in active if index not in early)) if early else tuple(active)
    first, last = bounds([active[index] for index in order], pitch)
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

    meta = dict(active_packets=len(active), total_packets=len(packets), witness=list(proof),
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
    latency = 2 if mode == MODES[0] else 6
    available = {index: low + offset * pitch + latency for offset, index in enumerate(order)}
    last_issue = 0
    retained = []
    for index in active:
        ready = available[index]
        last_issue = max(last_issue, ready) + 1
        retained.append((ready, last_issue, 260))
    witness_time = max(available[index] for index in proof) if proof else None
    return dict(**meta, first_prepare=low, last_prepare=low + (len(active) - 1) * pitch,
                raw_copy_peak=copy_peak, earlier_failure=failure, witness_time=witness_time,
                last_ordered_issue=last_issue, packed_peak=peak(retained))


def region_calendars(mode, channels, mask):
    records = []
    no_bypass = (True,) * len(mask)
    for layout, shared, gap in product(("aligned", "rotated"), (False, True), (1, 2)):
        baseline = calendar(mode, channels, no_bypass, layout, shared, gap)
        bypass = calendar(mode, channels, mask, layout, shared, gap)
        assert ("failure" in baseline or "failure" not in bypass)
        promoted = calendar(mode, channels, mask, layout, shared, gap, promote=True)
        assert promoted["witness"] == bypass["witness"]
        records.append(dict(layout=layout, shared=shared, write_gap=gap,
                            baseline=baseline, bypass=bypass, promoted=promoted))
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
