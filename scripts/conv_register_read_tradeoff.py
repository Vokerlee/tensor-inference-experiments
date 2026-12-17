"""Price bounded source retention for two physical convolution feeder layouts."""

from bisect import bisect_right
from collections import defaultdict
from itertools import product

from conv_bank_deadlines import requests
from retention_read_lower_bound import gap_intervals, read_floor
from window_read_retention import Word, latest_schedule, match_available, occupancy, reload_bound


MODES = ("im2col", "winograd")
INGRESS = 128
DEPTH = 512


def source_map(uses, pitch, channels, groups, write_gap, shared):
    words = []
    for (row, column, channel), timestamps in sorted(uses.items()):
        packet, lane = divmod((row * pitch + column) * channels + channel, INGRESS)
        group = packet % groups
        physical_row = (packet // groups) % DEPTH
        overwrite = packet + DEPTH * groups
        assert (overwrite // groups) % DEPTH == physical_row
        words.append(Word(group * INGRESS + lane, packet * write_gap + 1,
                          overwrite * write_gap, tuple(timestamps)))
    horizon = max(word.expiry for word in words)
    slots = []
    for group in range(groups):
        ticks = tuple(tick for tick in range(horizon)
                      if not shared or tick % write_gap or (tick // write_gap) % groups != group)
        slots.extend([ticks] * INGRESS)
    return tuple(words), tuple(slots)


def request_sequence(channels, width, mode):
    # First two adjacent 2x2 output tiles have a 4x6 input footprint.
    stream = requests(6, channels, width, mode)
    count = (4 * -(-9 * channels // width) if mode == "im2col"
             else 16 * -(-channels // width))
    return [next(stream) for _ in range(2 * count)]


def shift(words, launch):
    return tuple(Word(word.bank, word.ready, word.expiry, tuple(t + launch for t in word.uses))
                 for word in words)


def earliest(words, slots):
    splits = ((),) * len(words)
    hi = max(word.expiry for word in words)
    if latest_schedule(shift(words, hi), slots, splits) is None:
        return None
    lo = max(0, max(word.ready + 1 - word.uses[0] for word in words))
    while lo < hi:
        mid = (lo + hi) // 2
        if latest_schedule(shift(words, mid), slots, splits) is not None:
            hi = mid
        else:
            lo = mid + 1
    return lo


def cut_rereads(words, slots, baseline, cut):
    """Minimize carry at one cut with all baseline read slots held fixed."""
    occupied = [set() for _ in slots]
    optional = [[] for _ in slots]
    first = {}
    for key, slot, last in baseline:
        word = words[key]
        occupied[word.bank].add(slot)
        if not slot < cut < last:
            continue
        index = bisect_right(word.uses, cut)
        ready = max(cut, word.ready)
        deadline = min(word.expiry, word.uses[index])
        if ready < deadline:
            optional[word.bank].append((deadline, ready, key))
            first[key] = word.uses[index - 1] if index else None
    replacement = {}
    for bank, jobs in enumerate(optional):
        if jobs:
            free = tuple(tick for tick in slots[bank] if tick not in occupied[bank])
            replacement.update(match_available(free, jobs, cut))
    result = []
    for key, slot, last in baseline:
        if key in replacement:
            if first[key] is not None:
                result.append((key, slot, first[key]))
            result.append((key, replacement[key], last))
        else:
            result.append((key, slot, last))
    extra = sum(first[key] is not None for key in replacement)
    assert len(result) == len(baseline) + extra
    return result, len(replacement)


def validate_trace(words, slots, trace):
    occupied = set()
    parts = [[] for _ in words]
    for key, slot, last in trace:
        word = words[key]
        assert word.ready <= slot < min(word.expiry, last)
        index = bisect_right(slots[word.bank], slot)
        assert index > 0 and slots[word.bank][index - 1] == slot
        assert (word.bank, slot) not in occupied
        occupied.add((word.bank, slot))
        parts[key].append((slot + 1, last))
    for word, intervals in zip(words, parts, strict=True):
        assert all(any(begin <= use <= end for begin, end in intervals) for use in word.uses)


def compare_launch(words, slots, launch, issue_finish):
    shifted = shift(words, launch)
    end = launch + issue_finish
    baseline = latest_schedule(shifted, slots, ((),) * len(words))
    assert baseline is not None
    validate_trace(shifted, slots, baseline)
    live = occupancy(baseline, end)
    peak = max(live)
    candidates = sorted(range(end + 1), key=lambda tick: (-live[tick], tick))
    chosen = sorted(set(candidates[:3]) | {launch, end // 2, end})
    cut_tests = []
    for cut in chosen:
        lower = reload_bound(shifted, slots, cut)
        trace, removed = cut_rereads(shifted, slots, baseline, cut)
        final = occupancy(trace, end)
        assert lower <= final[cut] == live[cut] - removed
        validate_trace(shifted, slots, trace)
        cut_tests.append(dict(cut=cut, lower=lower, before=live[cut], after=final[cut],
                              peak=max(final), reads=len(trace)))
    best = min([(peak, len(baseline)), *((result["peak"], result["reads"]) for result in cut_tests)])
    intervals = gap_intervals(shifted, slots)
    floors = {cap: read_floor(live, cap, intervals) for cap in sorted({best[0], peak * 3 // 4, peak // 2})}
    assert floors[best[0]] is not None and floors[best[0]] + len(baseline) <= best[1]
    return dict(extra_read_floors=floors, launch=launch, last_issue=end, peak=peak, reads=len(baseline),
                capacity_bound=max(cut["lower"] for cut in cut_tests),
                attainable_peak=best[0], attainable_reads=best[1], cuts=cut_tests)


def path(pitch, channels, groups, write_gap, shared, width, issue_gap, mode, burst=1):
    packets = request_sequence(channels, width, mode)
    uses = defaultdict(list)
    for index, packet in enumerate(packets):
        # All operands for a fast-clock beat group must be usable by the
        # start of its enclosing bank tick.
        stamp = index * issue_gap // burst
        for word in packet:
            if not uses[word] or uses[word][-1] != stamp:
                uses[word].append(stamp)
    words, slots = source_map(uses, pitch, channels, groups, write_gap, shared)
    launch = earliest(words, slots)
    result = dict(issues=len(packets), distinct_words=len(words), references=sum(map(len, packets)))
    result["launches"] = [] if launch is None else [
        compare_launch(words, slots, start, (len(packets) - 1) * issue_gap // burst)
        for start in (launch, launch + 16)
    ]
    return result


def compare():
    cases = []
    for pitch, channels, groups, (gap, shared), width, issue_gap in product(
            (24, 192), (32, 64, 128), (1, 2), ((1, False), (1, True), (2, True)), (128, 256), (1, 4)):
        routes = {mode: path(pitch, channels, groups, gap, shared, width, issue_gap, mode) for mode in MODES}
        assert routes["im2col"]["distinct_words"] == routes["winograd"]["distinct_words"]
        cases.append(dict(pitch=pitch, channels=channels, groups=groups, write_gap=gap,
                          shared=shared, width=width, issue_gap=issue_gap, routes=routes))
    return cases



def burst_comparison():
    cases = []
    for channels, shared, width, burst in product((32, 64, 128), (False, True), (128, 256), (2, 5, 10)):
        routes = {mode: path(24, channels, 2, 1, shared, width, 1, mode, burst=burst) for mode in MODES}
        assert routes["im2col"]["distinct_words"] == routes["winograd"]["distinct_words"]
        cases.append(dict(pitch=24, channels=channels, groups=2, write_gap=1, shared=shared,
                          width=width, packets_per_tick=burst, routes=routes))
    return cases
