"""Schedule guarded matrix tails among other useful issues in a bounded cohort."""

from dataclasses import dataclass
from itertools import product

from fragment_transport import transfer


WIDE_WORDS = 8
WORD_BYTES = 32
RESULT_BYTES = 512
PACKET_BYTES = 260
ISSUES = 6
PREFIX_ISSUES = 4


@dataclass(frozen=True)
class Profile:
    matrix_ticks: int = 1
    observer_rate: int = 128
    guard_ticks: int = 4
    pack_ticks: int = 2
    write_ticks: int = 1
    result_read_ticks: int = 0
    result_calendar: str = ""


@dataclass(frozen=True)
class Task:
    when: int
    pair: int
    kind: str
    word: int
    work: int


def peak(intervals):
    changes = {}
    for start, stop, count in intervals:
        assert stop >= start
        changes[start] = changes.get(start, 0) + count
        changes[stop] = changes.get(stop, 0) - count
    live = most = 0
    for time in sorted(changes):
        live += changes[time]
        assert live >= 0
        most = max(most, live)
    assert live == 0
    return most


def resident_lower_bound(releases, ticks):
    """Exact wide matrix completion without optional observer or storage limits."""
    ready = sorted(words[i] for words in releases for i in range(WIDE_WORDS - 1, len(words), WIDE_WORDS))
    return max(when + (len(ready) - n) * ticks for n, when in enumerate(ready))


def packing(releases, eligible, latency):
    # A shared converter accepts at most one right-row tail each tick.
    clock = 0
    events = {}
    for pair in eligible:
        row = 2 * pair + 1
        start = max(clock, releases[row][-1] + 1)
        events[pair] = start + latency
        clock = start + 1
    return events


class Observations:
    def __init__(self, tasks, rate):
        self.tasks = list(tasks)
        self.rate = rate
        self.done = {}
        self.spent = 0
        self.cut = {}
        self.partial = {}

    def add(self, task):
        self.tasks.append(task)

    def advance(self, now):
        credit = self.rate
        self.tasks.sort(key=lambda t: (t.when, t.pair, t.kind, t.word))
        pending = []
        for task in self.tasks:
            if task.pair in self.cut:
                continue
            if task.when > now or not credit:
                pending.append(task)
                continue
            spent = min(task.work, credit)
            self.spent += spent
            credit -= spent
            key = task.pair, task.kind, task.word
            if spent < task.work:
                pending.append(Task(task.when, task.pair, task.kind, task.word, task.work - spent))
                self.partial[key] = now + 1
            else:
                self.done[key] = now + 1
        self.tasks = pending

    def stop(self, pair, now):
        self.cut[pair] = now

    def ends(self, pair, kind, word):
        key = pair, kind, word
        return self.done.get(key, self.partial.get(key))


def initial_tasks(releases, packed):
    tasks = []
    for pair, ready in packed.items():
        rhs = releases[2 * pair + 1]
        for word in range(32, 48):
            tasks.append(Task(rhs[word], pair, "raw", word, 16))
        tasks.append(Task(ready, pair, "residual", 0, 256))
    return tasks


def guard_ready(observer, pair, hint, guard):
    stamps = [observer.ends(pair, "raw", w) for w in range(32, 48)]
    stamps.extend((observer.ends(pair, "residual", 0), observer.ends(pair, "anchor", 0)))
    if hint is None or any(x is None for x in stamps):
        return None
    if not all((pair, "raw", w) in observer.done for w in range(32, 48)):
        return None
    if any((pair, key, 0) not in observer.done for key in ("residual", "anchor")):
        return None
    return max(hint, *stamps) + guard


def simulate(releases, admitted, profile, priority="protected", hint_delay=1, observe=True, oracle=False):
    """Run the issue/observer clocks and reserve values through their last reads.

    The decision is nonblocking: work already owed by the cohort can run
    while the observer works. If no such issue is ready, an uncertified
    candidate is issued wide on the same tick.
    """
    assert len(releases) == 2 * len(admitted)
    assert all(len(words) == 48 and tuple(sorted(words)) == tuple(words) for words in releases)
    assert priority in ("fifo", "protected")
    pair_ids = tuple(range(len(admitted))) if observe else ()
    packed = ({pair: releases[2 * pair + 1][-1] for pair in pair_ids} if oracle
              else packing(releases, pair_ids, profile.pack_ticks))
    station = Observations(() if oracle else initial_tasks(releases, packed), profile.observer_rate)
    cursor = [0] * len(releases)
    ready = [tuple(words[i] for i in range(7, 48, 8)) for words in releases]
    consumed = [dict() for _ in releases]
    first = [None] * len(releases)
    prefix_end = [None] * len(releases)
    full_end = [None] * len(releases)
    write_end = [None] * len(releases)
    prefix_reported = set()
    observed = set()
    anchor_reads = {}
    available = tail_egress = anchor_port = 0
    switches = []
    issues = []
    now = 0
    while not all(step == ISSUES for step in cursor):
        assert now < 32768
        for pair in (() if oracle else packed):
            left, right = 2 * pair, 2 * pair + 1
            if prefix_end[right] is not None and prefix_end[right] <= now:
                prefix_reported.add(pair)
            if (pair in prefix_reported and pair not in observed and pair not in station.cut
                    and full_end[left] is not None and full_end[left] <= now):
                time = max(full_end[left], prefix_end[right])
                if profile.result_read_ticks:
                    start = max(anchor_port, time)
                    anchor_port = transfer(start, profile.result_read_ticks, "R", profile.result_calendar)
                    anchor_reads[pair] = start, anchor_port
                    time = anchor_port
                station.add(Task(time, pair, "anchor", 0, 3 * 128))
                observed.add(pair)
        # Work performed during tick now becomes visible at tick now+1.
        if now >= available:
            candidates = [i for i, step in enumerate(cursor) if step < ISSUES and ready[i][step] <= now]
            if candidates:
                def order(index):
                    optional = index % 2 == 1 and cursor[index] == PREFIX_ISSUES
                    return (optional if priority == "protected" else False, ready[index][cursor[index]], index)

                row = min(candidates, key=order)
                pair = row // 2
                step = cursor[row]
                enable = False
                if row % 2 and step == PREFIX_ISSUES and pair in packed:
                    hint = prefix_end[row] + hint_delay
                    conclusive = 0 if oracle else guard_ready(station, pair, hint, profile.guard_ticks)
                    enable = (admitted[pair] and conclusive is not None and conclusive <= now and packed[pair] <= now)
                    station.stop(pair, now)
                    if enable:
                        switches.append(pair)
                advance = 2 if enable else 1
                available = now + profile.matrix_ticks
                if first[row] is None:
                    first[row] = now
                for word in range(step * WIDE_WORDS, (step + advance) * WIDE_WORDS):
                    consumed[row][word] = available
                cursor[row] += advance
                issues.append((row, step, advance, now, available))
                if cursor[row] == PREFIX_ISSUES:
                    prefix_end[row] = available
                if cursor[row] == ISSUES:
                    full_end[row] = available
                    tail_egress = transfer(max(tail_egress, available), profile.write_ticks, "W", profile.result_calendar)
                    write_end[row] = tail_egress
        station.advance(now)
        now += 1

    copies = []
    for pair, (start, _) in anchor_reads.items():
        end = station.ends(pair, "anchor", 0)
        if end is None:
            end = station.cut[pair]
        if end > start:
            # Account for the in-flight and completed observer copies. A
            # canceled read may reserve service but has no later consumer.
            copies.append((start, max(start, min(end, station.cut[pair])), 2 * RESULT_BYTES))

    raw = []
    packets = []
    outputs = []
    for row, words in enumerate(releases):
        pair = row // 2
        for i, stamp in enumerate(words):
            stop = consumed[row][i]
            if i >= 32 and row % 2 and pair in packed:
                stop = max(stop, station.ends(pair, "raw", i) or 0)
                if packed[pair] <= station.cut[pair]:
                    stop = max(stop, packed[pair], station.ends(pair, "residual", 0) or 0)
            raw.append((stamp, stop, WORD_BYTES))
        if row % 2 and pair in packed and packed[pair] < station.cut[pair]:
            end = full_end[row] if pair in switches else station.cut[pair]
            packets.append((packed[pair], end, PACKET_BYTES))
        transfer_end = min(anchor_reads[pair][1], station.cut[pair]) if pair in anchor_reads else 0
        last = max(write_end[row], station.ends(pair, "anchor", 0) or 0, transfer_end)
        outputs.append((first[row], last, RESULT_BYTES))
    result = dict(matrix=available, last=tail_egress, switches=switches, issues=len(issues),
                  raw_peak=peak(raw), argument_peak=peak([*raw, *packets]), result_peak=peak(outputs),
                  observer_work=station.spent, trace=issues)
    if profile.result_read_ticks:
        result.update(anchor_copy_peak=peak(copies), result_with_copy_peak=peak([*outputs, *copies]))
    return result


def controls():
    checked = 0
    for pairs, cadence, matrix in product((1, 2, 4), (0, 3, 6), (1, 4)):
        releases = [tuple(1 + row * cadence + (n // 8 if cadence else 0) for n in range(48))
                    for row in range(2 * pairs)]
        prof = Profile(matrix_ticks=matrix, guard_ticks=2)
        baseline = simulate(releases, [False] * pairs, prof, "fifo", observe=False)
        assert baseline["matrix"] == resident_lower_bound(releases, matrix)
        ordered = simulate(releases, [False] * pairs, prof)
        assert ordered["matrix"] == baseline["matrix"] and ordered["last"] >= baseline["last"]
        for mask in range(1 << pairs):
            allowed = [bool(mask & (1 << i)) for i in range(pairs)]
            candidate = simulate(releases, allowed, prof)
            assert all(allowed[p] for p in candidate["switches"])
            assert candidate["issues"] + len(candidate["switches"]) == 12 * pairs
            assert candidate["matrix"] <= baseline["matrix"]
            assert candidate["raw_peak"] <= candidate["argument_peak"]
            checked += 1
    return checked
