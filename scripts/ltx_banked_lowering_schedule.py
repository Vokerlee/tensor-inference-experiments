"""Join learned LTX convolution errors with bounded bank and retirement schedules."""

import argparse
from bisect import bisect_left
from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from heapq import heappop, heappush
from itertools import permutations, product
import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile

from conv_bank_deadlines import SUPPORT, bank_of, bounds, latest


ROOT = Path(__file__).resolve().parents[1]
LEDGER = "reports/statistics/2026-12-02-ltx-encoded-convolution-controls"
COMPACT = "ltx-encoded-controls-compact-20261202/report.json.gz"
RECEIVER = "reports/statistics/2026-12-17-ltx-lowering-receiver-comparison/evidence.zip"
MODES = ("direct-im2col", "spatial-f2")
PATCH = (4, 6, 6)
BANKS = 8
DEPTH = 512
WORD_VALUES = 16
WORD_BYTES = 2 * WORD_VALUES
K_WORDS = 256 // WORD_VALUES
LHS_BYTES = 256 + 4
RHS_BYTES = 128 * (256 + 4)
OPERAND_BYTES = 2**21
RESULT_BYTES = 2**21


def groups(mode, chunks):
    """Use archive K order within a tile, and a common spatial tile order."""
    for t, y, x in product(range(2), (0, 2), (0, 2)):
        packets = []
        if mode == MODES[0]:
            for a, b in product(range(2), repeat=2):
                words = [((t + z) * 6 + y + a + i, x + b + j, k)
                         for z, i, j, k in product(range(3), range(3), range(3), range(chunks))]
                packets.extend(((0, offset // K_WORDS), tuple(words[offset:offset + K_WORDS]))
                               for offset in range(0, len(words), K_WORDS))
        else:
            terms = list(product(range(3), range(chunks)))
            for plane, (ys, xs) in enumerate(product(SUPPORT, repeat=2)):
                for offset in range(0, len(terms), K_WORDS):
                    words = tuple(((t + z) * 6 + y + i, x + j, k)
                                  for z, k in terms[offset:offset + K_WORDS]
                                  for i, j in product(ys, xs))
                    packets.append(((plane, offset // K_WORDS), words))
        yield packets


def source(chunks, layout, write_gap):
    writes = [[] for _ in range(BANKS)]
    cycle = 0
    for row, col in product(range(PATCH[0] * PATCH[1]), range(PATCH[2])):
        slots = [cycle] * BANKS
        for chunk in range(chunks):
            word = (row, col, chunk)
            bank = bank_of(word, BANKS, layout)
            writes[bank].append((slots[bank], word))
            slots[bank] += write_gap
        cycle = max(slots)
    birth, overwrite = {}, {}
    for queue in writes:
        for index, (slot, word) in enumerate(queue):
            birth[word] = slot + 1
            overwrite[word] = queue[index + DEPTH][0] if index + DEPTH < len(queue) else None
    return birth, overwrite, [set(slot for slot, _ in queue) for queue in writes]


def windows(birth, overwrite, first, start, layout):
    jobs = [[] for _ in range(BANKS)]
    for word, release in birth.items():
        deadline = start + first[word]
        if overwrite[word] is not None:
            deadline = min(deadline, overwrite[word])
        jobs[bank_of(word, BANKS, layout)].append((deadline, release, word))
    return jobs


def overload(jobs, busy):
    """An independent forward EDF check and a verifiable interval witness."""
    for bank, (job_set, writes) in enumerate(zip(jobs, busy, strict=True)):
        ordered = sorted((release, deadline, word) for deadline, release, word in job_set)
        for release, deadline, word in ordered:
            if release >= deadline:
                return dict(bank=bank, empty=[release, deadline - 1], word=word)
        pending = []
        served = []
        index = 0
        for cycle in range(max(deadline for _, deadline, _ in ordered) + 1):
            while index < len(ordered) and ordered[index][0] <= cycle:
                release, deadline, word = ordered[index]
                heappush(pending, (deadline, release, word))
                index += 1
            if pending and pending[0][0] <= cycle:
                deadline = pending[0][0]
                first = 1 + next((slot for slot, stop in reversed(served) if stop > deadline), -1)
                unavailable = sorted(writes)
                demand = sum(r >= first and d <= deadline for r, d, _ in ordered)
                occupied = bisect_left(unavailable, deadline) - bisect_left(unavailable, first)
                capacity = deadline - first - occupied
                assert demand > capacity
                return dict(bank=bank, interval=[first, deadline - 1], demand=demand, capacity=capacity)
            if cycle not in writes:
                deadline = heappop(pending)[0] if pending else float("inf")
                served.append((cycle, deadline))
        assert index == len(ordered) and not pending
    return None


def peak(intervals):
    events = Counter()
    for begin, end, size in intervals:
        assert begin <= end
        events[begin] += size
        events[end] -= size
    live = high = 0
    for time in sorted(events):
        live += events[time]
        high = max(high, live)
    assert live == 0
    return high


@lru_cache(maxsize=None)
def feed(mode, channels, layout, shared, write_gap, pitch):
    chunks = channels // WORD_VALUES
    assert channels == chunks * WORD_VALUES
    group_plan = tuple(groups(mode, chunks))
    flat = [words for group in group_plan for _, words in group]
    first, last = bounds(flat, pitch)
    birth, overwrite, writes = source(chunks, layout, write_gap)
    assert first.keys() == birth.keys()
    occupied = writes if shared else [set() for _ in writes]
    high = max(birth.values()) + max(map(len, writes))

    def solve(start):
        jobs = windows(birth, overwrite, first, start, layout)
        return latest(jobs, occupied, 0, shared)

    if solve(high) is None:
        failure = overload(windows(birth, overwrite, first, high, layout), occupied)
        assert failure is not None
        return None, dict(bank_failure=failure, tested_start=high)
    low = 0
    while low < high:
        mid = (low + high) // 2
        if solve(mid) is None:
            low = mid + 1
        else:
            high = mid
    reads = solve(low)
    assert reads.keys() == birth.keys()
    assert overload(windows(birth, overwrite, first, low, layout), occupied) is None
    for word, slot in reads.items():
        before_overwrite = overwrite[word] is None or slot < overwrite[word]
        assert birth[word] <= slot < low + first[word] and before_overwrite
    previous = overload(windows(birth, overwrite, first, low - 1, layout), occupied)
    assert previous is not None
    cache = peak((slot + 1, low + last[word], WORD_BYTES) for word, slot in reads.items())
    return group_plan, dict(first_prepare=low, prep_pitch=pitch, one_tick_earlier=previous,
                            raw_read_bytes=len(reads) * WORD_BYTES, raw_copy_peak=cache)


@lru_cache(maxsize=None)
def service(key, channels, panels, order, matrix_ticks, return_ticks, placement, result_cap):
    mode, layout, ports, gap, price = key
    group_plan, feeder = feed(mode, channels, layout, ports == "shared", gap, price)
    entries = len(group_plan[0])
    assert all(len(group) == entries for group in group_plan)
    reserve = len(group_plan) * entries * LHS_BYTES
    rhs_slots = (OPERAND_BYTES - reserve) // RHS_BYTES
    assert rhs_slots > 0
    block_cache = OrderedDict()
    tick = misses = returns = adds = 0
    link = inverse = 0
    launches, complete = [], []
    schedule = (product(range(panels), range(len(group_plan))) if order == "panel-major"
                else ((panel, tile) for tile, panel in product(range(len(group_plan)), range(panels))))
    packets_per_result = 4 if mode == MODES[0] else 16
    assert entries % packets_per_result == 0
    # Reserve both plane sums and the inverse destination for each live group.
    record = (packets_per_result + (4 if mode == MODES[1] else 0)) * 512
    credits = result_cap // record if result_cap else 1
    assert credits >= 1
    for group_index, (panel, tile) in enumerate(schedule):
        if group_index >= credits:
            tick = max(tick, complete[group_index - credits])
        launches.append(tick)
        for index, (weight, _) in enumerate(group_plan[tile]):
            prepared = feeder["first_prepare"] + (tile * entries + index) * feeder["prep_pitch"]
            prepared += 2 if mode == MODES[0] else 6
            tick = max(tick, prepared)
            key = (panel, weight)
            if key not in block_cache:
                if len(block_cache) == rhs_slots:
                    block_cache.popitem(last=False)
                block_cache[key] = None
                misses += 1
                tick += ceil(RHS_BYTES / 4096)
            block_cache.move_to_end(key)
            tick += matrix_ticks
        # Local K reductions produce one vector per spatial position or plane.
        # The inverse and link stages can advance on earlier groups while the
        # matrix engine works on a later group with a reserved result credit.
        inverse_adds = 0 if mode == MODES[0] else 24
        emitted = 4 if placement == "local" else packets_per_result
        returns += emitted
        inverse_ticks = ceil(inverse_adds / 4)
        if placement == "local":
            inverse = max(tick, inverse) + inverse_ticks
            link = max(inverse, link) + return_ticks * emitted
            finish = link
        else:
            link = max(tick, link) + return_ticks * emitted
            inverse = max(link, inverse) + inverse_ticks
            finish = inverse
        adds += inverse_adds
        complete.append(finish)
    result_peak = peak((begin, end, record) for begin, end in zip(launches, complete, strict=True))
    assert result_peak <= record * credits
    return dict(first_spatial_group=complete[0], last_spatial_group=complete[-1], rhs_loads=misses,
                rhs_bytes=misses * RHS_BYTES, array_lhs_bytes=panels * entries * len(group_plan) * 256,
                fp32_return_bytes=returns * 512, inverse_vector_adds=adds, operand_reserved=reserve,
                rhs_slots=rhs_slots, completed_spatial_vectors=32 * panels,
                result_peak=result_peak, result_record=record)


def controls():
    # Greedy reverse matching and forward interval witnesses must agree even
    # under write masks. These small cases cover feasible and impossible jobs.
    checked = 0
    for releases in product(range(3), repeat=3):
        for stops in product(range(1, 4), repeat=3):
            jobs = [[(stop, release, i) for i, (stop, release) in enumerate(zip(stops, releases))]]
            for write_mask in ({0}, {1}, {2}, set()):
                failure = overload(jobs, [write_mask])
                free = sorted(set(range(3)) - write_mask)
                feasible = any(all(r <= slot < d for slot, r, d in zip(slots, releases, stops, strict=True))
                               for slots in permutations(free, len(releases)))
                assert (failure is None) == feasible == (latest(jobs, [write_mask], 0, True) is not None)
                checked += 1
    return checked


def load():
    manifest = json.loads((ROOT / LEDGER / "index.json").read_bytes())
    ledger_path = ROOT / LEDGER / COMPACT
    ledger_bytes = ledger_path.read_bytes()
    assert any(item["archive"] == COMPACT and item["archive_sha256"] == sha256(ledger_bytes).hexdigest()
               for item in manifest["files"])
    parent = ROOT / RECEIVER
    quality_hash = sha256(parent.read_bytes()).hexdigest()
    quality_manifest = json.loads(parent.with_name("index.json").read_bytes())
    assert any(item["archive"] == parent.name and item["sha256"] == quality_hash
               for item in quality_manifest["files"])
    with ZipFile(parent) as archive:
        receiver = json.loads(gzip.decompress(archive.read("records.json.gz")))
    ledger = json.loads(gzip.decompress(ledger_bytes))["operators"]
    assert set(receiver["schemes"]) == set(MODES)
    return ledger, receiver["records"], quality_hash


def best_times(item, matrix, link, placement, cap):
    series = item["credit_series"] if cap else item["series"]
    times = []
    for order in ("panel-major", "tile-major"):
        label = f"{order}/{matrix}/{link}/{placement}"
        if label in series:
            row = series[label][str(cap)] if cap else series[label]
            times.append(row["last_spatial_group"])
    return min(times, default=None)


def compare(counts, quality, ticks, cut, tolerance):
    for region in quality:
        reference = region["reference_energy"][cut]
        admissible = [mode for mode, time in zip(MODES, ticks, strict=True) if time is not None
                      and region["modes"][mode]["sse"][cut] * tolerance**2 <= reference]
        counts["/".join(admissible) or "none"] += 1
        if len(admissible) == 2:
            winner = "tie" if ticks[0] == ticks[1] else MODES[int(ticks[1] < ticks[0])]
            counts["fastest/" + winner] += 1


def generate(ledger, quality):
    compared = defaultdict(Counter)
    outcomes = []
    operator_results = {}
    per_region = defaultdict(list)
    for row in quality:
        per_region[row["operator"]].append(row)
    for row in ledger:
        operator, channels, outputs = (row[key] for key in ("operator", "channels", "outputs"))
        panels = ceil(outputs / 128)
        assert len(per_region[operator]) == row["samples"]
        for mode, layout, ports, gap, price in product(MODES, ("aligned", "rotated"),
                                                       ("shared", "split"), (1, 2), (1, 4)):
            if mode == MODES[0] and price != 1:
                continue
            plan, metrics = feed(mode, channels, layout, ports == "shared", gap, price)
            key = (mode, layout, ports, gap, price)
            item = dict(operator=operator, mode=mode, layout=layout, ports=ports,
                        write_gap=gap, prep_pitch=price, feed=metrics, series={}, credit_series={})
            operator_results[operator, key] = item
            outcomes.append(item)
            if plan is None:
                continue
            work = next(entry for entry in row["schemes"] if entry["scheme"] == mode)
            assert panels * sum(map(len, plan)) * row["samples"] == work["integer_partial_vectors"]
            for order, matrix, link, placement in product(("panel-major", "tile-major"), (1, 4), (1, 4),
                                                           ("local", "external")):
                label = f"{order}/{matrix}/{link}/{placement}"
                serial = service(key, channels, panels, order, matrix, link, placement, 0)
                item["series"][label] = serial
                profiles = {str(cap): service(key, channels, panels, order, matrix, link, placement, cap)
                            for cap in (2**14, 2**16, RESULT_BYTES)}
                times = [serial["last_spatial_group"], *(p["last_spatial_group"] for p in profiles.values())]
                assert times == sorted(times, reverse=True)
                assert all(case["rhs_loads"] == serial["rhs_loads"] and case["first_spatial_group"] == serial["first_spatial_group"]
                           for case in profiles.values())
                item["credit_series"][label] = profiles
        for layout, ports, gap, price in product(("aligned", "rotated"), ("shared", "split"), (1, 2), (1, 4)):
            direct = operator_results[operator, (MODES[0], layout, ports, gap, 1)]
            winograd = operator_results[operator, (MODES[1], layout, ports, gap, price)]
            for matrix, link, placement, cap in product((1, 4), (1, 4), ("local", "external"),
                                                        (0, 2**14, 2**16, RESULT_BYTES)):
                ticks = [best_times(item, matrix, link, placement, cap) for item in (direct, winograd)]
                for cut, tolerance in product(("local", "relu", "x_contrast", "relu_x_contrast"), (32, 64, 128)):
                    key = f"{layout}/{ports}/{gap}/{price}/{matrix}/{link}/{placement}/{cut}/{tolerance}"
                    if cap:
                        key = f"credit-{cap}/{key}"
                    compare(compared[key], per_region[operator], ticks, cut, tolerance)
    return outcomes, dict(compared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    ledger, quality, parent = load()
    schedules, decisions = generate(ledger, quality)
    assert len(quality) == 232 and len(ledger) == 45
    assert all(sum(count for key, count in row.items() if not key.startswith("fastest/")) == 232
               for row in decisions.values())
    report = dict(quality_parent_sha256=parent, controls=checked, operators=len(ledger),
                  regions=len(quality), schedules=schedules, comparisons=decisions)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checked} small bank calendars, {len(schedules)} hardware profiles and {len(decisions)} comparisons", flush=True)


if __name__ == "__main__":
    main()
