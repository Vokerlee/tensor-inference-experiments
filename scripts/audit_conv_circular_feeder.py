"""Replay circular source lifetimes and verify frontiers by reversed EDF."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-circular-feeder-20261216/protocol.json"
AXES = ("row_pitches", "channel_words", "ring_depths", "layouts", "write_gaps", "ports")


def deadlines(columns, nchan, width, mode, gap):
    uses = defaultdict(list)
    issue = 0
    for tile in range(columns // 2):
        if mode == "im2col":
            for y, x in product(range(2), repeat=2):
                for block in range(0, 9 * nchan, width):
                    for element in range(block, min(block + width, 9 * nchan)):
                        tap, channel = divmod(element, nchan)
                        uses[y + tap // 3, 2 * tile + x + tap % 3, channel].append(issue * gap)
                    issue += 1
        else:
            supports = [(0, 2), (1, 2), (1, 2), (1, 3)]
            for ys, xs in product(supports, repeat=2):
                for block in range(0, nchan, width):
                    for y, x, channel in product(ys, xs, range(block, min(block + width, nchan))):
                        uses[y, 2 * tile + x, channel].append(issue * gap)
                    issue += 1
    return uses, issue


def writes_by_address(uses, rules, setting):
    pitch, nchan, depth, layout, gap, port = setting
    width = rules["words_per_packet"]
    coordinate = {}

    def banks(packet):
        offset = (packet % 2) * width if layout == "alternating" else 0
        return range(offset, offset + width)

    horizon = 0
    for word in uses:
        y, x, ch = word
        packet, lane = divmod(y * pitch * nchan + x * nchan + ch, width)
        packet += depth - 3
        bank = banks(packet)[lane]
        coordinate[word] = (bank, packet % depth, packet * gap)
        horizon = max(horizon, packet + depth)

    addresses = defaultdict(list)
    busy = set()
    for packet in range(horizon + 1):
        for bank in banks(packet):
            stamp = packet * gap
            addresses[bank, packet % depth].append(stamp)
            if port == "shared":
                busy.add((bank, stamp))

    windows = {}
    for word, (bank, address, stamp) in coordinate.items():
        epochs = addresses[bank, address]
        overwrite = epochs[epochs.index(stamp) + 1]
        windows[word] = bank, stamp + 1, overwrite

    last = max(expiry for _, _, expiry in windows.values())
    calendars = [[-slot for slot in range(last - 1, -1, -1) if (bank, slot) not in busy]
                 for bank in range(rules["banks"])]
    return windows, calendars


def reversed_edf(windows, calendars, uses, launch):
    jobs = [[] for _ in calendars]
    for word, (bank, release, overwrite) in windows.items():
        low = 1 - min(overwrite, launch + uses[word][0])
        high = -release
        if low > high:
            return None
        jobs[bank].append((low, high, word))
    reads = {}
    for queue, calendar in zip(jobs, calendars, strict=True):
        if not queue:
            continue
        queue.sort()
        pending = []
        index = 0
        for slot in calendar:
            while index < len(queue) and queue[index][0] <= slot:
                _, high, word = queue[index]
                heappush(pending, (high, word))
                index += 1
            if pending:
                deadline, word = heappop(pending)
                if slot > deadline:
                    return None
                reads[word] = -slot
            if not pending and index == len(queue):
                break
        if pending or index < len(queue):
            return None
    return reads


def occupancy_peak(events):
    live = result = 0
    for tick in sorted(events):
        live += events[tick]
        result = max(result, live)
    assert live == 0
    return result


def trace(setting, rules, mode, gap, counts):
    uses, issues = deadlines(rules["output_columns"], setting[1], rules["words_per_packet"], mode, gap)
    windows, calendars = writes_by_address(uses, rules, setting)
    lo = max(release + 1 - uses[word][0] for word, (_, release, _) in windows.items())
    hi = max(overwrite for _, _, overwrite in windows.values())
    result = []
    best = len(uses) + 1
    for launch in range(max(0, lo), hi + 1):
        counts["launches"] += 1
        reads = reversed_edf(windows, calendars, uses, launch)
        if reads is None:
            continue
        live, forced = Counter(), Counter()
        for word, read in reads.items():
            _, release, overwrite = windows[word]
            first, retirement = launch + uses[word][0], launch + uses[word][-1]
            assert release <= read < min(overwrite, first)
            live[read + 1] += 1
            live[retirement] -= 1
            if overwrite < retirement:
                forced[overwrite] += 1
                forced[retirement] -= 1
        counts["feasible_launches"] += 1
        peak = occupancy_peak(live)
        lower = occupancy_peak(forced)
        assert lower <= peak
        if peak < best:
            result.append([launch, launch + gap * (issues - 1), peak, lower])
            best = peak
    counts["frontiers"] += 1
    counts["frontier_points"] += len(result)
    return issues, len(windows), result


def pair(entry, setting, rules, counts, totals, samples):
    best = {}
    caps = [None, *rules["cache_budgets"]]
    for mode in ("im2col", "winograd"):
        mode_report = entry["modes"][mode]
        arrivals = []
        for gap in rules["issue_gaps"]:
            issues, unique, points = trace(setting, rules, mode, gap, counts)
            assert mode_report["issues"] == issues
            assert mode_report["unique_reads"] == unique
            assert mode_report["gaps"][str(gap)] == points
            arrivals.extend(points)
        best[mode] = [min((end for _, end, peak, _ in arrivals if cap is None or peak <= cap),
                          default=None) for cap in caps]
        if arrivals:
            counts[f"{mode}/feasible_settings"] += 1
        if any(0 < forced == peak for _, _, peak, forced in arrivals):
            counts[f"{mode}/expiry_bound_attained"] += 1

    for j, cap in enumerate(caps):
        direct, wino = best["im2col"][j], best["winograd"][j]
        assert entry["paired"][str(cap)] == [direct, wino]
        if direct is None and wino is None:
            outcome = "neither"
        elif direct == wino:
            outcome = "tie"
        elif wino is None or (direct is not None and direct < wino):
            outcome = "im2col"
        else:
            outcome = "winograd"
        totals[f"{cap}/{outcome}"] += 1
        if setting[-1] == "shared" and setting[-2] == 1 and setting[-3] == "aligned":
            assert outcome == "neither"
            counts["continuous_aligned_shared_rejections"] += 1
        if cap is not None:
            earlier = entry["paired"]["None"]
            if None not in [*earlier, direct, wino] and (earlier[0] - earlier[1]) * (direct - wino) < 0:
                counts["strict_reversals_with_cache_cap"] += 1
                samples.setdefault(f"reversal/{cap}", entry)
        if cap is None and None not in (direct, wino):
            a = entry["modes"]["im2col"]["issues"]
            b = entry["modes"]["winograd"]["issues"]
            if (a - b) * (direct - wino) < 0:
                counts["strict_issue_service_reversals"] += 1
                samples.setdefault("issue_service_reversal", entry)


def compare_depth(entries, rules, counts, samples):
    shallow, *_, deep = rules["ring_depths"]
    caps = [None, *rules["cache_budgets"]]
    for setting, short in entries.items():
        pitch, channels, depth, layout, write_gap, port = setting
        if depth != shallow:
            continue
        long = entries[pitch, channels, deep, layout, write_gap, port]
        shift = (deep - shallow) * write_gap
        for cap in caps:
            a, b = short["paired"][str(cap)]
            c, d = long["paired"][str(cap)]
            for early, late in [(a, c), (b, d)]:
                counts["depth_monotonicity_checks"] += 1
                if early is not None:
                    assert late is not None and late - shift <= early
                elif late is not None:
                    counts[f"depth/{cap}/restored"] += 1
                    samples.setdefault(f"depth/{cap}/restored", [short, long])
            if None not in (a, b, c, d) and (a - b) * (c - d) < 0:
                counts[f"depth/{cap}/reversal"] += 1
                samples.setdefault(f"depth/{cap}/reversal", [short, long])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    rules = json.loads(raw)
    report = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    counts, totals, samples = Counter(), Counter(), {}
    settings = product(*(rules[key] for key in AXES))
    entries = {}
    for setting, entry in zip(settings, report["entries"], strict=True):
        assert tuple(entry["setting"]) == setting
        pair(entry, setting, rules, counts, totals, samples)
        entries[setting] = entry
        counts["paired_settings"] += 1
    compare_depth(entries, rules, counts, samples)
    assert totals == report["totals"]
    result = {"counts": counts, "totals": totals, "samples": samples}
    (target / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"counts": counts, "totals": totals}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
