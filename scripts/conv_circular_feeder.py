"""Exact source-read frontiers under periodic writes and address reuse."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_bank_deadlines import ROOT, bounds, cache_peak, requests


PROTOCOL = ROOT / "data/conv-circular-feeder-20261216/protocol.json"
AXES = ("row_pitches", "channel_words", "ring_depths", "layouts", "write_gaps", "ports")
MODES = ("im2col", "winograd")


def source_windows(words, pitch, channels, depth, layout, write_gap, rules):
    per_packet = rules["words_per_packet"]
    phase = depth - 3
    windows = {}
    for y, x, channel in words:
        packet, lane = divmod((y * pitch + x) * channels + channel, per_packet)
        packet += phase
        bank = lane
        if layout == "alternating":
            bank += per_packet * (packet % 2)
        windows[y, x, channel] = (bank, packet * write_gap + 1, (packet + depth) * write_gap)
    return windows


def free_slots(windows, layout, write_gap, port, rules):
    per_packet = rules["words_per_packet"]
    horizon = max(expiry for _, _, expiry in windows.values())
    calendars = []
    for bank in range(rules["banks"]):
        def available(tick):
            if port == "separate" or tick % write_gap:
                return True
            group = (tick // write_gap) % 2 if layout == "alternating" else 0
            return bank // per_packet != group

        calendars.append([tick for tick in range(horizon) if available(tick)])
    return calendars


def place_reads(jobs, calendars, launch):
    free = [row.copy() for row in calendars]
    reads = {}
    for release, bank, expiry, first, word in jobs:
        latest = min(expiry, launch + first) - 1
        slots = free[bank]
        index = bisect_right(slots, latest) - 1
        if index < 0 or slots[index] < release:
            return None
        reads[word] = slots.pop(index)
    return reads


def frontier(first, last, windows, calendars, gap, count):
    jobs = sorted(((release, bank, expiry, first[word], word)
                   for word, (bank, release, expiry) in windows.items()), reverse=True)
    lo = max(release + 1 - first[word] for release, _, _, _, word in jobs)
    hi = max(expiry for _, _, expiry in windows.values())
    best_peak = len(windows) + 1
    points = []
    # Beyond hi, address expiry caps every read deadline. The same
    # optimal reads then stay live at least as long as they do at hi.
    for launch in range(max(0, lo), hi + 1):
        reads = place_reads(jobs, calendars, launch)
        if reads is None:
            continue
        peak = cache_peak(reads, last, launch)
        if peak < best_peak:
            forced_reads = {word: expiry - 1 for word, (_, _, expiry) in windows.items()
                            if expiry < launch + last[word]}
            forced_peak = cache_peak(forced_reads, last, launch)
            points.append([launch, launch + gap * (count - 1), peak, forced_peak])
            best_peak = peak
    return points


def finish(gaps, budget):
    return min((end for points in gaps.values() for _, end, peak, _ in points
                if budget is None or peak <= budget), default=None)


def operands(channels, rules, mode):
    # The existing square request generator uses raster tile order.
    size = rules["output_columns"] + 2
    lanes = rules["words_per_packet"]
    full = requests(size, channels, lanes, mode)
    per_tile = 4 * ((9 * channels + lanes - 1) // lanes)
    if mode == "winograd":
        per_tile = 16 * ((channels + lanes - 1) // lanes)
    return [next(full) for _ in range(per_tile * (rules["output_columns"] // 2))]


def experiment(rules):
    entries, totals = [], Counter()
    for setting in product(*(rules[key] for key in AXES)):
        pitch, channels, depth, layout, write_gap, port = setting
        modes = {}
        for mode in MODES:
            sequence = operands(channels, rules, mode)
            gaps = {}
            for gap in rules["issue_gaps"]:
                first, last = bounds(sequence, gap)
                windows = source_windows(first, pitch, channels, depth, layout, write_gap, rules)
                calendars = free_slots(windows, layout, write_gap, port, rules)
                gaps[str(gap)] = frontier(first, last, windows, calendars, gap, len(sequence))
            modes[mode] = {"issues": len(sequence), "unique_reads": len(windows), "gaps": gaps}
        paired = {}
        for budget in [None, *rules["cache_budgets"]]:
            direct, wino = (finish(modes[mode]["gaps"], budget) for mode in MODES)
            paired[str(budget)] = [direct, wino]
            outcome = "tie"
            if direct is None and wino is None:
                outcome = "neither"
            elif wino is None or (direct is not None and direct < wino):
                outcome = "im2col"
            elif direct is None or wino < direct:
                outcome = "winograd"
            totals[f"{budget}/{outcome}"] += 1
        entries.append({"setting": setting, "modes": modes, "paired": paired})
    return {"entries": entries, "totals": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    report = experiment(json.loads(raw))
    report["protocol_sha256"] = sha256(raw).hexdigest()
    target.mkdir(parents=True, exist_ok=False)
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(report["totals"], flush=True)


if __name__ == "__main__":
    main()
