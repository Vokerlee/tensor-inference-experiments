"""Price source rereads and shared operand reuse under finite retention."""

import argparse
from collections import Counter, defaultdict
from functools import cache
import gzip
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_bank_deadlines import ROOT, cache_peak
from conv_circular_feeder import free_slots, operands, place_reads, source_windows


DATA = ROOT / "data/operand-retention-contract-20261216/protocol.json"
CONV_RULES = ROOT / "data/conv-circular-feeder-20261216/protocol.json"
REPORTS = ROOT / "reports/statistics/2026-12-16"


def evidence(name):
    with ZipFile(REPORTS.with_name(f"2026-12-16-{name}") / "evidence.zip") as archive:
        return json.loads(gzip.decompress(archive.read("summary.json.gz")))


def grouped_jobs(uses, windows, launch, threshold):
    jobs, last = [], {}
    for word, points in uses.items():
        bank, release, overwrite = windows[word]
        groups = [[points[0]]]
        for point in points[1:]:
            previous = groups[-1][-1]
            if threshold is not None and point - previous >= threshold and launch + previous < overwrite:
                groups.append([])
            groups[-1].append(point)
        for group, points_in_group in enumerate(groups):
            first, final = points_in_group[0], points_in_group[-1]
            key = (*word, group)
            jobs.append((release, bank, overwrite, first, key))
            last[key] = final
            release = max(release, launch + final)
    return sorted(jobs, reverse=True), last


def convolution(config):
    rules = json.loads(CONV_RULES.read_bytes())
    existing = {tuple(case["setting"]): case for case in evidence("conv-circular-feeder")["entries"]}
    results = []
    for channels, depth, mode, gap in product(config["channel_words"], config["depths"],
                                               ("im2col", "winograd"), config["issue_gaps"]):
        setting = [config["row_pitch"], channels, depth, config["layout"], config["write_gap"], config["port"]]
        sequence = operands(channels, rules, mode)
        uses = defaultdict(list)
        for issue, words in enumerate(sequence):
            for word in words:
                uses[word].append(issue * gap)
        windows = source_windows(uses, *setting[:-1], rules)
        calendars = free_slots(windows, *setting[3:], rules)
        earliest = existing[tuple(setting)]["modes"][mode]["gaps"][str(gap)][0]
        launch_base, _, baseline_peak, forced = earliest
        single_intervals = {word: points[0] - 1 for word, points in uses.items()}
        final = {word: points[-1] for word, points in uses.items()}
        cross_peak = cache_peak(single_intervals, final, 0)
        trials = []
        for offset, threshold in product(config["launch_offsets"], [None, *config["split_gaps"]]):
            launch = launch_base + offset
            jobs, last = grouped_jobs(uses, windows, launch, threshold)
            reads = place_reads(jobs, calendars, launch)
            peak = None if reads is None else cache_peak(reads, last, launch)
            if peak is not None:
                assert peak >= forced
                assert len(reads) >= len(uses) + max(cross_peak - peak, 0)
            trials.append([offset, threshold, len(jobs), peak])
        assert trials[0] == [0, None, len(uses), baseline_peak]
        results.append(dict(setting=setting, mode=mode, gap=gap, first=earliest,
                            words=len(uses), cross_peak=cross_peak, trials=trials))
    return results


def row_paths(case, k, menu):
    if menu == "bf16":
        path = [[start, min(case["keys"], start + 128), "bf16"] for start in range(0, case["keys"], 128)]
        return [path] * len(case["source_scales"])
    chosen, = (plan for plan in case["plans"]
               if plan["menu"] == "direct" and plan["denominator"] == k and plan["evidence"] == "signed")
    return chosen[menu]["paths"]


def panel_paths(rows):
    catalog = {}
    paths = []
    for row in rows:
        result = []
        for start, end, mode in row:
            key = (start, end, mode == "bf16")
            result.append(catalog.setdefault(key, len(catalog)))
        paths.append(tuple(result))
    return tuple(paths), tuple(catalog)


def active(progress, ends):
    return sum(0 < pos < end for pos, end in zip(progress, ends, strict=True))


def attention_order(paths, panel_cap, row_cap):
    ends = tuple(map(len, paths))
    zero = (0,) * len(paths)
    suffix = [{end: 0} for end in ends]
    for i, row in enumerate(paths):
        for j in range(len(row) - 1, -1, -1):
            suffix[i][j] = suffix[i][j + 1] | 1 << row[j]

    @cache
    def transitions(progress):
        options = []
        for i, position in enumerate(progress):
            if position == ends[i]:
                continue
            after = (*progress[:i], position + 1, *progress[i + 1:])
            if active(after, ends) <= row_cap:
                keep = 0
                for j, at in enumerate(after):
                    keep |= suffix[j][at]
                options.append((i, after, 1 << paths[i][position], keep))
        return options

    def choices(progress, resident):
        for row, after, bit, keep in transitions(progress):
            if resident & bit:
                yield row, after, resident & keep, 0
                continue
            yield row, after, resident & keep, 1
            if bit & keep and panel_cap:
                after_cache = (resident | bit) & keep
                if after_cache.bit_count() <= panel_cap:
                    yield row, after, after_cache, 1
                else:
                    victims = after_cache ^ bit
                    while victims:
                        victim = victims & -victims
                        yield row, after, after_cache ^ victim, 1
                        victims ^= victim

    @cache
    def solve(progress, resident):
        if progress == ends:
            return 0
        future = 0
        for i, position in enumerate(progress):
            future |= suffix[i][position]
        lower = (future & ~resident).bit_count()
        best = sum(end - pos for end, pos in zip(ends, progress, strict=True))
        for _, after, kept, miss in choices(progress, resident):
            best = min(best, miss + solve(after, kept))
            if best == lower:
                break
        return best

    optimum = solve(zero, 0)
    progress, resident = zero, 0
    trace = []
    while progress != ends:
        row, after, kept, miss = next(item for item in choices(progress, resident)
                                      if item[3] + solve(item[1], item[2]) == solve(progress, resident))
        trace.append([row, kept])
        progress, resident = after, kept
    solve.cache_clear()
    transitions.cache_clear()
    return optimum, trace


def chronological_rounds(paths, groups):
    for group in groups:
        for index in range(max(len(paths[row]) for row in group)):
            for row in group:
                if index < len(paths[row]):
                    yield paths[row][index]


def serial_misses(stream, capacity):
    remaining = defaultdict(list)
    for position in range(len(stream) - 1, -1, -1):
        remaining[stream[position]].append(position)
    live, count = set(), 0
    for panel in stream:
        remaining[panel].pop()
        if panel not in live:
            count += 1
            live.add(panel)
        expired = {key for key in live if not remaining[key]}
        live.difference_update(expired)
        if len(live) > capacity:
            live.remove(max(live, key=lambda key: remaining[key][-1]))
    return count


def attention(config):
    results = []
    for case in evidence("attention-packet-selection")["cases"]:
        for k, menu in product(config["denominators"], ("bf16", "individual", "shared")):
            if k != config["denominators"][0] and menu == "bf16":
                continue
            paths, catalog = panel_paths(row_paths(case, k, menu))
            count = len(paths)
            matrix_issues = sum(map(len, paths))
            records = []
            for cap, row_cap in product(config["panel_budgets"], config["active_row_budgets"]):
                groups = [range(i, min(i + row_cap, count)) for i in range(0, count, row_cap)]
                fixed = list(chronological_rounds(paths, groups))
                misses = serial_misses(fixed, cap)
                optimum, trace = attention_order(paths, cap, row_cap)
                assert len(trace) == matrix_issues and optimum <= misses
                records.append(dict(panel_budget=cap, row_budget=row_cap, baseline=misses,
                                    optimum=optimum, trace=trace))
            results.append(dict(head=case["head"], k=k, menu=menu, paths=paths, catalog=catalog,
                                issues=matrix_issues, records=records))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    config = json.loads(DATA.read_bytes())
    result = dict(convolution=convolution(config["convolution"]), attention=attention(config["attention"]))
    target.mkdir(parents=True, exist_ok=False)
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(Counter({name: len(records) for name, records in result.items()}), flush=True)


if __name__ == "__main__":
    main()
