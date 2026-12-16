"""Verify minimal speculative DMA with a two-epoch reconstruction and replay."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from causal_prefetch_prefix import MODES, recipe_for, settings, sources


def forward(ready, stages, traversal, decision, load):
    free = Counter()
    ends = {}
    for tile, step in traversal:
        engine, duration = stages[step]
        start = ready[tile] if step == 0 else ends[tile, step - 1]
        if tile == 0 and step == 0:
            start = max(start, decision)
        if tile == 0 and step == 1:
            start = max(start, decision + load)
        if duration:
            start = max(start, free[engine])
            free[engine] = start + duration
        ends[tile, step] = start + duration
    final = len(stages) - 1
    return ends[0, final], max(ends[tile, final] for tile in range(len(ready)))


def ordered(stages, tiles):
    return [(diagonal - step, step) for diagonal in range(tiles + stages - 1) for step in range(stages)
            if 0 <= diagonal - step < tiles]


def within(times, limits):
    first, last = times
    return first <= limits[0] and last <= limits[1]


def first_true(upper, predicate):
    if not predicate(upper):
        return None
    lower = -1
    while upper - lower > 1:
        value = (lower + upper) // 2
        if predicate(value):
            upper = value
        else:
            lower = value
    return upper


def prepare(model, schedule):
    stages = {mode: recipe_for(model["condition"], mode) for mode in MODES}
    sizes = {len(row) for row in stages.values()}
    width, = sizes
    ready = model["ready"]
    traversal = ordered(width, len(ready))
    timing = {key: forward(ready, plan, traversal, 0, 0) for key, plan in stages.items()}
    for row in schedule["paths"]:
        assert timing[row["mode"]] == (row["first"], row["last"])
    direct = timing["direct"]
    stop = first_true(direct[1] + 1,
                      lambda b: not within(forward(ready, stages["direct"], traversal, b, 0), direct)) - 1
    return ready, traversal, stages, timing, stop


def requirements(model, prepared, safe, delay, release, first_slack, target, total):
    ready, traversal, stages, timings, cutoff = prepared
    one, two = model["promoted"]
    detect = [delay + max(one, two), delay + one, delay + one, delay + max(one, two)]
    first, last = timings["direct"]
    first += first_slack
    limits = (first, last - 1)
    if target == "warm":
        fastest = [t[1] for mode, t in timings.items() if mode != "direct" and t[0] <= first and t[1] < last]
        if fastest:
            limits = (first, min(fastest))
    branch_end = [min(d, cutoff) for d in detect]
    required = []
    for phase, d in enumerate(detect):
        option = None
        if safe[phase] and d <= cutoff:
            cap = min(max(d - release, 0), total)

            def admissible(preloaded):
                return any(within(forward(ready, stages[mode], traversal, d, total - preloaded), limits)
                           for mode in MODES[1:])

            option = first_true(cap, admissible)
        required.append(option)
    return limits, branch_end, min(detect[1], cutoff), required


def expected_prefix(stops, split, needs, release):
    # One common decision history exists before the first probe. The only
    # surviving history after the first probe contains the two zero readings.
    waiting_after = [i for i, stop in enumerate(stops) if stop > split]
    first_epoch_count = max((value - max(0, stops[i] - max(release, split))
                             for i, value in enumerate(needs) if value is not None), default=0)
    first_epoch_count = max(first_epoch_count, 0)
    assert first_epoch_count <= max(0, split - release)
    prefix = list(range(split - first_epoch_count, split))
    schedule = [prefix.copy() for _ in stops]
    if waiting_after:
        assert waiting_after == [0, 3]
        end, = {stops[i] for i in waiting_after}
        wanted = max((needs[i] or 0 for i in waiting_after))
        transfers = max(0, wanted - first_epoch_count)
        assert transfers <= max(0, end - max(release, split))
        for i in waiting_after:
            schedule[i].extend(range(end - transfers, end))
    return schedule


def audit_case(spec, model, prepared, safe, record, totals, examples):
    condition, delay, release, slack, target, stops, needs, deadlines, sent = record
    total = spec["missing_weight_tokens"]
    assert condition == model["condition"]
    limits, endings, split, required = requirements(model, prepared, safe, delay, release, slack, target, total)
    assert stops == endings and needs == required and deadlines == list(limits)
    assert sent == expected_prefix(stops, split, needs, release)
    eager = any(req is not None and req > 0 for req in needs)
    ready, traversal, stages, timings, _ = prepared
    key = f"{target}/first_slack_{slack}"
    for phase, (loaded, goal, time) in enumerate(zip(sent, needs, stops, strict=True)):
        amount = len(loaded)
        assert amount <= total and loaded == sorted(set(loaded)) and all(release <= t < time for t in loaded)
        totals[key + "/phases"] += 1
        totals[key + "/winograd_numerically_safe"] += safe[phase]
        totals[key + "/prefetch_tokens"] += amount
        eager_tokens = min(total, max(0, time - release)) if eager else 0
        assert amount <= eager_tokens or amount == 0
        totals[key + "/eager_tokens"] += eager_tokens
        if goal is None:
            finish = forward(ready, stages["direct"], traversal, time, 0)
            assert within(finish, timings["direct"])
            totals[key + "/rejected_prefetch_tokens"] += amount
            totals[key + "/rejected_eager_tokens"] += eager_tokens
            continue
        assert amount >= goal
        finish = [forward(ready, stages[mode], traversal, time, total - amount) for mode in MODES[1:]]
        assert safe[phase] and any(within(result, limits) for result in finish)
        totals[key + "/strict_target_passes"] += 1
        totals[key + "/without_prefetch"] += goal == 0
        if goal:
            example = dict(condition=condition, comparator=delay, release=release, first_slack=slack, target=target,
                           commit=stops, minimum=needs, deadlines=deadlines, sent=sent, phase=phase, finish=finish,
                           direct=timings["direct"])
            examples.setdefault(key, example)
            if condition == [8, 64, "channel", "1p", 128, 2, 4, 2] and delay == release == 0:
                examples.setdefault(key + "/canonical", example)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    records = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))["cases"]
    spec, models, safe = sources()
    prepared = [prepare(model, schedule) for model, schedule in models]
    counts = Counter()
    examples = {}
    for (index, condition, *rest), record in zip(settings(spec, models), records, strict=True):
        assert [condition, *rest] == record[:5]
        audit_case(spec, models[index][0], prepared[index], safe, record, counts, examples)
    report = dict(settings=len(records), counts=counts, examples=examples)
    (target / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}), flush=True)


if __name__ == "__main__":
    main()
