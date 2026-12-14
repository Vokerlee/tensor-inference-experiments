"""Preserve complete cost-profile functions and strong finite controls.

All prices are declared target-score units. Scalar compiler updates are a
separate host-work ledger; no target energy or reference-acquisition gain is
inferred from this finite corpus.
"""

import argparse
from dataclasses import astuple
from itertools import product
import json
from pathlib import Path
import struct

from fixed_grid_cost_profiles import CostProfile, PairedCostProfile, Step, advance


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def save(path, value):
    path.write_text(canonical(value) + "\n")


class Rows:
    def __init__(self, path):
        self.output = path.open("w")

    def write(self, row):
        self.output.write(canonical(row) + "\n")
        self.output.flush()

    def close(self):
        self.output.close()


def prices(time, kind):
    if kind == "single":
        return time % 3, 1 + time % 2, (time + 1) % 3
    if kind == "a":
        return time % 2, 1 + time % 3, time % 3
    if kind == "b":
        return (time + 1) % 2, 1 + (2 * time) % 3, (time + 1) % 3
    raise ValueError("Unknown frozen price recipe")


def steps_for(word, thresholds, kind):
    return [Step(value, *thresholds, *prices(time, kind))
            for time, value in enumerate(word, start=1)]


def initial_table(lower, upper, mode):
    return [[value, mode, 0] for value in range(lower, upper + 1)]


def update_table(table, step):
    result = []
    for state, mode, cost in table:
        state, mode, charge = advance(state, mode, step)
        result.append([state, mode, cost + charge])
    return result


def direct_table(lower, upper, mode, steps):
    table = initial_table(lower, upper, mode)
    for step in steps:
        table = update_table(table, step)
    return table


def snapshot(profile):
    return dict(initial=[profile.maximum, profile.lower, profile.upper, profile.initial_mode],
                steps=profile.steps, startup=profile.startup, ready=profile.ready,
                cells=[list(astuple(cell)) for cell in profile.cells],
                tails=None if profile.tails is None else [list(astuple(tail)) for tail in profile.tails],
                bounds=list(profile.bounds()), replay_updates=profile.replay_updates,
                tail_updates=profile.tail_updates,
                source_word_reads=profile.replay_updates + profile.tail_updates,
                retained_prefix_words=len(profile.prefix))


def paired_snapshot(pair):
    bounds = list(pair.bounds())
    offsets = None if pair.offsets is None else [[a, b, low, high]
              for (a, b), (low, high) in sorted(pair.offsets.items())]
    return dict(a=snapshot(pair.left), b=snapshot(pair.right), offsets=offsets,
                bounds=bounds, range_groups_total=pair.range_groups)


def single_corpus(directory):
    output = Rows(directory / "single.jsonl")
    try:
        for length in range(5):
            for word in product(range(8), repeat=length):
                steps = steps_for(word, (0, 3), "single")
                for mode in (0, 1):
                    profile = CostProfile(7, 0, 7, mode)
                    for step in steps:
                        profile.append(step)
                    output.write([word, mode, snapshot(profile), direct_table(0, 7, mode, steps)])
    finally:
        output.close()


def pair_record(word, *, maximum=7, lower=0, upper=7, modes=(0, 1),
                thresholds=((0, 3), (2, 5)), zero=False):
    left = steps_for([row[0] for row in word], thresholds[0], "a")
    right = steps_for([row[1] for row in word], thresholds[1], "b")
    if zero:
        left = [Step(step.observation, step.lower, step.upper, 0, 0, 0) for step in left]
        right = [Step(step.observation, step.lower, step.upper, 0, 0, 0) for step in right]
    pair = PairedCostProfile(maximum, lower, upper, *modes)
    for a, b in zip(left, right, strict=True):
        pair.append(a, b)
    return dict(word=word, maximum=maximum, interval=[lower, upper], modes=modes,
                thresholds=thresholds, zero_prices=zero, compiled=paired_snapshot(pair),
                truth_a=direct_table(lower, upper, modes[0], left),
                truth_b=direct_table(lower, upper, modes[1], right))


def paired_corpus(directory):
    output = Rows(directory / "paired.jsonl")
    alphabet = list(product((0, 3, 7), repeat=2))
    try:
        for length in range(1, 5):
            for word in product(alphabet, repeat=length):
                output.write(pair_record(word))
    finally:
        output.close()


def pattern(index, time, maximum):
    if index == 0:
        return 1
    if index == 1:
        return maximum if time % 2 else 0
    if index == 2:
        return (53 * time + 7) % (maximum + 1)
    if index == 3:
        return time % (maximum + 1)
    raise ValueError("Unknown frozen pattern")


def long_corpus(directory):
    output = Rows(directory / "long.jsonl")
    try:
        for recipe in range(4):
            pair = PairedCostProfile(255, 0, 255, 0, 1)
            word = []
            truth_a, truth_b = initial_table(0, 255, 0), initial_table(0, 255, 1)
            for horizon in range(65):
                if horizon:
                    a = pattern(recipe, horizon - 1, 255)
                    b = pattern((recipe + 1) % 4, horizon - 1, 255)
                    word.append([a, b])
                    left = Step(a, 31, 128, *prices(horizon, "a"))
                    right = Step(b, 63, 192, *prices(horizon, "b"))
                    pair.append(left, right)
                    truth_a, truth_b = update_table(truth_a, left), update_table(truth_b, right)
                output.write(dict(recipe=recipe, horizon=horizon, word=word,
                                  compiled=paired_snapshot(pair), truth_a=truth_a, truth_b=truth_b))
    finally:
        output.close()


def wide_case(directory):
    word = [[(7919 * time + 17) % 65536, 65535 - (7919 * time + 17) % 65536]
            for time in range(32)]
    save(directory / "wide.json", pair_record(word, maximum=65535, upper=65535,
         thresholds=((8191, 32768), (16383, 49152))))


def attaining_and_past(directory):
    profile = CostProfile(7, 0, 7, 0)
    table = initial_table(0, 7, 0)
    rows = []
    for time in range(65):
        if time:
            step = Step(1, 0, 3, *prices(time, "single"))
            profile.append(step)
            table = update_table(table, step)
        rows.append(dict(time=time, compiled=snapshot(profile), truth=table))
    save(directory / "attaining.json", rows)
    final = rows[-1]["truth"]
    save(directory / "past.json", dict(initial_cost=list(range(8)),
         segment_cost=[row[2] for row in final],
         total_cost=[initial + row[2] for initial, row in enumerate(final)],
         can_discard_past=False, scope="new-segment compiler does not accept a missing prior cost"))


def word32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def value32(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def floating_case(directory):
    thresholds = []
    for time in range(1, 65):
        high = word32((0.5 + time * 2.0**-24) * 2.0**-time)
        thresholds.append([high - 1, high])
    rows = []
    for index in [*range(65), 2**23 - 1]:
        source = word32(0.5 + index * 2.0**-24)
        current, mode, contrast = source, 0, 1
        states, modes, costs = [], [], [contrast]
        for time, (low, high) in enumerate(thresholds, start=1):
            current = word32(value32(current) * 0.5)
            if value32(current) <= value32(low):
                mode = 0
            elif value32(current) >= value32(high):
                mode = 1
            contrast += (2 if time % 2 == 0 else -2) * mode
            states.append(current)
            modes.append(mode)
            costs.append(contrast)
        rows.append(dict(index=index, source_word=source, state_words=states,
                         modes=modes, contrasts=costs,
                         parity_control=1 - 2 * (min(index, 64) % 2)))
    save(directory / "floating.json", dict(threshold_words=thresholds, rows=rows,
         uniform_grid_theorem_applicable=False,
         whole_alphabet_status="HAND; retained sources, cut neighbors and endpoint only",
         interval_cells_are_general_work_lower_bound=False))


def feedback_case(directory):
    rows = []
    for initial in range(8):
        state, mode, cost = initial, 0, 0
        states, observations, modes, costs = [state], [], [mode], [cost]
        for time in range(1, 9):
            observations.append(state)
            state, mode, charge = advance(state, mode, Step(state, 0, 3, *prices(time, "single")))
            cost += charge
            states.append(state)
            modes.append(mode)
            costs.append(cost)
        rows.append(dict(initial=initial, observations=observations, states=states, modes=modes, costs=costs))
    save(directory / "feedback.json", dict(rows=rows, outside_fixed_word=True))


def edge_cases(directory):
    rows = []
    for interval in ((2, 2), (3, 4), (3, 5), (1, 6)):
        for recipe in range(4):
            word = [[pattern(recipe, time, 255) % 8,
                     pattern((recipe + 1) % 4, time, 255) % 8] for time in range(16)]
            for modes in product((0, 1), repeat=2):
                rows.append(dict(recipe=recipe, record=pair_record(word, lower=interval[0],
                                 upper=interval[1], modes=modes)))
    save(directory / "edges.json", rows)
    zero_word = [[pattern(0, time, 7), pattern(1, time, 7)] for time in range(16)]
    save(directory / "zero.json", pair_record(zero_word, zero=True))

    invalid = []
    operations = (
        ("empty_interval", lambda: CostProfile(7, 4, 3, 0)),
        ("outside_interval", lambda: CostProfile(7, 0, 8, 0)),
        ("zero_maximum", lambda: CostProfile(0, 0, 0, 0)),
        ("boolean_grid", lambda: CostProfile(True, 0, 1, 0)),
        ("boolean_mode", lambda: CostProfile(7, 0, 7, True)),
        ("fractional_observation", lambda: Step(1.5, 0, 3)),
        ("boolean_observation", lambda: Step(True, 0, 3)),
        ("negative_price", lambda: Step(1, 0, 3, 0, -1, 0)),
        ("unordered_thresholds", lambda: Step(1, 3, 3)),
        ("outside_observation", lambda: CostProfile(7, 0, 7, 0).append(Step(8, 0, 3))),
    )
    for name, operation in operations:
        try:
            operation()
        except ValueError:
            invalid.append([name, "rejected"])
        else:
            invalid.append([name, "ACCEPTED"])
    pair = PairedCostProfile(7, 0, 7)
    try:
        pair.append(Step(1, 0, 3), Step(8, 0, 3))
    except ValueError:
        atomic = pair.left.steps == pair.right.steps == 0
    else:
        atomic = False
    save(directory / "invalid.json", dict(cases=invalid, paired_validation_atomic=atomic))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="started", protocol_sha256=args.protocol_sha256,
                    cells_schema=["lower", "upper", "prefix_cost", "group"],
                    tails_schema=["current_state", "current_mode", "tail_cost"],
                    truth_schema=["current_state", "current_mode", "complete_segment_cost"],
                    target_cost="synthetic declared work; not host analysis or physical energy",
                    acquisition="known observation word and initial enclosure assumed, not made free")
    save(args.output / "manifest.json", manifest)
    try:
        for operation in (single_corpus, paired_corpus, long_corpus, wide_case,
                          attaining_and_past, floating_case, feedback_case, edge_cases):
            operation(args.output)
            print(operation.__name__ + " complete", flush=True)
        manifest["status"] = "complete"
    except Exception as error:
        manifest.update(status="failed", producer_error=repr(error))
        raise
    finally:
        save(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
