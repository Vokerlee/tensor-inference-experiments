"""Independent initial-state enumeration of fixed-grid cost-profile evidence.

No producer/controller imports. Counter checks reconstruct binary-search
lengths from fully enumerated predicates, not from compiler execution.
"""

import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rounded_half(total):
    lower = total // 2
    return lower if total % 2 == 0 else (lower + 1) & ~1


def transition(row, step):
    state, mode, cost = row
    observation, low, high, baseline, price, switch = step
    state = rounded_half(state + observation)
    selected = 0 if state <= low else 1 if state >= high else mode
    return state, selected, cost + baseline + price * selected + switch * (selected != mode)


def recipe(time, kind):
    if kind == "single":
        return time % 3, 1 + time % 2, (time + 1) % 3
    if kind == "a":
        return time % 2, 1 + time % 3, time % 3
    return (time + 1) % 2, 1 + (2 * time) % 3, (time + 1) % 3


def make_steps(word, thresholds, kind, zero=False):
    return [(value, *thresholds, *( (0, 0, 0) if zero else recipe(time, kind)))
            for time, value in enumerate(word, start=1)]


def first_query(rows, field, threshold):
    """Independent search transcript length on an already enumerated predicate."""
    low, high, queries = 0, len(rows), 0
    while low < high:
        middle = (low + high) // 2
        queries += 1
        if rows[middle][field] >= threshold:
            high = middle
        else:
            low = middle + 1
    return low, queries


def enumerate_reference(maximum, lower, upper, mode, steps):
    width, startup = upper - lower, 0
    while 2**startup < max(1, width - 1):
        startup += 1
    truth = [(value, mode, 0) for value in range(lower, upper + 1)]
    cuts, work = {lower, upper + 1}, 0
    prefix_truth = None

    def prepare(rows):
        nonlocal work
        require(rows[-1][0] - rows[0][0] <= 2, "Enumerated scalar image exceeds three levels")
        work += 2 * startup
        for level in range(rows[0][0] + 1, rows[-1][0] + 1):
            cut, queries = first_query(rows, 0, level)
            cuts.add(lower + cut)
            work += startup * queries
        work += startup * (len(cuts) - 1)

    if startup == 0:
        prefix_truth = truth[:]
        prepare(truth)
    for time, step in enumerate(steps, start=1):
        truth = [transition(row, step) for row in truth]
        if time <= startup:
            cut, queries = first_query(truth, 1, 1)
            cuts.add(lower + cut)
            work += time * queries
        if time == startup:
            prefix_truth = truth[:]
            prepare(truth)
    ready = len(steps) >= startup
    prefix_truth = truth if prefix_truth is None else prefix_truth
    boundaries = sorted(cuts)
    groups, expected_cells, expected_tails = {}, [], []
    for left, end in zip(boundaries, boundaries[1:]):
        row = prefix_truth[left - lower]
        group = -1
        if ready:
            key = row[:2]
            if key not in groups:
                groups[key] = len(groups)
                terminal = (key[0], key[1], 0)
                for step in steps[startup:]:
                    terminal = transition(terminal, step)
                expected_tails.append(list(terminal))
            group = groups[key]
        expected_cells.append([left, end - 1, row[2], group])
    require(len(expected_cells) <= startup + 3, "Enumerated cell-size bound")
    require(len(groups) <= 4, "Enumerated full-state-size bound")
    return dict(truth=[list(row) for row in truth], prefix_truth=prefix_truth,
                cells=expected_cells, tails=expected_tails if ready else None,
                ready=ready, startup=startup, replay=work,
                tail=len(groups) * max(0, len(steps) - startup),
                retained=0 if ready else len(steps))


def audit_profile(record, truth, maximum, lower, upper, mode, steps):
    reference = enumerate_reference(maximum, lower, upper, mode, steps)
    require(record["initial"] == [maximum, lower, upper, mode], "Initial range/mode binding")
    require(record["steps"] == len(steps) and record["startup"] == reference["startup"], "Startup/horizon binding")
    require(record["ready"] is reference["ready"], "Preparation phase binding")
    require(record["cells"] == reference["cells"], "Complete cell/cut/prefix-cost/group binding")
    require(record["tails"] == reference["tails"], "Complete terminal state/mode/tail-cost binding")
    require(truth == reference["truth"], "Full initial-state enumeration disagrees")
    require(all(type(value) is int for row in truth for value in row), "Truth words must be integers")
    costs = [row[2] for row in reference["truth"]]
    require(record["bounds"] == [min(costs), max(costs)], "Exact single cost range")
    require(record["replay_updates"] == reference["replay"] and
            record["tail_updates"] == reference["tail"], "Actual prefix/tail update counters")
    require(record["source_word_reads"] == reference["replay"] + reference["tail"] and
            record["retained_prefix_words"] == reference["retained"], "Source service/retention counters")
    return reference


def expected_offsets(left, right, lower, upper):
    by_state, a_index, b_index = {}, 0, 0
    for initial in range(lower, upper + 1):
        while initial > left["cells"][a_index][1]:
            a_index += 1
        while initial > right["cells"][b_index][1]:
            b_index += 1
        a, b = left["cells"][a_index], right["cells"][b_index]
        key, value = (a[3], b[3]), a[2] - b[2]
        low, high = by_state.get(key, (value, value))
        by_state[key] = min(low, value), max(high, value)
    return [[a, b, low, high] for (a, b), (low, high) in sorted(by_state.items())]


def audit_pair(compiled, truth_a, truth_b, word, maximum=7, lower=0, upper=7,
               modes=(0, 1), thresholds=((0, 3), (2, 5)), zero=False, query_total=None):
    left_steps = make_steps([pair[0] for pair in word], thresholds[0], "a", zero)
    right_steps = make_steps([pair[1] for pair in word], thresholds[1], "b", zero)
    left = audit_profile(compiled["a"], truth_a, maximum, lower, upper, modes[0], left_steps)
    right = audit_profile(compiled["b"], truth_b, maximum, lower, upper, modes[1], right_steps)
    offsets = expected_offsets(left, right, lower, upper)
    require(compiled["offsets"] == (offsets if left["ready"] else None), "Attainable pair-offset binding")
    differences = [a[2] - b[2] for a, b in zip(left["truth"], right["truth"], strict=True)]
    require(compiled["bounds"] == [min(differences), max(differences)], "Exact paired cost range")
    if left["ready"]:
        groups = len(offsets)
        require(groups <= 16, "Paired query group bound")
    else:
        cuts = {cell[0] for cell in left["cells"] + right["cells"]}
        groups = len(cuts)
    require(compiled["range_groups_total"] == (groups if query_total is None else query_total + groups),
            "Paired query-work counter")
    return groups


def audit_record(record, word, maximum=7, lower=0, upper=7, modes=(0, 1),
                 thresholds=((0, 3), (2, 5)), zero=False):
    expected = dict(word=[list(pair) for pair in word], maximum=maximum, interval=[lower, upper],
                    modes=list(modes), thresholds=[list(pair) for pair in thresholds], zero_prices=zero)
    for key, value in expected.items():
        require(record[key] == value, "Frozen paired source recipe: " + key)
    return audit_pair(record["compiled"], record["truth_a"], record["truth_b"], word,
                      maximum, lower, upper, modes, thresholds, zero)


def pattern(index, time):
    return (1, 255 if time % 2 else 0, (53 * time + 7) % 256, time % 256)[index]


def audit_float(record):
    require(record["uniform_grid_theorem_applicable"] is False, "False floating-grid transfer")
    require(record["interval_cells_are_general_work_lower_bound"] is False, "False descriptor lower bound")
    require(record["whole_alphabet_status"] == "HAND; retained sources, cut neighbors and endpoint only",
            "Finite source coverage must not be promoted to a full alphabet proof")
    thresholds = [[0x3F000000 + time - (time << 23) - 1,
                   0x3F000000 + time - (time << 23)] for time in range(1, 65)]
    require(record["threshold_words"] == thresholds, "Native floating threshold words")
    require([row["index"] for row in record["rows"]] == [*range(65), 2**23 - 1], "Retained float sources")
    for row in record["rows"]:
        index, source = row["index"], 0x3F000000 + row["index"]
        states, modes, costs, score = [], [], [1], 1
        for time, (low, high) in enumerate(thresholds, start=1):
            state = source - (time << 23)
            require(0 < (state >> 23) & 255 < 255, "Native halving must remain normal")
            require(state <= low or state >= high, "Adjacent native guards have no interior word")
            mode = int(state >= high)
            score += (2 if time % 2 == 0 else -2) * mode
            states.append(state)
            modes.append(mode)
            costs.append(score)
        require(row["source_word"] == source and row["state_words"] == states, "Native source/halving bits")
        require(row["modes"] == modes and row["contrasts"] == costs, "Native controller contrast")
        require(row["parity_control"] == costs[-1] == 1 - 2 * (min(index, 64) % 2), "Strong parity control")


def audit_feedback(record):
    require(record["outside_fixed_word"] is True, "Feedback cannot be treated as one disclosed word")
    require([row["initial"] for row in record["rows"]] == list(range(8)), "Feedback initial coverage")
    for row in record["rows"]:
        initial = row["initial"]
        state = (initial, 0, 0)
        observations, states, modes, costs = [], [initial], [0], [0]
        for time in range(1, 9):
            observations.append(state[0])
            state = transition(state, (state[0], 0, 3, *recipe(time, "single")))
            states.append(state[0])
            modes.append(state[1])
            costs.append(state[2])
        require(row == dict(initial=initial, observations=observations, states=states, modes=modes, costs=costs),
                "Actual dependent input histories")
        require(states == [initial] * 9, "Feedback identity negative")


def audit_past(record, final_truth):
    require(record["initial_cost"] == list(range(8)), "Prior cost source")
    segment = [row[2] for row in final_truth]
    require(record["segment_cost"] == segment and
            record["total_cost"] == [initial + value for initial, value in enumerate(segment)], "Past cost preservation")
    require(record["can_discard_past"] is False, "Coalesced state cannot discard prior score")


def reject(label, operation):
    try:
        operation()
    except (ValueError, KeyError, TypeError, IndexError):
        return label
    raise ValueError("Corruption accepted: " + label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    directory = args.directory
    read = lambda name: json.loads((directory / name).read_text())
    report = dict(status="started", protocol_sha256=args.protocol_sha256)
    try:
        manifest = read("manifest.json")
        require(manifest["status"] == "complete" and manifest["protocol_sha256"] == args.protocol_sha256,
                "Complete producer/protocol binding")
        single_count = 0
        with (directory / "single.jsonl").open() as source:
            for length in range(5):
                for word in product(range(8), repeat=length):
                    for mode in (0, 1):
                        row = json.loads(next(source))
                        require(row[:2] == [list(word), mode], "Single corpus order/coverage")
                        audit_profile(row[2], row[3], 7, 0, 7, mode, make_steps(word, (0, 3), "single"))
                        single_count += 1
            require(not source.read(), "Unexpected single profile")
        paired_count, bad_pair_fixture = 0, None
        alphabet = list(product((0, 3, 7), repeat=2))
        with (directory / "paired.jsonl").open() as source:
            for length in range(1, 5):
                for word in product(alphabet, repeat=length):
                    row = json.loads(next(source))
                    audit_record(row, word)
                    paired_count += 1
                    compiled = row["compiled"]
                    if bad_pair_fixture is None and compiled["offsets"] is not None:
                        occupied = {(a, b) for a, b, _, _ in compiled["offsets"]}
                        missing = next(((a, b) for a in range(len(compiled["a"]["tails"]))
                                        for b in range(len(compiled["b"]["tails"])) if (a, b) not in occupied), None)
                        if missing is not None:
                            bad_pair_fixture = deepcopy(row), missing
            require(not source.read(), "Unexpected paired profile")
        long_count = 0
        with (directory / "long.jsonl").open() as source:
            for index in range(4):
                queries, word = 0, []
                for horizon in range(65):
                    if horizon:
                        word.append([pattern(index, horizon - 1), pattern((index + 1) % 4, horizon - 1)])
                    row = json.loads(next(source))
                    require(row["recipe"] == index and row["horizon"] == horizon and row["word"] == word,
                            "Long corpus source/order")
                    groups = audit_pair(row["compiled"], row["truth_a"], row["truth_b"], word,
                                        255, 0, 255, (0, 1), ((31, 128), (63, 192)), query_total=queries)
                    queries += groups
                    long_count += 1
            require(not source.read(), "Unexpected long profile")
        wide_word = [[(7919 * time + 17) % 65536, 65535 - (7919 * time + 17) % 65536] for time in range(32)]
        audit_record(read("wide.json"), wide_word, 65535, 0, 65535, thresholds=((8191, 32768), (16383, 49152)))
        attaining = read("attaining.json")
        require([row["time"] for row in attaining] == list(range(65)), "Attaining prefix coverage")
        for time, row in enumerate(attaining):
            audit_profile(row["compiled"], row["truth"], 7, 0, 7, 0,
                          make_steps([1] * time, (0, 3), "single"))
        require({tuple(row[:2]) for row in attaining[3]["truth"]} == {(0, 0), (1, 0), (2, 0), (2, 1)},
                "Four complete states must be attained")
        audit_past(read("past.json"), attaining[-1]["truth"])
        audit_feedback(read("feedback.json"))
        floating = read("floating.json")
        audit_float(floating)
        edges = read("edges.json")
        position = 0
        for lower, upper in ((2, 2), (3, 4), (3, 5), (1, 6)):
            for index in range(4):
                word = [[pattern(index, time) % 8, pattern((index + 1) % 4, time) % 8] for time in range(16)]
                for modes in product((0, 1), repeat=2):
                    require(edges[position]["recipe"] == index, "Edge pattern binding")
                    audit_record(edges[position]["record"], word, lower=lower, upper=upper, modes=modes)
                    position += 1
        require(len(edges) == position == 64, "Edge source coverage")
        zero_word = [[1, 7 if time % 2 else 0] for time in range(16)]
        audit_record(read("zero.json"), zero_word, zero=True)
        invalid = read("invalid.json")
        names = ["empty_interval", "outside_interval", "zero_maximum", "boolean_grid", "boolean_mode",
                 "fractional_observation", "boolean_observation", "negative_price", "unordered_thresholds", "outside_observation"]
        require(invalid["cases"] == [[name, "rejected"] for name in names] and
                invalid["paired_validation_atomic"] is True, "Invalid API contracts")

        fixture = attaining[4]
        steps = make_steps([1] * 4, (0, 3), "single")
        faults = []
        for label in ("initial_range", "wrong_cut", "mode", "discarded_prefix_cost", "merged_terminal_state", "tail_cost"):
            changed = deepcopy(fixture["compiled"])
            if label == "initial_range":
                changed["initial"][2] = 6
            elif label == "wrong_cut":
                changed["cells"][0][1] += 1
            elif label == "mode":
                changed["tails"][0][1] ^= 1
            elif label == "discarded_prefix_cost":
                changed["cells"][0][2] = 0
            elif label == "merged_terminal_state":
                changed["cells"][0][3] = 1
            else:
                changed["tails"][0][2] += 1
            faults.append(reject(label, lambda: audit_profile(changed, fixture["truth"], 7, 0, 7, 0, steps)))
        require(bad_pair_fixture is not None, "Missing unattainable-pair adversary")
        changed, missing = deepcopy(bad_pair_fixture[0]), bad_pair_fixture[1]
        changed["compiled"]["offsets"].append([*missing, -1, 1])
        faults.append(reject("unattainable_pair", lambda: audit_record(changed, changed["word"])))
        changed = deepcopy(floating)
        changed["uniform_grid_theorem_applicable"] = True
        faults.append(reject("false_float_transfer", lambda: audit_float(changed)))
        report.update(status="passed", single_profiles=single_count, paired_profiles=paired_count,
                      long_prefix_profiles=long_count, wide_initial_states=65536, attaining_prefixes=65,
                      edge_profiles=64, retained_floating_sources=66, rejected_corruptions=faults,
                      proofs="HAND; finite checks do not prove general laws or floating alphabet minimum",
                      target_energy_or_host_speedup="not measured; acquisition assumptions remain paid")
        print(json.dumps(report, sort_keys=True), flush=True)
    except Exception as error:
        report.update(status="failed", audit_error=repr(error))
        raise
    finally:
        (directory / "audit.json").write_text(json.dumps(report, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
