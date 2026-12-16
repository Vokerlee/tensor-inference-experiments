"""Verify exact causal prefetch results and matching and interval witnesses."""

import argparse
from collections import Counter
import gzip
from itertools import combinations
import json
from pathlib import Path

from causal_operand_recourse import PROTOCOL, intervals, operands, reductions


def remaining(edges, prefetched):
    return [edge for edge in edges if prefetched.isdisjoint(edge)]


def rejection_tree(groups, middle, proof, prefix, budget):
    group, matching, branches = proof
    available = remaining(groups[group], prefix)
    assert len(matching) == middle + 1 and all(tuple(pair) in available for pair in matching)
    endpoints = sorted({v for pair in matching for v in pair})
    assert len(endpoints) == 2 * len(matching)
    if not budget:
        assert branches == []
        return 1
    children = [rejection_tree(groups, middle, child, prefix | {v}, budget - 1)
                for child, v in zip(branches, endpoints, strict=True)]
    return 1 + sum(children)


def brute_prefetch(n, groups, mid_slots):
    def can_complete(group, before):
        requests = remaining(group, before)
        if not requests:
            return True
        candidates = sorted({item for pair in requests for item in pair})
        for transfer in combinations(candidates, min(mid_slots, len(candidates))):
            if all(not set(transfer).isdisjoint(pair) for pair in requests):
                return True
        return False

    for k in range(n + 1):
        for before in combinations(range(n), k):
            if all(can_complete(group, set(before)) for group in groups):
                return k
    raise AssertionError("all payloads are available up front")


def check_typed(key, n, groups, row, counts, examples):
    budget = row["budget"]
    prefix, mid = row["witness"]
    selected = {i for i in range(n) if prefix & (1 << i)}
    assert len(selected) == budget and prefix < 1 << n
    for group, more in zip(groups, mid, strict=True):
        assert len(set(more)) == len(more) <= key["middle"] and selected.isdisjoint(more)
        assert all(0 <= v < n for v in more)
        assert all(len(set(pair) - selected - set(more)) <= 1 for pair in group)
    if budget:
        counts["rejection_nodes"] += rejection_tree(groups, key["middle"], row["rejection"], set(), budget - 1)
    else:
        assert row["rejection"] is None
    assert budget == brute_prefetch(n, groups, key["middle"])

    union = [pair for group in groups for pair in group]
    late = set(row["late_only"])
    assert all(not late.isdisjoint(pair) for pair in union)
    assert len(late) == brute_prefetch(n, [union], 0)
    optimistic = max((brute_prefetch(n, [group], key["middle"]) for group in groups), default=0)
    assert row["isolated_lower"] == optimistic
    delayed = max(0, len(late) - key["middle"])
    assert optimistic <= budget <= delayed
    counts["typed_cases"] += 1
    counts["isolated_bound_strict"] += budget > optimistic
    counts["intermediate_reveal_saves"] += budget < delayed
    counts[f"middle_{key['middle']}/cases"] += 1
    counts[f"middle_{key['middle']}/isolated_bound_strict"] += budget > optimistic
    counts[f"middle_{key['middle']}/intermediate_reveal_saves"] += budget < delayed
    example = dict(**key, groups=groups, early=budget, isolated=optimistic, delayed=delayed)
    if budget > optimistic:
        examples.setdefault("isolated_groups_underestimate", example)
    if budget < delayed:
        examples.setdefault("intermediate_reveal_saves", example)


def check_reduction(mask, n, demands, groups, selected, counts, examples):
    left = set(selected)
    assert len(left) == len(selected) and all(0 <= u < n for u in left)
    assert len(demands) == len(groups)
    rights = set()
    for pair, group in zip(demands, groups, strict=True):
        u, v = pair
        (a, r), (b, s) = group
        assert (u, v) == (a, b) and u != v and r != s and min(r, s) >= n
        assert r not in rights and s not in rights
        rights.update([r, s])
        assert not left.isdisjoint(pair)
        uncovered = remaining(group, left)
        assert len(uncovered) <= 1
        # Send either endpoint of the remaining pair in the middle.
        more = {uncovered[0][0]} if uncovered else set()
        assert all(len(set(request) - left - more) <= 1 for request in group)
    optimum = len(left)
    for k in range(optimum):
        for subset in combinations(range(n), k):
            assert any(set(subset).isdisjoint(pair) for pair in demands)
    if len(demands) <= 3:
        assert brute_prefetch(n + len(rights), groups, 1) == optimum
        counts["reduction_full_address_brute_force"] += 1
    counts["reduction_cases"] += 1
    counts["reduction_strict_gap_to_isolated"] += optimum > 1
    if optimum > examples.get("largest_star_forest_gap", {}).get("early", -1):
        examples["largest_star_forest_gap"] = dict(mask=mask, groups=groups, early=optimum,
                                                   isolated=int(bool(demands)), selected=selected)


def greedy(n, windows):
    chosen = set()
    for a, b, q in sorted(windows, key=lambda x: (x[1], x[0], x[2])):
        deficit = max(0, q - len(chosen.intersection(range(a, b))))
        options = [i for i in reversed(range(a, b)) if i not in chosen]
        assert deficit <= len(options)
        chosen.update(options[:deficit])
    assert all(0 <= v < n for v in chosen)
    return chosen


def check_interval(label, n, windows, row, counts, examples):
    selected = set(row["selected"])
    assert len(selected) == len(row["selected"]) and all(0 <= v < n for v in selected)
    assert all(len(selected.intersection(range(a, b))) >= q for a, b, q in windows)
    witness = row["path"]
    vertex = distance = 0
    for k in witness:
        assert 0 <= k < 2 * n + len(windows)
        if k < n:
            u, v, weight = k, k + 1, 0
        elif k < 2 * n:
            u, v, weight = k - n + 1, k - n, -1
        else:
            u, v, weight = windows[k - 2 * n]
        assert u == vertex
        vertex, distance = v, distance + weight
    assert vertex == n and distance == len(selected)
    assert len(greedy(n, windows)) == distance
    if label["family"] == "small":
        for k in range(distance):
            assert all(any(len(set(ps).intersection(range(a, b))) < q for a, b, q in windows)
                       for ps in combinations(range(n), k))
    else:
        counterexample_budget = max(q for _, _, q in windows)
        gap = distance - counterexample_budget
        if gap > examples.get("largest_interval_gap", {}).get("gap", -1):
            examples["largest_interval_gap"] = dict(**label, gap=gap, isolated=counterexample_budget,
                                                   early=distance, selected=sorted(selected))
    counts[label["family"] + "_interval_cases"] += 1
    counts["interval_witness_edges"] += len(witness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    spec = json.loads(PROTOCOL.read_bytes())
    stored = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    counts = Counter()
    examples = {}
    for (key, n, groups), (saved_key, row) in zip(operands(spec), stored["typed"], strict=True):
        assert key == saved_key
        check_typed(key, n, groups, row, counts, examples)
    for (mask, n, demands, groups), (saved_mask, selected) in zip(reductions(spec), stored["reduced"], strict=True):
        assert mask == saved_mask
        check_reduction(mask, n, demands, groups, selected, counts, examples)
    for (key, n, windows), (saved_key, row) in zip(intervals(spec), stored["intervals"], strict=True):
        assert key == saved_key
        check_interval(key, n, windows, row, counts, examples)
    report = dict(counts=counts, examples=examples)
    (target / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
