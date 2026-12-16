"""Audit cardinalities over all masks and timed certificates over representatives."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import json
from math import isqrt, prod
from pathlib import Path

from audit_conv_budgeted_issues import block_inputs, round_independently
from audit_conv_timed_mask_search import lower_resources, retained_path, verify_frontier, verify_timed
from conv_receiver_schedule import compile_program
from conv_subset_schedule import cases


def packet_costs(raw, old, outputs, scope, denominator):
    targets = len(old["reference"]) if scope == "relu" else len(old["reference"]) // 2
    limits = []
    for i in range(targets):
        extra = max(0, -old["reference"][i]) if scope == "relu" else 0
        limits.append(Fraction(old["amplitude"], denominator) + extra)
    costs = []
    realized = []
    for x, kernels, axes in block_inputs(raw, outputs, old["family"], old["path"]):
        _, error = round_independently(x, old["bits"])
        e2 = sum(v * v for v in error)
        if scope == "contrast":
            axes = [axes[0] - axes[1], axes[2] - axes[3]]
        norms, changes = [], []
        for kernel in kernels:
            base = sum(v * v for v in kernel)
            measured = sum(a * b for a, b in zip(kernel, error, strict=True))
            for axis in axes:
                square = 4 * axis * axis * base * e2
                root = isqrt(square)
                norms.append(root if root * root == square else root + 1)
                changes.append(2 * axis * measured)
        costs.append(norms)
        realized.append(changes)
    return costs, limits, realized


def neighbors(component_mask, packets):
    lines = {i for j, p in enumerate(packets) if component_mask & (1 << j)
             for i, value in enumerate(p) if value}
    return sum(1 << j for j, p in enumerate(packets) if any(p[i] for i in lines))


def gray_counts(group, costs, bounds):
    """Independently count feasible masks using a Gray-code walk."""
    active = [i for i in range(len(bounds)) if any(costs[j][i] for j in group)]
    limits = [bounds[i].numerator // bounds[i].denominator for i in active]
    columns = [tuple(costs[j][i] for i in active) for j in group]
    total = [0] * len(limits)
    counts = Counter({0: 1})
    n = 0
    for q in range(1, 1 << len(group)):
        j = (q & -q).bit_length() - 1
        direction = 1 if ((q ^ (q >> 1)) & (1 << j)) else -1
        n += direction
        for i, v in enumerate(columns[j]):
            total[i] += direction * v
        if all(a <= b for a, b in zip(total, limits, strict=True)):
            counts[n] += 1
    return counts


def independent_catalog(numerical, costs, bounds):
    groups = numerical["components"]
    assert sorted(j for group in groups for j in group) == list(range(len(costs)))
    counts = Counter({0: 1})
    for group in groups:
        potential = sum(1 << j for j in group)
        reached = 1 << group[0]
        while True:
            enlarged = reached | neighbors(reached, costs)
            if enlarged == reached:
                break
            reached = enlarged
        assert reached == potential
        part = gray_counts(group, costs, bounds)
        combined = Counter()
        for i, a in counts.items():
            for j, b in part.items():
                combined[i + j] += a * b
        counts = combined
    assert numerical["counts"] == [counts[i] for i in range(max(counts) + 1)]
    return counts


def selected(mask):
    return [j for j in range(mask.bit_length()) if (mask >> j) & 1]


def verify_catalog(case, setup, group, operands, outputs, spec, link):
    choices = [dict(pairs) for pairs in case["options"]]
    all_counts = []
    path = "im2col" if setup["mode"] == "direct" else "winograd"
    for row, (raw, old), info, options in zip(group, operands, case["numerical"], choices, strict=True):
        costs, limits, realized = packet_costs(raw, old, outputs, setup["receiver"], spec["tolerance_denominator"])
        counts = independent_catalog(info, costs, limits)
        assert sorted({mask.bit_count() for mask in options}) == list(range(max(counts) + 1))
        assert info["longest"] in options and info["fullest"] in options
        assert info["fullest"].bit_count() == max(counts)
        prior = row[path]
        largest = max(i for i, stage in enumerate(prior["stages"])
                      if stage[setup["receiver"]][1] * spec["tolerance_denominator"] <= row["amplitude"])
        assert selected(info["longest"]) == sorted(prior["order"][:largest])
        for mask, floor in options.items():
            chosen = selected(mask)
            assert all(i < len(costs) for i in chosen)
            assert all(sum(costs[j][i] for j in chosen) <= limit for i, limit in enumerate(limits))
            amplitudes = [sum(realized[j][i] for j in chosen) for i in range(len(limits))]
            if setup["receiver"] == "relu":
                amplitudes = [max(0, a + r) - max(0, r)
                              for a, r in zip(amplitudes, old["reference"], strict=True)]
            assert max(map(abs, amplitudes)) * spec["tolerance_denominator"] <= row["amplitude"]
            ghost, _, _ = compile_program(setup, [row, row], spec | {"tile_count": 2}, link,
                                           masks=[chosen, chosen])
            assert 0 < floor <= retained_path(ghost, 1, spec["token_ticks"])
        all_counts.append(dict(counts))
    return choices, all_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    saved = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    data = []
    for (setup, group, operands, outputs, spec, link, study), case in zip(cases(), saved["cases"], strict=True):
        assert json.loads(json.dumps(setup)) == case["setup"]
        assert case["tiles"] == [row["key"] for row in group]
        choices, counts = verify_catalog(case, setup, group, operands, outputs, spec, link)
        capacity, floors = verify_frontier(case, choices, setup, spec, int.bit_count)
        assert len(case["tested"]) <= study["leaf_budget"]
        timed = {}
        edges = 0
        widest = tuple(0 for _ in group)
        longest = tuple(info["longest"] for info in case["numerical"])
        fullest = tuple(info["fullest"] for info in case["numerical"])
        for leaf in case["tested"]:
            action = tuple(leaf["prefixes"])
            replay_all = action in (tuple(case["winner"]), widest, longest, fullest)
            l, u, checked = verify_timed(leaf, choices, setup, group, spec, link, study["calendar"],
                                         replay_all, mask_indices=selected)
            edges += checked
            timed[action] = (l, u)
            floors.append(l)
        best = min((u, m) for m, (_, u) in timed.items() if u is not None)
        assert (Fraction(*case["upper"]), tuple(case["winner"])) == best
        assert Fraction(*case["lower"]) == min(floors)
        # This all-mask floor uses only a summed narrow count. The finer
        # frontier certificate applies solely to the listed representatives.
        all_mask_floor = min(lower_resources(i, setup, spec) for i in range(sum(map(max, counts)) + 1))
        assert all_mask_floor <= best[0]
        data.append(dict(setup=case["setup"], all_masks=prod(sum(c.values()) for c in counts),
                         represented=capacity, eligible_per_tile=[sum(c.values()) for c in counts],
                         largest_per_tile=[max(c) for c in counts], prefix_per_tile=[m.bit_count() for m in longest],
                         chosen_per_tile=[m.bit_count() for m in case["winner"]], tested=len(timed), checked_edges=edges,
                         represented_interval=[case["lower"], case["upper"]], all_mask_floor=str(all_mask_floor),
                         prefix_period=[str(value) for value in timed[longest]],
                         wide_period=[str(value) for value in timed[widest]],
                         fullest_period=[str(value) for value in timed[fullest]]))
    (arg.directory / "audit.json").write_text(json.dumps({"settings": data}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"settings": len(data), "timed_patterns": sum(row["tested"] for row in data)}), flush=True)


if __name__ == "__main__":
    main()
