"""Solve the local trade between resident RHS fragments and live partial sums."""

import argparse
from functools import lru_cache
import gzip
from itertools import combinations_with_replacement, product
import json
from pathlib import Path


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def load(fragment, cache, slots):
    """Enumerate the exact lazy cache transitions for one issue."""
    bit = 1 << fragment
    if cache & bit:
        yield cache, 0
    elif cache.bit_count() < slots:
        yield cache | bit, 1
    else:
        for evicted in bits(cache):
            yield (cache ^ (1 << evicted)) | bit, 1


def optimum(rows, fragments, rhs_slots, partial_slots):
    """Quotient indistinguishable ready accumulators by their K-prefix lengths."""
    initial = (rows,) + (0,) * fragments
    witnesses = {}

    @lru_cache(maxsize=None)
    def visit(counts, cache):
        if counts[-1] == rows:
            return 0
        live = sum(counts[1:-1])
        choices = []
        for fragment, waiting in enumerate(counts[:-1]):
            if not waiting or (fragment == 0 and live >= partial_slots):
                continue
            updated = list(counts)
            updated[fragment] -= 1
            updated[fragment + 1] += 1
            updated = tuple(updated)
            for next_cache, miss in load(fragment, cache, rhs_slots):
                choices.append((visit(updated, next_cache) + miss, fragment, updated, next_cache))
        cost, fragment, updated, next_cache = min(choices)
        witnesses[counts, cache] = fragment, updated, next_cache
        return cost

    cost = visit(initial, 0)
    counts, cache = initial, 0
    order = []
    observed_peak = misses = 0
    while counts[-1] != rows:
        fragment, updated, next_cache = witnesses[counts, cache]
        misses += not (cache & (1 << fragment))
        order.append((fragment, next_cache))
        observed_peak = max(observed_peak, sum(updated[1:-1]))
        counts, cache = updated, next_cache
    assert len(order) == rows * fragments and misses == cost and observed_peak <= partial_slots
    assert (cost == fragments) == (rhs_slots >= fragments or partial_slots >= rows)
    return dict(loads=cost, states=visit.cache_info().currsize, order=order, peak_open_partial=observed_peak)


def fixed_batch(rows, fragments, rhs_slots, batch):
    """Best possible eviction for contiguous full-K batches."""
    references = tuple(range(fragments)) * ((rows + batch - 1) // batch)

    @lru_cache(maxsize=None)
    def visit(index, cache):
        if index == len(references):
            return 0
        return min(miss + visit(index + 1, kept) for kept, miss in load(references[index], cache, rhs_slots))

    return visit(0, 0)


def labelled(rows, fragments, rhs_slots, partial_slots):
    """An independent task-labelled enumeration on the tiny controls."""
    @lru_cache(maxsize=None)
    def visit(progress, cache):
        if all(done == fragments for done in progress):
            return 0
        live = sum(0 < done < fragments for done in progress)
        options = []
        for row, fragment in enumerate(progress):
            if fragment == fragments or (fragment == 0 and live == partial_slots):
                continue
            updated = progress[:row] + (fragment + 1,) + progress[row+1:]
            options.extend(miss + visit(updated, kept) for kept, miss in load(fragment, cache, rhs_slots))
        return min(options)

    return visit((0,) * rows, 0)


def sparse_optimum(chains, rhs_slots, partial_slots):
    """Keep the identity of every output whose K support is different."""
    end = tuple(map(len, chains))
    decision = {}

    @lru_cache(maxsize=None)
    def visit(progress, cache):
        if progress == end:
            return 0
        live = sum(0 < index < stop for index, stop in zip(progress, end, strict=True))
        candidates = []
        for row, index in enumerate(progress):
            if index == end[row] or (index == 0 and live == partial_slots):
                continue
            fragment = chains[row][index]
            updated = progress[:row] + (index + 1,) + progress[row+1:]
            for next_cache, miss in load(fragment, cache, rhs_slots):
                candidates.append((miss + visit(updated, next_cache), row, updated, next_cache))
        cost, row, updated, next_cache = min(candidates)
        decision[progress, cache] = row, updated, next_cache
        return cost

    progress, cache = (0,) * len(chains), 0
    best = visit(progress, cache)
    path = []
    while progress != end:
        row, updated, next_cache = decision[progress, cache]
        path.append((row, chains[row][progress[row]], next_cache))
        progress, cache = updated, next_cache
    return best, path


def sparse_batches(chains, rhs_slots, partial_slots):
    """Choose any independent cohorts and any legal issue order within each."""
    full = (1 << len(chains)) - 1

    @lru_cache(maxsize=None)
    def cohort(group, progress, cache):
        if all(progress[local] == len(chains[row]) for local, row in enumerate(group)):
            return {cache: 0}
        outgoing = {}
        for local, row in enumerate(group):
            index = progress[local]
            if index == len(chains[row]):
                continue
            updated = progress[:local] + (index + 1,) + progress[local+1:]
            for kept, miss in load(chains[row][index], cache, rhs_slots):
                for final_cache, later in cohort(group, updated, kept).items():
                    cost = miss + later
                    outgoing[final_cache] = min(outgoing.get(final_cache, cost), cost)
        return outgoing

    @lru_cache(maxsize=None)
    def visit(left, cache):
        if not left:
            return 0
        choice = left
        best = sum(map(len, chains))
        while choice:
            if choice.bit_count() <= partial_slots:
                group = tuple(bits(choice))
                for kept, cost in cohort(group, (0,) * len(group), cache).items():
                    best = min(best, cost + visit(left ^ choice, kept))
            choice = (choice - 1) & left
        return best

    return visit(full, 0)


def sparse_study():
    support = [tuple(bits(mask)) for mask in range(1, 8)]
    records = []
    for chains in combinations_with_replacement(support, 4):
        for slots in (1, 2):
            optimal, order = sparse_optimum(chains, slots, 2)
            isolated = sparse_batches(chains, slots, 2)
            assert optimal <= isolated
            records.append(dict(chains=chains, rhs=slots, partial=2, loads=optimal,
                                batches=isolated, order=order))
    cycles = []
    for size in range(4, 9):
        chains = tuple((index, index + 1) for index in range(size - 1)) + ((0, size - 1),)
        optimal, order = sparse_optimum(chains, 1, 2)
        isolated = sparse_batches(chains, 1, 2)
        assert optimal == size < isolated
        cycles.append(dict(chains=chains, rhs=1, partial=2, loads=optimal, batches=isolated, order=order))
    return dict(records=records, cycles=cycles)


def study():
    checked = 0
    for rows, fragments in product(range(1, 4), range(1, 5)):
        for rhs, partial in product(range(1, fragments + 1), range(1, rows + 1)):
            assert labelled(rows, fragments, rhs, partial) == optimum(rows, fragments, rhs, partial)["loads"]
            checked += 1
    records = []
    for rows, fragments in product(range(1, 7), range(1, 8)):
        for rhs, partial in product(range(1, fragments + 1), range(1, rows + 1)):
            result = optimum(rows, fragments, rhs, partial)
            baseline = fixed_batch(rows, fragments, rhs, partial)
            assert result["loads"] <= baseline
            records.append(dict(rows=rows, fragments=fragments, rhs=rhs, partial=partial,
                                batches=baseline, **result))
    return dict(controls=checked, frontiers=records, sparse=sparse_study())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = study()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Verified {report['controls']} labelled cases and {len(report['frontiers'])} exact resource frontiers",
          flush=True)


if __name__ == "__main__":
    main()
