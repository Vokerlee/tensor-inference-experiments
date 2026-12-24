"""Independent finite checks of a late-request interface. Standard library only."""
import argparse
import json
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path


def subsets(mask):
    original = mask
    while mask:
        yield mask
        mask = (mask - 1) & original


def partitions(mask, count):
    """Unlabelled nonempty parts, with at most count different messages."""
    first = mask & -mask
    yield (mask,)
    if count == 1:
        return
    for other in subsets(mask ^ first):
        for suffix in partitions(other, count - 1):
            yield (mask ^ other, *suffix)


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def response_masks(common, private):
    shared = (1 << common) - 1
    offset = common
    masks = []
    for width in private:
        masks.append(shared | (((1 << width) - 1) << offset))
        offset += width
    return masks


def tree_oracle(masks, forward, reverse):
    """Can a protocol solve the exact table on a rectangle within t packets?"""
    @cache
    def resolved(rows, queries):
        first = (rows & -rows).bit_length() - 1
        return all(not ((p ^ first) & masks[j]) for p in indices(rows)
                   for j in indices(queries))

    @cache
    def fits(rows, queries, time):
        if resolved(rows, queries):
            return True
        if not time:
            return False
        for parts in partitions(rows, min(rows.bit_count(), 1 << forward)):
            if len(parts) > 1 and all(fits(part, queries, time - 1) for part in parts):
                return True
        for parts in partitions(queries, min(queries.bit_count(), 1 << reverse)):
            if len(parts) > 1 and all(fits(rows, part, time - 1) for part in parts):
                return True
        return False

    return fits


def predicted(common, private, forward, reverse, deadline):
    """Candidate capacity by assigning whole context groups prefix lengths."""
    m = len(private)
    all_queries = (1 << m) - 1
    radix = 1 << reverse

    @cache
    def maximum(queries, time):
        total = sum(private[i] for i in indices(queries))
        best = min(total + common, time * forward)
        if time:
            for parts in partitions(queries, min(m, radix)):
                if len(parts) == 1:
                    continue
                gaps = [maximum(part, time - 1) - sum(private[i] for i in indices(part))
                        for part in parts]
                negative = sum(min(0, gap) for gap in gaps)
                best = max(best, total + (negative if negative else min(gaps)))
        return best

    return maximum(all_queries, deadline)


def compare(common, private, forward, reverse):
    bits = common + sum(private)
    masks = response_masks(common, private)
    queries = (1 << len(private)) - 1
    fits = tree_oracle(masks, forward, reverse)
    row_count = 1 << bits
    residual_sets = (1 << row_count) - 1
    results = []
    for deadline in range(1 + (bits + forward - 1) // forward):
        successes = [0] * (row_count + 1)
        for rows in range(1, residual_sets + 1):
            if fits(rows, queries, deadline):
                successes[rows.bit_count()] += 1
        best = max(i for i, count in enumerate(successes) if count)
        capacity = predicted(common, private, forward, reverse, deadline)
        assert best == 1 << capacity, (masks, deadline, best, capacity)
        results.append(dict(deadline=deadline, capacity_bits=capacity,
                            feasible_by_size=successes, subsets=residual_sets))
    return dict(common=common, private=private, forward=forward, reverse=reverse,
                results=results)


def broadcast():
    """All row or column broadcasts. A request asks for one bit of the 4x4 array."""
    words = set()
    for by_row in (False, True):
        for source in range(16):
            word = 0
            for i in range(4):
                for j in range(4):
                    bit = (source >> (i if by_row else j)) & 1
                    word |= bit << (4 * i + j)
            words.add(word)
    assert len(words) == 30
    smallest = [None] * 17
    for group in range(1, 1 << 16):
        signatures = len({word & group for word in words})
        size = group.bit_count()
        assert signatures > size, (group, signatures)
        if smallest[size] is None or smallest[size] > signatures:
            smallest[size] = signatures
    return dict(words=len(words), query_groups=(1 << 16) - 1,
                min_signatures_by_size=smallest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = []
    for common in range(4):
        for count in range(1, 4):
            for private in combinations_with_replacement(range(1, 4), count):
                if common + sum(private) > 3:
                    continue
                for forward, reverse in ((1, 1), (2, 1), (1, 2)):
                    checks.append(compare(common, private, forward, reverse))
    summary = dict(interfaces=len(checks),
                   deadlines=sum(len(e["results"]) for e in checks),
                   rectangles=sum(r["subsets"] for e in checks for r in e["results"]),
                   disagreements=0)
    args.output.write_text(json.dumps(dict(summary=summary, broadcast=broadcast(),
                                          checks=checks), indent=2) + "\n")


if __name__ == "__main__":
    main()
