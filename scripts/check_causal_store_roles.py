"""Direct physical placement and message-set oracles for the causal compiler."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
import json
from pathlib import Path
import random

from causal_store_roles import Node, Window, advance, early_messages, policy, sector_cover


@lru_cache(None)
def slots(c, a, n, x, z):
    """Sets of R addresses and occupied intermediate addresses."""
    states = []
    for count in range(a + 1):
        for changed in combinations(range(a), count):
            r = frozenset(changed) | frozenset(range(a, c))
            for live in combinations(range(c), n):
                records = frozenset(live)
                if len(r - records) >= z and c - len(r | records) >= x:
                    states.append((r, records))
    return states


def state(pair, c, a):
    r, records = pair
    return len(r) - (c - a), len(records - r)


@lru_cache(maxsize=50000)
def legal(before, after, window):
    """Try physical deaths, staying at an address and every migration matching."""
    old_r, old = before
    new_r, new = after
    changes = len(new_r - old_r)
    if not old_r <= new_r or changes > window.switches:
        return False
    count = len(old) - window.deaths
    for keep in combinations(old, count):
        for destinations in permutations(new, count):
            reads = changes if window.shared else 0
            writes = 0
            for src, dst in zip(keep, destinations):
                if (src in old_r) == (dst in new_r):
                    if src != dst:
                        break
                elif dst in new_r:
                    writes += 1
                else:
                    reads += 1
            else:
                if reads <= window.to_a and writes <= window.to_r:
                    return True
    return False


def compare(node, c, a, table, stats):
    region, children = table
    branches = []
    for (edge, child), (_, subregion, subtree) in zip(node.children, children, strict=True):
        branches.append((edge, compare(child, c, a, (subregion, subtree), stats)))
    admitted = []
    for pair in slots(c, a, node.records, node.inputs, node.sums):
        h, m = state(pair, c, a)
        ok = all(any(legal(pair, end, edge) for end in states) for edge, states in branches)
        assert ok == bool(region and region.accepts(h, m)), (c, a, node, h, m, region)
        stats["placements"] += 1
        if ok:
            admitted.append(pair)
            for (edge, states), choice in zip(branches, children, strict=True):
                target = advance(h, m, choice)
                assert any(state(end, c, a) == target and legal(pair, end, edge)
                           for end in states)
                stats["selected_actions"] += 1
    assert bool(admitted) == bool(region)
    stats["nodes"] += 1
    return admitted


def sample(rng, c, a, depth):
    live = rng.randint(0, c)
    inputs = rng.randint(0, min(a, c - live))
    sums = rng.randint(0, c - live - inputs)
    children = []
    if depth:
        for _ in range(2):
            child = sample(rng, c, a, depth - 1)
            deaths = rng.randint(max(0, live - child.records), live)
            service = Window(deaths, rng.randrange(3), rng.randrange(3),
                             rng.randrange(3), bool(rng.getrandbits(1)))
            children.append((service, child))
    return Node(inputs, sums, live, tuple(children))


def count_messages(sets, target):
    """Set cover by subset DP, including disconnected attainable counts."""
    costs = {0: 0}
    for mask in sets:
        for old, cost in list(costs.items()):
            costs[old | mask] = min(costs.get(old | mask, target + 1), cost + 1)
    return costs[target]


def service_sets(k, u, v, g, shared, size):
    """Generate legal final placements before checking any late demands."""
    for initial in range(k // size + 1):
        for old in range(k - initial * size + 1):
            outcomes = set()
            for switches in range(min(g, k // size - initial) + 1):
                changed = (initial + switches) * size
                for new in range(k - changed + 1):
                    forward = max(0, new - old) + shared * switches
                    backward = max(0, old - new)
                    if forward <= u and backward <= v:
                        outcomes.add((k - changed - new, changed + new))
            yield outcomes


def check_split(stats):
    for k in range(1, 8):
        full = (1 << (k + 1)) - 1
        for size in range(1, k + 1):
            if k % size:
                continue
            for u, v, g in product(range(k + 1), repeat=3):
                for shared in (False, True):
                    plans = list(service_sets(k, u, v, g, shared, size))
                    for extra in range(k + 1):
                        covers = set()
                        for plan in plans:
                            mask = 0
                            for spare_a, spare_r in plan:
                                for demand in range(k - spare_a, min(k, spare_r + extra) + 1):
                                    mask |= 1 << demand
                            covers.add(mask)
                        args = k, extra, u, v, g, shared
                        assert (full in covers) == sector_cover(*args, size), (args, size)
                        stats["sector_cases"] += 1
                        if full not in covers:
                            stats["need_early_signal"] += 1
                            if any(mask & 1 and mask & (1 << k) for mask in covers):
                                stats["endpoints_only_false_positive"] += 1
                        if size == 1:
                            messages = count_messages(covers, full)
                            assert messages == early_messages(*args)
                            stats["signal_cases"] += 1


def run():
    seed = 24012026
    rng = random.Random(seed)
    stats = Counter()
    for c in range(1, 5):
        for a in range(c + 1):
            for _ in range(80):
                node = sample(rng, c, a, 3)
                accepted = compare(node, c, a, policy(node, c, a), stats)
                stats["trees"] += 1
                stats["causal_feasible"] += bool(accepted)
    check_split(stats)
    return dict(seed=seed, counts=stats)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    data = json.dumps(run(), sort_keys=True, indent=2)
    parser.parse_args().output.write_text(data + "\n")
    print(data)
