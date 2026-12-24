"""Cross-check causal eligibility against a literal two-engine reservation calendar."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
from random import Random


def finish(jobs, depth):
    """Acquire one result slot when production starts, release it after consumption."""
    producer = 0
    released = [0] * depth
    consumer = 0
    for i, (p, r) in enumerate(jobs):
        producer = max(producer, released[i % depth]) + p
        consumer = max(consumer, producer) + r
        released[i % depth] = consumer
    return consumer


def switch(jobs, chosen, a, b):
    return [(p - a, v + b) if j in chosen else (p, v) for j, (p, v) in enumerate(jobs)]


def controller(jobs, eligible, a, b):
    """The future eligibility bits are deliberately read one at a time."""
    suffix = sum(v for _, v in jobs)
    prefix = 0
    lengths = []
    for p, v in jobs:
        prefix += p
        lengths.append(prefix + suffix)
        suffix -= v
    longest = max(lengths)
    credit = longest
    selected = set()
    for i, (length, flag) in enumerate(zip(lengths, eligible, strict=True)):
        credit = min(credit, longest - length + a * flag)
        if flag:
            if credit <= b:
                break
            selected.add(i)
            credit -= a + b
    return selected


def unrestricted():
    rng = Random(2317)
    cases = 0
    for n in range(1, 10):
        for _ in range(18):
            a, b = rng.randrange(1, 5), rng.randrange(1, 6)
            jobs = [(rng.randrange(a + 1, 14), rng.randrange(1, 14)) for _ in range(n)]
            for flags in product(range(2), repeat=n):
                active = [i for i in range(n) if flags[i]]
                chosen = controller(jobs, iter(flags), a, b)
                causal = finish(switch(jobs, chosen, a, b), n)
                best = min(finish(switch(jobs, subset, a, b), n)
                           for size in range(len(active) + 1)
                           for subset in combinations(active, size))
                assert causal == best
                cases += 1
    return cases


def physical_jobs(d, extra):
    """One anchor and one triplet. Reuse the reset as the next anchor."""
    r = d + extra
    return ((r, r), (r + 1, r), (r + d, r), (r + 2*d - 2, r))


def schedule(d, decisions, extra=0):
    anchor, a, b, reset = physical_jobs(d, extra)
    jobs = [anchor]
    for x, y in decisions:
        for (p, r), selected in ((a, x), (b, y), (reset, 0)):
            jobs.extend([(1, 1)] * (d - 2))
            jobs.append((p - d * selected, r + d * selected))
    return jobs


def test_block(d, g, extra):
    """Every pair of actions including dominated choices, without assuming a policy."""
    baseline = finish(schedule(d, [(0, 0)] * g, extra), d)
    for choices in product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=g):
        observed = finish(schedule(d, choices, extra), d)
        predicted = baseline - sum(d-1 if x else d*y for x, y in choices)
        assert observed == predicted
    fixed = schedule(d, [(1, 0)] * g, extra)
    assert finish(fixed, d + 1) == baseline - d*g
    return 4**g


def causal_game(d, g):
    """Minimax over actual terminal calendars with a public Hamming weight."""
    common = finish(schedule(d, [(0, 0)] * g), d)

    @lru_cache(maxsize=None)
    def play(history, remaining):
        if len(history) == g:
            return finish(schedule(d, history), d)
        possible = [flag for flag in (0, 1) if 0 <= remaining - flag <= g - len(history) - 1]
        return min(max(min(play(history + ((x, y),), remaining - flag)
                           for y in range(flag+1)) for flag in possible) for x in (0, 1))

    for count in range(g + 1):
        deadline = common - (d-1)*g - count
        assert play((), count) - deadline == min(count, (d-1)*(g-count))
    # For equal-weight words, compute optimal actions at each prefix in hindsight.
    count = g // 2
    admissible = {}
    for ones in combinations(range(g), count):
        word = tuple(int(j in ones) for j in range(g))
        choices = product(*(tuple(product((0, 1), range(flag+1))) for flag in word))
        deadline = common - (d-1)*g - count
        winners = {tuple(x for x, _ in actions) for actions in choices
                   if finish(schedule(d, actions), d) <= deadline}
        assert winners == {tuple(1 - flag for flag in word)}
        admissible[word] = next(iter(winners))
    for one, two in combinations(admissible, 2):
        j = next(i for i in range(g) if one[i] != two[i])
        assert admissible[one][j] != admissible[two][j]
    assert len(admissible) == comb(g, count)
    return dict(depth=d, pairs=g, public_count=count, deadline=deadline,
                no_hint=play((), count), one_extra_slot=finish(schedule(d, [(1, 0)] * g), d+1),
                mutually_incompatible=len(admissible))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "unrestricted_flags": unrestricted(),
        "physical_calendars": sum(test_block(d, g, extra) for d in (2, 3, 4, 5, 8, 16)
                                  for g in (1, 3, 6) for extra in (0, 7)),
        "games": [causal_game(d, g) for d in (2, 3, 5, 8) for g in (2, 4, 6)],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
