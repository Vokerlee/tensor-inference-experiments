"""Price a candidate Jensen signal using exact probability representations."""

from collections import Counter
from itertools import accumulate
import json
from math import prod

from attention_value_certificate import PROTOCOL, heads
from compare_attention_mass_oracles import block_data, optimize, verify
from compare_attention_prefix_mass import DENOMINATOR, WIDTH, add


GROUP = 256


def floor_root(number, degree):
    assert degree >= 1 and number >= 0
    if number < 2 or degree == 1:
        return number
    low, high = 0, 1 << ((number.bit_length() + degree - 1) // degree)
    while high - low > 1:
        probe = (high + low) // 2
        if pow(probe, degree) <= number:
            low = probe
        else:
            high = probe
    assert pow(low, degree) <= number < pow(low + 1, degree)
    return low


def geometric_mass(weights):
    if not weights:
        return 0
    return len(weights) * floor_root(prod(weights), len(weights))


def groups_after(probabilities, start):
    boundary = min(len(probabilities), (start // GROUP + 1) * GROUP)
    if start == len(probabilities):
        return ()
    return (probabilities[start:boundary], *(
        probabilities[i:i + GROUP] for i in range(boundary, len(probabilities), GROUP)
    ))


def profiles(probabilities, widths, masses):
    prefix = list(accumulate(masses))
    ends = list(accumulate(widths))
    total = prefix[-1]
    result = {name: [] for name in ("prefix", "known", "half", "minimum", "mean", "mean_loss", "grouped")}
    groups = []
    for end, seen in zip(ends, prefix, strict=True):
        tail = probabilities[end:]
        single = geometric_mass(tail)
        partition = groups_after(probabilities, end)
        grouped = sum(map(geometric_mass, partition))
        minimum = len(tail) * min(tail) if tail else 0
        # The geometric-mean enclosure is rounded down before the
        # group size multiplies it. Each split's floor can lose a unit,
        # so only the real-valued Jensen bounds are ordered.
        assert 0 <= minimum <= single <= sum(tail) and 0 <= grouped <= sum(tail)
        for key, bound in (
                ("prefix", seen), ("known", total), ("half", max(seen, total // 2)),
                ("minimum", seen + minimum), ("mean", seen + single),
                ("mean_loss", seen + single // 2), ("grouped", seen + grouped)):
            assert seen <= bound <= total
            result[key].append(bound)
        groups.append(len(partition))
    return result, groups


def greedy(widths, vectors, caps):
    state = (0,) * len(vectors[0])
    selected = []
    for vector, cap in zip(vectors, caps, strict=True):
        after = add(state, vector)
        if max(after) <= cap:
            selected.append(True)
            state = after
        else:
            selected.append(False)
    return dict(mask=selected, positions=sum(w for w, use in zip(widths, selected, strict=True) if use))


def fixture():
    # log2 weights -4,+4 and 0,0 produce the same mean logit.
    # Their sums are 257/16 and 2, respectively.
    assert geometric_mass((1, 256)) == geometric_mass((16, 16)) == 32
    assert sum((1, 256)) == 257 and sum((16, 16)) == 32
    return dict(common_lower_numerator=32, totals_in_sixteenths=[257, 32])


def main():
    rows = []
    totals, greedy_totals = Counter(), Counter()
    for head, probabilities, values, _, _ in heads(json.loads(PROTOCOL.read_text())):
        vmax = max(max(map(abs, row)) for row in values)
        dimensions = len(values[0])
        for query, p in enumerate(probabilities):
            data = tuple(block_data(p, values))
            widths, masses, vectors, _ = zip(*data)
            assert all(x >= 0 for x in p)
            bounds, group_counts = profiles(p, widths, masses)
            record = {}
            for name, lower in bounds.items():
                caps = [mass * vmax // DENOMINATOR for mass in lower]
                optimum = optimize(widths, vectors, caps)
                causal = greedy(widths, vectors, caps)
                for choice in (optimum, causal):
                    verify(p, values, vmax, data, choice["mask"], caps)
                assert causal["positions"] <= optimum["positions"]
                totals[name] += optimum["positions"]
                greedy_totals[name] += causal["positions"]
                record[name] = dict(optimum=optimum["positions"], causal=causal["positions"],
                                    lower=lower)
            comparisons = {name: d["optimum"] for name, d in record.items()}
            assert comparisons["prefix"] <= comparisons["mean_loss"] <= comparisons["mean"] <= comparisons["known"]
            assert comparisons["prefix"] <= comparisons["grouped"] <= comparisons["known"]
            single_queries = len(widths) - 1
            grouped_queries = sum(group_counts)
            rows.append(dict(head=head, query=query, positions=len(p), groups=group_counts,
                             one_dot_tests=single_queries, grouped_dot_tests=grouped_queries,
                             one_mean_mac=dimensions * single_queries, grouped_mean_mac=dimensions * grouped_queries,
                             full_qk_mac=dimensions * len(p), record=record))
    assert len(rows) == 48
    assert [totals[mode] for mode in ("prefix", "half", "known")] == [22192, 23856, 24555]
    print(json.dumps(dict(fixture=fixture(), totals=totals, greedy=greedy_totals, rows=rows), indent=2))


if __name__ == "__main__":
    main()
