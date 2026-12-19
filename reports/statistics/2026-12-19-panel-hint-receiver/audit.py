"""Count exact continuation classes of a shared matrix stream with a late panel.

Python 3.10+ standard library. The main computation works backwards from
decisions. An independent small check enumerates raw input histories.
"""

from itertools import product
import json

PANELS = ("00", "01", "10", "11")
ALPHABET = tuple(product((-1, 0, 1), (-1, 0, 1), (0, 1), (0, 1)))
GROUPS = {
    "none": (PANELS,),
    "early": tuple((p,) for p in PANELS),
}
for mask in range(7):
    left = (PANELS[0],) + tuple(p for i, p in enumerate(PANELS[1:]) if mask & (1 << i))
    right = tuple(p for p in PANELS if p not in left)
    GROUPS["+".join(left) + "|" + "+".join(right)] = (left, right)


def prefixes(t):
    return product(range(-t, t + 1), range(-t, t + 1), range(t + 1), range(t + 1))


def output(sums, panel):
    i, j = map(int, panel)
    mean, contrast = sums[i], sums[2 + j]
    return mean + contrast, mean - contrast


def responses(pair, receiver, t):
    """Integer comparisons at the two ends of the permitted band."""
    left, right = pair
    if receiver == "centered":
        for offset in range(t + 1):
            delta = left + offset - (right - offset)
            square = delta * delta
            denominator = square + 4 * t * t
            if 2 * square <= denominator:
                yield True
            else:
                assert 8 * t * square > (4 * t + 1) * denominator
                yield False
    else:
        queries = ((0, 0),) if receiver == "fixed" else (
            pair for q in range(-t, 3 * t + 1) for pair in ((q, -2 * t), (-2 * t, q))
        )
        for first, second in queries:
            value = max(0, left + first, right + second)
            assert value <= t or 8 * value > 8 * t + 1
            yield value <= t


def partition(keys):
    ids = {}
    return {item: ids.setdefault(key, len(ids)) for item, key in keys}


def backwards(t, receiver):
    # The four panels are permutations of the sources. The same two-channel
    # continuation table applies to each. No rank or width estimate enters it.
    increments = sorted({output(x, "00") for x in ALPHABET})
    tables = [None] * (t + 1)
    for step in reversed(range(t + 1)):
        pairs = ((m + d, m - d) for m in range(-step, step + 1) for d in range(step + 1))
        if step == t:
            tables[step] = partition((p, tuple(responses(p, receiver, t))) for p in pairs)
        else:
            following = tables[step + 1]
            tables[step] = partition(
                ((a, b), tuple(following[a + u, b + v] for u, v in increments))
                for a, b in pairs
            )

    counts = {name: [] for name in GROUPS}
    for step, table in enumerate(tables):
        labels = {tuple(table[output(s, p)] for p in PANELS) for s in prefixes(step)}
        for name, groups in GROUPS.items():
            sizes = []
            for group in groups:
                indices = tuple(PANELS.index(p) for p in group)
                sizes.append(len({tuple(label[i] for i in indices) for label in labels}))
            counts[name].append(max(sizes))
    return counts


def raw_check(t, receiver, expected):
    # Form the eight signed integer dot products with explicit rows.
    weights = (
        (1, 0, 1, 0), (1, 0, -1, 0), (1, 0, 0, 1), (1, 0, 0, -1),
        (0, 1, 1, 0), (0, 1, -1, 0), (0, 1, 0, 1), (0, 1, 0, -1),
    )
    terminal = {}
    for stream in product(ALPHABET, repeat=t):
        y = [sum(sum(x * a for x, a in zip(row, w)) for row in stream) for w in weights]
        answers = {}
        for i, name in enumerate(PANELS):
            a, b = y[2 * i:2 * i + 2]
            if receiver == "centered":
                bits = tuple(abs(a - b + 2 * q) <= 2 * t for q in range(t + 1))
            elif receiver == "relu":
                bits = tuple(channel + q <= t for q in range(-t, 3 * t + 1) for channel in (a, b))
            else:
                bits = (a <= t and b <= t,)
            answers[name] = bits
        terminal[stream] = answers

    for k in range(t + 1):
        for name, groups in GROUPS.items():
            sizes = []
            for group in groups:
                signatures = set()
                for prefix in product(ALPHABET, repeat=k):
                    signatures.add(tuple(
                        terminal[prefix + suffix][p]
                        for suffix in product(ALPHABET, repeat=t - k)
                        for p in group
                    ))
                sizes.append(len(signatures))
            assert max(sizes) == expected[name][k]


def peak(counts, hint, release, choice):
    # Cuts precede the announcements. At release the old summary must still
    # be able to answer either hint. Thereafter the group is publicly visible.
    assert 0 <= release <= choice < len(counts["none"])
    return max(
        max(counts["none"][:release + 1]),
        max(counts[hint][release:choice + 1]),
        max(counts["early"][choice:]),
    )


def main():
    report = {}
    for receiver in ("relu", "centered", "fixed"):
        raw_check(2, receiver, backwards(2, receiver))
        counts = backwards(8, receiver)
        table = {
            name: [peak(counts, name, release, 6) for release in range(7)]
            for name in GROUPS
        }
        report[receiver] = {"cut_counts": counts, "peak_by_release": table}
        print(receiver, {key: values[0] for key, values in table.items()})
    print("raw history audit passed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
