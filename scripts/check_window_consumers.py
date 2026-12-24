"""Independent finite oracle for two valid sliding sums and an activation predicate."""
import argparse
from itertools import product
import json
from pathlib import Path


def partitions(size, prefix=(0,)):
    """Each unlabelled partition once, in restricted growth order."""
    if len(prefix) == size:
        yield prefix
        return
    for code in range(max(prefix) + 2):
        yield from partitions(size, prefix + (code,))


def formula(labels, width):
    q = len(labels)
    middle = 1 + (width - 1) * (q - 1)
    count = q * q * middle
    last = {}
    for value, label in enumerate(labels):
        if label in last:
            gap = value - last[label]
            count -= (q - gap) * (middle - gap)
        last[label] = value
    return count


def sumsets(q, width):
    """Enumerate input words, with no difference formula."""
    sets = [set() for _ in range(q)]
    for word in product(range(q), repeat=width + 1):
        sets[word[0]].add((sum(word[:-1]), sum(word[1:])))
    return sets


def all_partitions(q, width):
    table = sumsets(q, width)
    extrema = {}
    checked = 0
    for labels in partitions(q):
        classes = max(labels) + 1
        images = [set() for _ in range(classes)]
        for label, outputs in zip(labels, table):
            images[label].update(outputs)
        actual = sum(map(len, images))
        assert actual == formula(labels, width)
        low, high = extrema.get(classes, (actual, actual))
        extrema[classes] = (min(low, actual), max(high, actual))
        checked += 1
    middle = 1 + (width - 1) * (q - 1)
    for k, (low, high) in extrema.items():
        base = q*q*middle
        assert low == base - (q-k)*(q-1)*(middle-1)
        assert high == base - (q-k)**2*(middle-k)
    return dict(q=q, width=width, partitions=checked, extrema=extrema)


def winograd(word):
    """F(2,3) with the unnormalized filter (1,1,1), clearing halves."""
    a, b, c, d = word
    transformed = (a-c, b+c, c-b, b-d)
    u, v, w, z = (x*y for x, y in zip(transformed, (1, 3, 1, 1)))
    outputs = (2*u+v+w, v-w-2*z)
    assert all(x % 2 == 0 for x in outputs)
    return tuple(x // 2 for x in outputs)


def word_tables():
    rules = {"none": (0, 0, 0, 0), "sign": (0, 0, 1, 1),
             "outer": (1, 0, 0, 1), "parity": (0, 1, 0, 1),
             "both": (0, 1, 2, 3)}
    labels = {key: {} for key in rules}
    inputs = []
    for word in product(range(4), repeat=4):
        direct = sum(word[:3]), sum(word[1:])
        assert direct == winograd(word)
        entry = []
        for name, rule in rules.items():
            output = (*direct, rule[word[0]])
            index = labels[name].setdefault(output, len(labels[name]))
            if name == "sign":
                entry.append(index)
        inputs.append(entry[0])
    spaces = {}
    for name, table in labels.items():
        count = len(table)
        bits = (count**5-1).bit_length()
        spaces[name] = dict(classes=count, five_groups_bits=bits,
                            packet_count=(bits+31)//32)
    assert [r["classes"] for r in spaces.values()] == [58, 76, 90, 92, 112]
    assert [r["packet_count"] for r in spaces.values()] == [1, 1, 2, 2, 2]
    decoded = list(labels["sign"])
    for index, word in zip(inputs, product(range(4), repeat=4)):
        assert decoded[index] == (sum(word[:3]), sum(word[1:]), int(word[0] >= 2))
    return spaces, inputs, decoded


def pack(values):
    word = sum((v & 15) << (4*i) for i, v in enumerate(values))
    a, b, c, d, e = (v >> 4 for v in values)
    return word | ((a+5*b) << 20) | ((c+5*d+25*e) << 25)


def unpack(word):
    pair, triple = (word >> 20) & 31, word >> 25
    high = (pair % 5, pair // 5, triple % 5, (triple // 5) % 5, triple // 25)
    return tuple(16*h + ((word >> (4*i)) & 15) for i, h in enumerate(high))


def independent_fields():
    # The Cartesian product of these subfields includes every valid quintuple.
    for highs in product(range(5), repeat=5):
        row = tuple(v << 4 for v in highs)
        word = pack(row)
        assert word < 2**32 and word & (2**20-1) == 0 and unpack(word) == row
    for nibbles in product(range(16), repeat=5):
        word = pack(nibbles)
        assert word < 2**20 and unpack(word) == nibbles
    return dict(high_tuples=5**5, low_tuples=16**5, valid_tuples=76**5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = [all_partitions(q, width) for width in (2, 3, 4)
              for q in range(2, 9)]
    spaces, inputs, outputs = word_tables()
    result = dict(partitions=sum(r["partitions"] for r in checks),
                  series=len(checks), direct_winograd_words=len(inputs),
                  spaces=spaces, packing=independent_fields(), checks=checks,
                  input_to_code=inputs, code_to_output=outputs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
