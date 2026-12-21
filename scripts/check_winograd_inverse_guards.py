"""Count exact Winograd inverse error profiles and streaming decision states."""

import argparse
from collections import Counter
import json
from pathlib import Path

from check_shared_dyadic_error import rounded


F23_ABSOLUTE = ((1, 0), (1, 1), (1, 1), (0, 1))
ZERO = (0, 0, 0, 0)


def add(left, right):
    return tuple(a + b for a, b in zip(left, right, strict=True))


def columns(multipliers):
    return tuple(
        tuple(scale * a * b for a in F23_ABSOLUTE[row] for b in F23_ABSOLUTE[col])
        for (row, col), scale in zip(((r, c) for r in range(4) for c in range(4)),
                                    multipliers, strict=True)
    )


def prefixes(ordered):
    states = [{ZERO}]
    for column in ordered:
        previous = states[-1]
        states.append(previous | {add(point, column) for point in previous})
    return states


# Return the minimum number of fixed-width bits for a nonempty alphabet.
def bits(count):
    return (count - 1).bit_length()


def signature_summary(plane_columns):
    product = 1
    groups = Counter(plane_columns)
    for count in groups.values():
        product *= count + 1
    profiles = prefixes(plane_columns)[-1]
    return dict(group_sizes=sorted(groups.values()),
                count_vectors=product, count_vector_bits=bits(product),
                profile_vectors=len(profiles), profile_bits=bits(len(profiles)))


def ordered_guard(ordered, threshold):
    states = prefixes(ordered)
    labels = {p: int(max(p) > threshold) for p in states[-1]}
    sizes = [len(set(labels.values()))]
    for index in reversed(range(len(ordered))):
        signatures = {}
        next_labels = {}
        for profile in states[index]:
            transitions = (labels[profile], labels[add(profile, ordered[index])])
            label = signatures.setdefault(transitions, len(signatures))
            next_labels[profile] = label
        labels = next_labels
        sizes.append(len(signatures))
    sizes.reverse()
    assert sizes[0] == 1
    return dict(threshold=threshold, states=sizes, maximum_bits=max(map(bits, sizes)))


def verify_guard(plane_columns, order, threshold, state_counts):
    # Independent exhaustive suffix tuples at selected cuts.
    ordered = [plane_columns[i] for i in order]
    for cut in (0, 4, 8, 12, 16):
        early, late = ordered[:cut], ordered[cut:]
        prefixes_at_cut = prefixes(early)[-1]
        suffix_contributions = [ZERO]
        for column in late:
            suffix_contributions += [add(p, column) for p in suffix_contributions]
        profiles_by_prefix = {
            tuple(max(add(prefix, suffix)) <= threshold for suffix in suffix_contributions)
            for prefix in prefixes_at_cut
        }
        assert len(profiles_by_prefix) == state_counts[cut]


def paired_fibers(plane_columns):
    triples = [tuple(4 * i + j for j in (0, 1, 3)) for i in range(4)]
    triples.append((2, 6, 14))
    forms = [(i, j) for a, b, c in triples for i, j in ((a, b), (b, c))]
    forms.append((10,))
    column_keys = [sum(1 << row for row, form in enumerate(forms) if i in form)
                   for i in range(16)]
    locations = [(0, ZERO)]
    for key, column in zip(column_keys, plane_columns, strict=True):
        locations += [(seen ^ key, add(profile, column)) for seen, profile in locations]
    fibers = {}
    counts = Counter()
    for seen, profile in locations:
        fibers.setdefault(seen, set()).add(profile)
        counts[seen] += 1
    assert len(fibers) == 1 << 11 and set(counts.values()) == {32}
    sizes = Counter(map(len, fibers.values()))
    ambiguous = [sum(any(max(p) <= q for p in fiber) and any(max(p) > q for p in fiber)
                     for fiber in fibers.values()) for q in range(10)]
    one_triple = []
    for a in range(4):
        for b in range(4):
            outcomes = {(rounded(a - r, 2) + rounded(r, 2),
                         rounded(b + r, 2) - rounded(r, 2)) for r in range(4)}
            one_triple.append(dict(paired_values=[a, b], distinct_rounded_pairs=len(outcomes)))
    assert max(row["distinct_rounded_pairs"] for row in one_triple) >= 3
    return dict(observation_fibers=len(fibers), profile_count_histogram=sizes,
                maximum_side_bits=bits(max(sizes)), zero_fiber_profiles=len(fibers[0]),
                ambiguous_threshold_fibers=ambiguous, separate_rounding_one_triple=one_triple)


def run():
    uniform = columns([1] * 16)
    mixed = columns([1 << ((row + col) % 3) for row in range(4) for col in range(4)])
    orders = {
        "row_major": list(range(16)),
        "larger_support_first": sorted(range(16), key=lambda i: -sum(uniform[i])),
    }
    assert signature_summary(uniform)["count_vectors"] == 6480
    guards = {}
    for key, order in orders.items():
        ordered = [uniform[i] for i in order]
        guards[key] = [ordered_guard(ordered, threshold) for threshold in range(10)]
        for threshold in (0, 2, 4, 7, 9):
            verify_guard(uniform, order, threshold, guards[key][threshold]["states"])
    return dict(uniform=signature_summary(uniform), mixed=signature_summary(mixed),
                mixed_weights=[1 << ((r + c) % 3) for r in range(4) for c in range(4)],
                orders=orders, fixed_threshold=guards, paired=paired_fibers(uniform))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
