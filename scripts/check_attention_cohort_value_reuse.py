"""Price exact V reuse across two sampled query cohorts with late demand."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from attention_value_certificate import PROTOCOL, ROOT, heads
from check_attention_paid_value_source import GEOMETRY, ISSUE, PROJECTION_K
from check_attention_rank_reader_retention import KEYS_PER_PANEL, VALUE_WORD_BYTES
from residual_k_service_calendar import ceil_div


PRIOR = ROOT / "reports/statistics/2026-12-20-attention-paid-value-source/result.json"
WIDTH = 64
VALUE_PANEL = KEYS_PER_PANEL * WIDTH * VALUE_WORD_BYTES
CAPS = (VALUE_PANEL, 2 * VALUE_PANEL)
QUERIES = frozenset(range(4))


def support(probabilities, cohort):
    return {i // KEYS_PER_PANEL for q in cohort for i, p in enumerate(probabilities[q]) if p}


def output(probabilities, value, panels):
    keys = [i for i in range(len(probabilities))
            if probabilities[i] and i // KEYS_PER_PANEL in panels]
    return [sum(probabilities[i] * value[i][channel] for i in keys) for channel in range(WIDTH)]


def compare_missing(probabilities, value, earlier, later, cohort):
    missed = later - earlier
    if not missed:
        return None
    for q in sorted(cohort):
        reference = output(probabilities[q], value, later)
        incomplete = output(probabilities[q], value, earlier)
        if reference != incomplete:
            j = next(index for index, (a, b) in enumerate(zip(reference, incomplete, strict=True)) if a != b)
            return dict(query=q, channel=j, missed=sorted(missed), delta=reference[j] - incomplete[j])
    return dict(missed=sorted(missed))


def allocation(counts, early, late, held):
    """Retain exactly the declared panels between two ordered V readers."""
    live = memory = rows = 0
    sizes = [n * WIDTH * VALUE_WORD_BYTES for n in counts]
    for i in sorted(early):
        live += sizes[i]
        memory = max(memory, live)
        rows += counts[i]
        if i not in held:
            live -= sizes[i]
    boundary = live
    # Retire useless speculative reservations before consuming the new group.
    for i in held - late:
        live -= sizes[i]
    for i in sorted(late):
        if i not in held:
            live += sizes[i]
            rows += counts[i]
            memory = max(memory, live)
        live -= sizes[i]
    assert live == 0
    return dict(rows=rows, peak=memory, boundary=boundary, kept=sorted(held),
                redundant=sorted(held - late))


def subsets(values):
    ordered = sorted(values)
    for count in range(len(ordered)+1):
        for kept in combinations(ordered, count):
            yield frozenset(kept)


def fixed_credit(counts, early, capacity):
    # The second group's required panels are unknown. Reserve room for
    # its largest possible regenerated panel. Optimize retained source
    # rows using only the first group's support and the capacity.
    all_panels = set(range(len(counts)))
    def score(held):
        return (-sum(counts[i] for i in held), tuple(sorted(held)))
    admissible = (keep for keep in subsets(early)
                  if allocation(counts, early, all_panels, keep)["peak"] <= capacity)
    return min(admissible, key=score)


def optimal_credit(counts, early, late, capacity):
    options = (allocation(counts, early, late, held) for held in subsets(early & late))
    return min((record for record in options if record["peak"] <= capacity),
               key=lambda row: (row["rows"], row["peak"], row["kept"]))


def evaluate(key, probabilities, v, ep, ev, width):
    n = len(v)
    counts = [min(KEYS_PER_PANEL, n - i) for i in range(0, n, KEYS_PER_PANEL)]
    all_panels = frozenset(range(len(counts)))
    groups = []
    for cohort in combinations(sorted(QUERIES), 2):
        second = QUERIES - set(cohort)
        left = support(probabilities, cohort)
        right = support(probabilities, second)
        covered = left | right
        assert covered == support(probabilities, QUERIES)
        if not groups:
            assert all(output(row, v, covered) == output(row, v, all_panels) for row in probabilities)
        witness = compare_missing(probabilities, v, left, right, second)
        if witness is not None and "delta" in witness:
            witness["binary_exponent"] = ep + ev
        joint_rows = sum(counts[i] for i in covered)
        baseline = allocation(counts, left, right, frozenset())
        assert baseline["rows"] - joint_rows == sum(counts[i] for i in left & right)
        assert allocation(counts, left, right, left & right)["rows"] == joint_rows
        options = {}
        for cap in CAPS:
            held = fixed_credit(counts, left, cap)
            causal = allocation(counts, left, right, held)
            optimal = optimal_credit(counts, left, right, cap)
            assert causal["peak"] <= cap
            rows = causal["rows"] - joint_rows
            options[cap] = dict(causal=causal, optimal=optimal,
                                repeated_rows=rows, optimistic_repeated_ticks=rows * ceil_div(width, PROJECTION_K) * ISSUE,
                                additional_x_bytes=rows * width * VALUE_WORD_BYTES)
        groups.append(dict(earlier=cohort, first_panels=sorted(left), second_panels=sorted(right),
                           union=sorted(covered), joint_rows=joint_rows, independent=baseline,
                           witness=witness, credits=options))
    return dict(head=key, counts=counts, partitions=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    geometry = GEOMETRY.read_bytes()
    reference = PRIOR.read_bytes()
    width = next(row["K"] for row in json.loads(geometry)["matrix_shapes"]
                 if row["name"] == "blocks.0.attn.qkv")
    spec = dict(json.loads(protocol), calls=list(range(12)), heads=list(range(6)))
    records = [evaluate(key, p, v, ep, ev, width) for key, p, v, ep, ev in heads(spec)]
    reference_support = {tuple(row["head"]): row["zero"] for row in json.loads(reference)["cases"]}
    for row in records:
        matched = reference_support.get(tuple(row["head"]))
        if matched is not None:
            present = set(row["partitions"][0]["union"])
            assert matched == sorted(set(range(len(row["counts"]))) - present)
    args.output.write_text(json.dumps(dict(
        protocol_sha256=sha256(protocol).hexdigest(),
        source_geometry_sha256=sha256(geometry).hexdigest(),
        paid_calendar_sha256=sha256(reference).hexdigest(), records=records,
    ), separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
