"""Synthesize a common finite-precision addition tree for a returned vector."""

import argparse
from collections import Counter, defaultdict
from functools import cache
import gzip
from itertools import product
import json
from pathlib import Path

from audit_bucket_receiver import encoded_inputs
from audit_dyadic_reduction_exactness import round_significand
from audit_receiver_partitions import positions
from contrast_operand_lowering import quantize
from dyadic_reduction_exactness import ExtremalSubsets, significand_width
from dyadic_signed_observer import prepare
from learned_rank_geometry_inputs import gemm, sana
from packet_residual_envelope import partition


ROOT = Path(__file__).resolve().parents[1]
PRECISIONS = (16, 24)
FORMATS = ("int8", "e4m3-pot", "e2m1-pot")
SERVICE = {"tight": (1, 2), "paced": (2, 4), "roomy": (1, 8)}


def intervals(vectors):
    """Required significand width of every contiguous subtotal."""
    n = len(vectors)
    widths = [[0] * (n + 1) for _ in range(n)]
    for start in range(n):
        state = (0,) * len(vectors[0])
        for end in range(start, n):
            state = tuple(a + b for a, b in zip(state, vectors[end], strict=True))
            widths[start][end + 1] = max(map(significand_width, state))
    return widths


def allowed(widths, start, stop, precision, root_round):
    root = start == 0 and stop == len(widths) and stop > 1
    return widths[start][stop] <= precision or (root and root_round)


def min_stack(widths, precision, root_round=False):
    """Least live slots when leaves enter in order and each node rounds exactly."""
    n = len(widths)
    sizes = [[None] * (n + 1) for _ in range(n)]
    for length in range(1, n + 1):
        for start in range(n - length + 1):
            stop = start + length
            if not allowed(widths, start, stop, precision, root_round):
                continue
            if length == 1:
                sizes[start][stop] = 1
                continue
            sizes[start][stop] = min((max(left, 1 + right)
                                      for middle in range(start + 1, stop)
                                      if (left := sizes[start][middle]) is not None
                                      and (right := sizes[middle][stop]) is not None), default=None)
    return sizes[0][n]


def precision_frontier(widths, max_slots, *, root_round=False):
    """Least precision at each slot budget in the left-first, fixed-order model."""
    n = len(widths)
    needed = [[[None] * (max_slots + 1) for _ in range(n + 1)] for _ in range(n)]
    for length in range(1, n + 1):
        for start in range(n - length + 1):
            stop = start + length
            width = 0 if root_round and length == n and n > 1 else widths[start][stop]
            for room in range(1, max_slots + 1):
                if length == 1:
                    needed[start][stop][room] = width
                elif room > 1:
                    needed[start][stop][room] = min((max(width, left, right)
                        for k in range(start + 1, stop)
                        if (left := needed[start][k][room]) is not None
                        and (right := needed[k][stop][room - 1]) is not None), default=None)
    return tuple(needed[0][n][1:])


def earliest(widths, precision, releases, expirations, slots, *, root_round=False):
    """Serialize each leaf acceptance or top-of-stack addition in a model tick."""
    n = len(widths)
    states = {(): 0}
    for _ in range(2 * n - 1):
        following = {}

        def offer(stack, finish):
            if finish < following.get(stack, float("inf")):
                following[stack] = finish

        for stack, clock in states.items():
            end = stack[-1] if stack else 0
            if end < n and len(stack) < slots and widths[end][end + 1] <= precision:
                when = max(clock, releases[end])
                if when < expirations[end]:
                    offer((*stack, end + 1), when + 1)
            if len(stack) >= 2:
                start = stack[-3] if len(stack) >= 3 else 0
                if allowed(widths, start, end, precision, root_round):
                    offer((*stack[:-2], end), clock + 1)
        states = following
    return states.get((n,))


@cache
def trees(start, stop):
    if start + 1 == stop:
        return (start,)
    return tuple((left, right) for mid in range(start + 1, stop)
                 for left in trees(start, mid) for right in trees(mid, stop))


def operations(tree):
    if isinstance(tree, int):
        return ((tree,),)
    left, right = tree
    first, second = operations(left), operations(right)
    return (*first, *second, first[-1] + second[-1])


def brute(vectors, precision, releases, expirations, slots, root_round):
    best = None
    stack_low = None
    for tree in trees(0, len(vectors)):
        live = clock = high = 0
        valid = True
        time_valid = True
        for indices in operations(tree):
            terms = [vectors[i] for i in indices]
            width = max(significand_width(sum(lane)) for lane in zip(*terms, strict=True))
            final = len(indices) == len(vectors) and len(indices) > 1
            if width > precision and not (root_round and final):
                valid = False
                break
            if len(indices) == 1:
                i, = indices
                clock = max(clock, releases[i])
                time_valid &= clock < expirations[i]
                live += 1
            else:
                live -= 1
            high = max(high, live)
            clock += 1
        if valid:
            stack_low = high if stack_low is None else min(stack_low, high)
            if time_valid and high <= slots:
                best = clock if best is None else min(best, clock)
    return stack_low, best


def controls():
    cases = 0
    for values in product((-9, -4, -1, 0, 1, 3, 8), repeat=4):
        vectors = tuple((value, -values[-i-1]) for i, value in enumerate(values))
        widths = intervals(vectors)
        for precision, slots, root in product((3, 4), (2, 3, 4), (False, True)):
            releases, expirations = (0, 1, 2, 4), (2, 5, 6, 8)
            want = brute(vectors, precision, releases, expirations, slots, root)
            assert want == (min_stack(widths, precision, root),
                            earliest(widths, precision, releases, expirations, slots, root_round=root))
            needed = precision_frontier(widths, slots, root_round=root)[-1]
            assert (needed is not None and needed <= precision) == (want[0] is not None and want[0] <= slots)
            cases += 1
    example = ((1, 16), (-1, -1), (16, 1))
    width = intervals(example)
    assert min_stack(width, 3) is None
    assert [min_stack(intervals(tuple((x,) for x in lane)), 3) for lane in zip(*example)] == [2, 3]
    return cases + 2


def assess(vectors, counts, precision, widths, frontier):
    n = len(vectors)
    by_lane = tuple(zip(*vectors, strict=True))
    attainable = min_stack(widths, precision)
    root_safe = min_stack(widths, precision, root_round=True)
    all_tree = all(ExtremalSubsets.observe(lane).required_precision()[0] <= precision for lane in by_lane)
    comb = all(widths[0][i + 1] <= precision for i in range(n)) and all(widths[i][i + 1] <= precision for i in range(n))
    scalar = [min_stack(intervals(tuple((x,) for x in lane)), precision) for lane in by_lane]
    scalar_possible = sum(x is not None for x in scalar)
    assert not all_tree or attainable is not None
    assert not comb or attainable in (1, 2)
    assert attainable is None or all(x is not None for x in scalar)
    counts.update(vectors=1, lanes=len(by_lane), all_tree=all_tree, comb=comb,
                  some_common=attainable is not None, one_rounded_root=root_safe is not None,
                  scalar_exact_lanes=scalar_possible, all_scalar=scalar_possible == len(by_lane))
    if attainable is not None:
        counts[f"common_stack_{attainable}"] += 1
    for slot, needed in enumerate(frontier, 1):
        fits = needed is not None and needed <= precision
        assert fits == (root_safe is not None and root_safe <= slot)
        if fits:
            counts[f"rounded_root_stack_budget_{slot}"] += 1
    if root_safe is not None:
        for name, (spacing, lease) in SERVICE.items():
            releases = tuple(i * spacing for i in range(n))
            expiration = tuple(tick + lease for tick in releases)
            for slots in (2, 3, 4):
                outcome = earliest(widths, precision, releases, expiration, slots, root_round=True)
                if outcome is not None:
                    counts[f"service_{name}_{slots}"] += 1
                    counts[f"finish_{name}_{slots}"] += outcome


def returned(rows, values, spans):
    vectors = []
    for lo, hi in spans:
        subtotal = tuple(sum(int(w) * int(x) for w, x in zip(row[lo:hi], values[lo:hi], strict=True))
                         for row in rows)
        if any(subtotal):
            vectors.append(subtotal)
    return tuple(vectors) or (tuple(0 for _ in rows),)


def collect_case(case, summary):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    matrix, _, _ = prepare(weights, allow_wide=weights.shape[0] <= 4)
    spans = positions(partition(case.scale_groups, matrix.shape[1], 256))
    rows = matrix.tolist()
    if case.domain == "sana":
        rows = [tuple(code for lo, hi in spans for code in quantize(row[lo:hi], 8)) for row in rows]
    encodings = encoded_inputs(case, spans)
    for fmt in FORMATS:
        for _, values, _ in encodings[fmt]:
            atoms = returned(rows, values, spans)
            widths = intervals(atoms)
            frontier = precision_frontier(widths, 4, root_round=True)
            for precision in PRECISIONS:
                key = f"{case.domain}/{case.route}/{case.receiver}/{fmt}/{precision}"
                counts = summary[key]
                assess(atoms, counts, precision, widths, frontier)
                if precision == 24:
                    for lane in zip(*atoms, strict=True):
                        wire = tuple(round_significand(x, 24) for x in lane)
                        counts["wire_changes_correct_rounding"] += (
                            round_significand(sum(wire), 24) != round_significand(sum(lane), 24))


def experiment():
    summary = defaultdict(Counter)
    for case in gemm():
        if case.receiver == "local":
            collect_case(case, summary)
    for case in sana():
        if case.receiver in ("local", "horizontal"):
            collect_case(case, summary)
    return dict(controls=controls(), service=SERVICE, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    result = experiment()
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Verified {result['controls']} ordered tree and service controls.")


if __name__ == "__main__":
    main()
