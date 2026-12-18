"""Exact arena placement and charged readout for sampled native GRN positions."""

import argparse
from collections import Counter
import gzip
import json
from itertools import product
from pathlib import Path

from audit_grn_retention_service import (
    COMPONENTS, HEAD, HEAD_BYTES, RETURN, TAIL_BYTES, WIDE_PAIR, choices,
)

SCRATCH = HEAD_BYTES + TAIL_BYTES + RETURN
CAPS = (40 * 1024, 44 * 1024, 48 * 1024)
PROFILES = ((1, 128, 32, 16), (8, 128, 32, 16), (8, 128, 64, 32))


def canonical_prefix(sizes, limit):
    live = 0
    for index, size in enumerate(sizes):
        if live + size > limit:
            return set(range(index, len(sizes)))
        live += size
    return set()


def optimal_cold(sizes, limit, indexed):
    """Minimum spill bytes for a fixed format assignment and read contract."""
    states = {0: 0}
    for index in reversed(range(len(sizes))):
        size = sizes[index]
        new = {}
        for live, mask in states.items():
            if live + size <= limit:
                new.setdefault(live + size, mask)
            if indexed or live + size <= limit:
                new.setdefault(live, mask | (1 << index))
        states = new
    mask = states[max(states)]
    return {index for index in range(len(sizes)) if (mask >> index) & 1}


def occupancy(heads, cold, indexed, cap, projected):
    live = peak = len(heads) * HEAD_BYTES
    if projected:
        for head in heads:
            # Even a rejected prefix uses one wide pair.
            peak = max(peak, live + WIDE_PAIR + (head if head < HEAD_BYTES else 0))
            live += head - HEAD_BYTES
    live -= sum(heads[index] for index in cold)
    for index in range(len(heads)):
        peak = max(peak, live + TAIL_BYTES)
        if index not in cold:
            live += TAIL_BYTES
    collected = live
    order = sorted(range(len(heads)), key=cold.__contains__) if indexed else range(len(heads))
    read_peak = live
    for index in order:
        size = heads[index] + TAIL_BYTES
        read_peak = max(read_peak, live + SCRATCH + (size if index in cold else 0))
        if index not in cold:
            live -= size
    assert live == 0
    assert max(read_peak, peak) <= cap
    return collected, peak, read_peak


def cost(heads, cold, projected, profile):
    issue, lanes, local_rate, backing_rate = profile
    resources = Counter()
    for index, head in enumerate(heads):
        full = head + TAIL_BYTES
        compact = head < HEAD_BYTES
        resources["matrix"] += (1 if compact else 3) * issue
        resources["vector"] += ticks(HEAD + TAIL_BYTES // 2 if not compact else TAIL_BYTES // 2 + 128, lanes)
        resources["local"] += ticks(HEAD_BYTES, local_rate) + ticks(TAIL_BYTES, local_rate)
        resources["local"] += ticks(full, local_rate) + 2 * ticks(HEAD_BYTES + TAIL_BYTES, local_rate)
        resources["local"] += 2 * ticks(RETURN, local_rate)
        resources["sink"] += ticks(RETURN, 128)
        if projected:
            resources["matrix"] += 4 * issue
            resources["vector"] += ticks(HEAD, lanes) + ticks(128 + len(COMPONENTS) * 5 * 128, lanes)
            resources["local"] += 2 * ticks(HEAD_BYTES, local_rate) + 2 * ticks(WIDE_PAIR, local_rate)
            if compact:
                resources["local"] += ticks(head, local_rate)
                resources["vector"] += ticks(128, lanes)
        if index in cold:
            resources["local"] += 2 * (ticks(head, local_rate) + ticks(TAIL_BYTES, local_rate))
            resources["backing"] += 2 * (ticks(head, backing_rate) + ticks(TAIL_BYTES, backing_rate))
    return dict(serial=sum(resources.values()), floor=max(resources.values()), resources=resources)


def ticks(amount, rate):
    return (amount + rate - 1) // rate


def controls():
    sizes = [4, 3, 5]
    assert canonical_prefix(sizes, 5) == {1, 2}
    assert optimal_cold(sizes, 5, False) == {1, 2}
    assert optimal_cold(sizes, 5, True) == {0, 1}
    sizes = [2, 2, 3]
    assert optimal_cold(sizes, 4, False) == {2}
    assert optimal_cold(sizes, 4, True) == {2}
    assert occupancy([HEAD_BYTES], set(), False, 2048, False) == (768, 768, 2048)

    for sizes in product(range(1, 4), repeat=4):
        for limit in range(max(sizes), sum(sizes) + 1):
            for indexed in (False, True):
                selected = optimal_cold(sizes, limit, indexed)
                expected = sum(sizes)
                for mask in range(1 << len(sizes)):
                    cold = {index for index in range(len(sizes)) if (mask >> index) & 1}
                    order = sorted(range(len(sizes)), key=cold.__contains__) if indexed else range(len(sizes))
                    live = sum(size for index, size in enumerate(sizes) if index not in cold)
                    peak = live
                    for index in order:
                        if index in cold:
                            peak = max(peak, live + sizes[index])
                        else:
                            live -= sizes[index]
                    if peak <= limit:
                        expected = min(expected, sum(sizes[index] for index in cold))
                assert sum(sizes[index] for index in selected) == expected


def routes(heads, cap):
    limit = cap - SCRATCH
    sizes = [head + TAIL_BYTES for head in heads]
    raw = [HEAD_BYTES] * len(heads)
    return {
        "fixed-bf16": (raw, optimal_cold([HEAD_BYTES + TAIL_BYTES] * len(heads), limit, False), False, False),
        "causal-prefix": (heads, canonical_prefix(sizes, limit), False, True),
        "software-canonical": (heads, optimal_cold(sizes, limit, False), False, True),
        "software-indexed": (heads, optimal_cold(sizes, limit, True), True, True),
    }


def study():
    controls()
    rows = []
    summary = {}
    for block in range(3):
        selections, hashes, _ = choices(block)
        heads = [size for size, _ in selections["project-prefix"]]
        for cap in CAPS:
            cases = {}
            for name, (payload, cold, indexed, projected) in routes(heads, cap).items():
                collected, first, read = occupancy(payload, cold, indexed, cap, projected)
                charges = {"/".join(map(str, profile)): cost(payload, cold, projected, profile) for profile in PROFILES}
                cases[name] = dict(
                    cold=sorted(cold), roundtrip=2 * sum(payload[index] + TAIL_BYTES for index in cold),
                    first_peak=first, read_peak=read, at_barrier=collected, service=charges,
                )
            assert cases["software-indexed"]["roundtrip"] <= cases["software-canonical"]["roundtrip"]
            assert cases["software-canonical"]["roundtrip"] <= cases["causal-prefix"]["roundtrip"]
            rows.append(dict(block=block, cap=cap, hashes=hashes, prefix_sizes=heads, cases=cases))
        print("BLOCK", block, len(heads), sum(head < HEAD_BYTES for head in heads), flush=True)
    for cap, name in product(CAPS, rows[0]["cases"]):
        cases = [row["cases"][name] for row in rows if row["cap"] == cap]
        summary[f"{cap}/{name}"] = dict(
            traffic=sum(case["roundtrip"] for case in cases),
            max_peak=max(max(case["first_peak"], case["read_peak"]) for case in cases),
            service={
                key: [sum(case["service"][key][metric] for case in cases) for metric in ("serial", "floor")]
                for key in cases[0]["service"]
            },
        )
    return dict(rows=rows, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outcomes = study()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(outcomes, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))
    print("TOTALS", json.dumps(outcomes["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
