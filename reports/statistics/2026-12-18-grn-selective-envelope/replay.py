"""Exact selective-mode controls for previous GRN row certificates."""

import argparse
from functools import lru_cache
import gzip
from hashlib import sha256
import importlib.util
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

PARENT = Path(__file__).resolve().parents[1] / "2026-12-18-grn-indexed-refill"
DIGEST = "060e91730321d3672e96b94cb1ce3794d939670081fdfaa8a7098d88c49f7d14"


def inputs():
    spec = importlib.util.spec_from_file_location("grn_placement", PARENT / "replay.py")
    assert spec is not None and spec.loader is not None
    grn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grn)
    path = PARENT / "evidence.zip"
    assert sha256(path.read_bytes()).hexdigest() == DIGEST
    with ZipFile(path) as capsule:
        return grn, json.loads(gzip.decompress(capsule.read("report.json.gz")))["rows"]


def solve(options, limit, allow_cold):
    """Minimize a scalar additive score and reconstruct canonical row choices."""
    states = {0: (0, 0)}
    for index in reversed(range(len(options))):
        updated = {}
        for later, (previous, trail) in states.items():
            for turn, (size, warm_cost, cold_cost) in enumerate(options[index]):
                if later + size > limit:
                    continue
                mask = trail | (turn << (2 * index))
                alternatives = ((later + size, previous + warm_cost, mask),)
                if allow_cold:
                    alternatives += ((later, previous + cold_cost, mask | (2 << (2 * index))),)
                for live, elapsed, candidate in alternatives:
                    if live not in updated or (elapsed, candidate) < updated[live]:
                        updated[live] = elapsed, candidate
        states = updated
        if not states:
            return None
    total, encoded = min(states.values())
    plan = tuple((encoded >> (2 * index)) & 3 for index in range(len(options)))
    assert additive(options, plan) == total
    return total, plan


def additive(options, plan):
    return sum(options[index][step & 1][2 if step & 2 else 1] for index, step in enumerate(plan))


def choices(heads, grn, costs, metric):
    return [
        tuple(
            (size + grn.TAIL_BYTES, costs(size, bool(index), False)[metric],
             costs(size, bool(index), True)[metric])
            for index, size in enumerate((grn.HEAD_BYTES, head) if head < grn.HEAD_BYTES else (grn.HEAD_BYTES,))
        )
        for head in heads
    ]


def plain_stat(heads, prefix, grn):
    return [head if index < prefix else grn.HEAD_BYTES for index, head in enumerate(heads)]


def legal_plan(heads, plan, cap, grn):
    retained = [head if action & 1 else grn.HEAD_BYTES for head, action in zip(heads, plan, strict=True)]
    cold = {index for index, action in enumerate(plan) if action & 2}
    assert all(heads[index] < grn.HEAD_BYTES for index, action in enumerate(plan) if action & 1)
    # This conservative occupancy check reserves a pair also on rows
    # actually skipped. The peak bound is valid for the selective route.
    grn.occupancy(retained, cold, False, cap, bool(any(action & 1 for action in plan)))
    return dict(projected=sum(bool(action & 1) for action in plan),
                spilled=len(cold), traffic=2 * sum(retained[i] + grn.TAIL_BYTES for i in cold))


def controls():
    options = [((4, 0, 10), (2, 4, 11)), ((4, 0, 10), (3, 5, 11))]
    assert solve(options, 7, False) == (4, (1, 0))
    assert solve(options, 5, False) == (9, (1, 1))
    assert solve(options, 4, False) is None
    assert solve(options, 7, True) == (4, (1, 0))
    for limit in range(4, 9):
        for spill in (False, True):
            candidates = []
            for plan in itertools.product(range(4) if spill else range(2), repeat=len(options)):
                live = 0
                for index in reversed(range(len(options))):
                    action = plan[index]
                    size = options[index][action & 1][0]
                    if live + size > limit:
                        break
                    if not action & 2:
                        live += size
                else:
                    candidates.append(additive(options, plan))
            exact = solve(options, limit, spill)
            assert (exact[0] if exact else None) == min(candidates, default=None)


def study():
    controls()
    grn, cohorts = inputs()
    results = []
    for cohort in cohorts:
        heads = cohort["prefix_sizes"]
        cap = cohort["cap"]
        limit = cap - grn.SCRATCH
        largest_savings = sorted((grn.HEAD_BYTES - size for size in heads), reverse=True)
        deficit = max(0, len(heads) * (grn.HEAD_BYTES + grn.TAIL_BYTES) - limit)
        count = next((k for k in range(len(heads) + 1) if sum(largest_savings[:k]) >= deficit), None)
        static = next((k for k in range(len(heads) + 1)
                       if sum(plain_stat(heads, k, grn)) + len(heads) * grn.TAIL_BYTES <= limit), None)
        profiles = {}
        for profile in grn.PROFILES:
            issue, lanes, local_rate, backing_rate = profile
            tag = "/".join(map(str, profile))

            @lru_cache(maxsize=32)
            def costs(head, tried, cold):
                item = grn.cost([head], {0} if cold else set(), tried, profile)
                resources = dict(item["resources"])
                resources["serial"] = item["serial"]
                # Separate mandatory work on either side of the global barrier.
                resources["post_local"] = (
                    grn.ticks(head + grn.TAIL_BYTES, local_rate)
                    + 2 * grn.ticks(grn.HEAD_BYTES + grn.TAIL_BYTES, local_rate)
                    + 2 * grn.ticks(grn.RETURN, local_rate)
                )
                resources["pre_local"] = resources["local"] - resources["post_local"]
                resources["pre_matrix"] = 4 * issue if tried else 0
                resources["post_matrix"] = resources["matrix"] - resources["pre_matrix"]
                resources["pre_vector"] = (
                    grn.ticks(grn.HEAD, lanes)
                    + grn.ticks(128 + len(grn.COMPONENTS) * 5 * 128, lanes)
                    if tried else 0
                )
                resources["post_vector"] = resources["vector"] - resources["pre_vector"]
                return resources

            raw = cohort["cases"]["fixed-bf16"]["service"][tag]["serial"]
            options = choices(heads, grn, costs, "serial")
            free = solve(options, limit, True)
            assert free is not None and free[0] <= raw
            free_stat = legal_plan(heads, free[1], cap, grn)
            zero = solve(options, limit, False) if count is not None else None
            static_serial = None
            if static is not None:
                static_serial = sum(costs(head, index < static, False)["serial"]
                                    for index, head in enumerate(plain_stat(heads, static, grn)))
            floors = None
            if zero is not None:
                zero_stat = legal_plan(heads, zero[1], cap, grn)
                assert zero_stat["projected"] >= count and zero_stat["spilled"] == 0
                assert zero[0] <= static_serial
                floors = {}
                for metric in ("pre_local", "pre_matrix", "pre_vector", "post_local",
                               "post_matrix", "post_vector", "sink", "matrix", "vector", "local"):
                    floor = solve(choices(heads, grn, costs, metric), limit, False)
                    assert floor is not None and floor[0] <= zero[0]
                    floors[metric] = floor[0]
                phased = max(floors[f"pre_{resource}"] for resource in ("local", "matrix", "vector"))
                phased += max(floors[key] for key in ("post_local", "post_matrix", "post_vector", "sink"))
                floor = max(phased, *(floors[resource] for resource in ("matrix", "vector", "local")))
                assert floor <= zero[0]
                zero_result = dict(serial=zero[0], floor=floor, separate_floors=floors,
                                   plan=zero[1], **zero_stat)
            else:
                zero_result = None
            profiles[tag] = dict(raw_serial=raw, oracle_serial=free[0], oracle_plan=free[1],
                                 oracle=free_stat, zero=zero_result, static_zero_serial=static_serial)
        record = dict(block=cohort["block"], cap=cap, deficit=deficit, min_attempts=count,
                      static_attempts=static, profiles=profiles)
        results.append(record)
        print("COHORT", json.dumps(record, separators=(",", ":"), sort_keys=True), flush=True)
    return dict(cohorts=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outcomes = study()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(outcomes, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
