"""Transfer the frozen hint and equal-arena controls to disjoint cohorts."""

import argparse
import gzip
from hashlib import sha256
import importlib.util
import json
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

PARENT = Path(__file__).resolve().parents[1] / "2026-12-18-shared-activation-hint-release"
OFFSETS = (0, 3, 11, 26, 51, 78, 106, 131, 160)
SIZE = 48
ROW_COUNT = 9216
REVEAL = 10
TOLERANCE = 128


def previous():
    spec = importlib.util.spec_from_file_location("release", PARENT / "replay.py")
    assert spec is not None and spec.loader is not None
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    path = PARENT / "evidence.zip"
    assert sha256(path.read_bytes()).hexdigest() == "24b01b6f3dd98054ee6160dc1e06a316a56a7db74801510379ce284ff177ae56"
    with ZipFile(path) as evidence:
        return release, json.loads(gzip.decompress(evidence.read("report.json.gz")))


def contrast_gradient(values):
    result = []
    for left, right in zip(values[::2], values[1::2], strict=True):
        difference = left - right
        result.extend((difference, -difference))
    return result


def availability(shared, model, rollout, errors, project):
    gradients = [project(row[1]) for row in rollout]
    reference = shared.group_gram(
        [[(1, x, g)] for (x, _), g in zip(rollout, gradients, strict=True)], model.dot)
    residual = shared.group_gram(
        [[(1, e, g)] for e, g in zip(errors, gradients, strict=True)], model.dot)
    scales = [shared.quadratic(reference, support) for support in shared.SUPPORTS]
    assert min(scales) > 0
    maps = {}
    for count in range(shared.GROUPS + 1):
        for selected in combinations(range(shared.GROUPS), count):
            code = sum(1 << i for i in selected)
            query_errors = (
                shared.quadratic(residual, tuple(i for i in support if i not in selected))
                for support in shared.SUPPORTS
            )
            maps[code] = sum(
                1 << i for i, (error, scale) in enumerate(zip(query_errors, scales, strict=True))
                if error * TOLERANCE**2 <= scale
            )
    return maps


def optimum(release, available, raw, compact, cap, target, marker):
    options = list(available.items())
    fixed = release.strongest_fixed(options, target, raw, compact, cap, False)
    pairs = release.routes([(placement, mask) for placement, mask in options
                            if placement.bit_count() <= release.LIMIT], target, marker)
    def best_pair(candidates, ceiling=None):
        best = None
        for first, second in candidates:
            branches = [release.branch(code, first | second, REVEAL, raw, compact, False)
                        for code in (first, second)]
            objective = (max(b["peak"] for b in branches), max(b["serial"] for b in branches))
            if ceiling is not None and objective[0] >= ceiling:
                continue
            if best is None or objective < (best["peak"], best["serial"]):
                best = dict(peak=objective[0], serial=objective[1], masks=(first, second))
        return best

    limited = best_pair(pairs)
    ceiling = min(cap + 1, fixed["minimum"]["peak"])
    # The union only adds retained groups before the bit. An individual
    # branch above the ceiling cannot belong to a smaller peak pair.
    eligible = [(placement, mask) for placement, mask in options if mask and
                release.branch(placement, placement, REVEAL, raw, compact, False)["peak"] < ceiling]
    equal_arena = best_pair(release.routes(eligible, target, marker), ceiling)
    return dict(fixed=fixed["minimum"], hint=limited, pairs=len(pairs), equal_arena_advantage=equal_arena)


def controls(model, shared):
    assert contrast_gradient([4, 1, 2, 8]) == [3, -3, -6, 6]
    for width in (2, 4):
        assert contrast_gradient([8] * width) == [0] * width
    fixture = [[(1, (i,), (2,))] for i in range(1, 5)]
    assert shared.group_gram(fixture, model.dot) == [[400]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    release, frozen = previous()
    shared, capture = release.previous()
    model = shared.load()
    controls(model, shared)
    which = [(offset + i * (ROW_COUNT - 1) // (SIZE - 1)) % ROW_COUNT
             for offset in OFFSETS for i in range(SIZE)]
    assert len(set(which)) == len(which)
    matrix, source, bias, _, metadata = model.captured(
        json.loads(model.PROTOCOL.read_text()), selected_rows=which)
    original_hint = frozen["variants"]["frozen/concrete/streamed"]["series"][REVEAL]["minimum"]
    original_fixed = frozen["fixed"]["frozen/streamed"]["minimum"]
    mask_true, mask_false = original_hint["masks"]
    shape = capture["widths"]["8"]
    raw, compact, cap = shape["raw_bytes"], shape["compact_bytes"], frozen["arena"]
    target = (1 << len(shared.SUPPORTS)) - 1
    marker = sum(1 << i for i, support in enumerate(shared.SUPPORTS) if 0 in support)
    cohorts = {}
    for i, offset in enumerate(OFFSETS):
        rows = source[i * SIZE:(i + 1) * SIZE]
        outputs = [[model.dot(w, row) + b for w, b in zip(matrix, bias, strict=True)] for row in rows]
        errors = [model.encoded(row, 8) for row in rows]
        result = {}
        for label, projection in (("original", lambda row: row), ("contrast", contrast_gradient)):
            maps = availability(shared, model, list(zip(rows, outputs, strict=True)), errors, projection)
            result[label] = maps
        cohorts[offset] = result

    summary = {}
    metrics = {}
    for label in ("original", "contrast"):
        tests = []
        common = dict.fromkeys(cohorts[0][label], target)
        for offset, result in cohorts.items():
            maps = result[label]
            item = optimum(release, maps, raw, compact, cap, target, marker)
            tests.append(dict(offset=offset, hint_pass=((maps[mask_true] & marker)
                                                        | (maps[mask_false] & (target ^ marker))).bit_count(),
                              fixed_pass=maps[original_fixed["mask"]].bit_count(), **item))
            if offset:
                common = {mask: safe & maps[mask] for mask, safe in common.items()}
        if label == "original":
            assert tests[0]["hint_pass"] == tests[0]["fixed_pass"] == len(shared.SUPPORTS)
            assert tests[0]["fixed"]["peak"] == original_fixed["peak"]
            assert tests[0]["hint"]["peak"] == original_hint["worst_peak"]
        joint = optimum(release, common, raw, compact, cap, target, marker)
        metrics[label] = dict(tests=tests, common=joint)
        held = tests[1:]
        n = len(shared.SUPPORTS)
        summary[label] = dict(
            frozen_hint_queries=sum(row["hint_pass"] for row in held),
            frozen_fixed_queries=sum(row["fixed_pass"] for row in held),
            frozen_hint_cohorts=sum(row["hint_pass"] == n for row in held),
            frozen_fixed_cohorts=sum(row["fixed_pass"] == n for row in held),
            oracle_advantage=sum(row["hint"] is not None and row["hint"]["peak"] < row["fixed"]["peak"]
                                 for row in held),
            oracle_hint_at_49344=sum(row["hint"] is not None and row["hint"]["peak"] <= 49344 for row in held),
            oracle_fixed_at_49344=sum(row["fixed"]["peak"] <= 49344 for row in held),
            equal_arena_advantage=sum(row["equal_arena_advantage"] is not None for row in held),
            common=joint,
        )

    combined = dict.fromkeys(cohorts[0]["original"], target)
    for offset in OFFSETS[1:]:
        for maps in cohorts[offset].values():
            combined = {mask: safe & maps[mask] for mask, safe in combined.items()}
    summary["common_both_losses"] = optimum(release, combined, raw, compact, cap, target, marker)

    print("TRANSFER", json.dumps(summary, sort_keys=True), flush=True)
    print("COHORTS", json.dumps(metrics, sort_keys=True), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(metadata=metadata, offsets=OFFSETS, summary=summary, metrics=metrics)
    data = json.dumps(report, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
