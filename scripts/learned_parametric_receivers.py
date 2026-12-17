"""Replay a late signed receiver across learned convolution lowerings."""

import argparse
from array import array
import gzip
from itertools import product
import json
from math import isclose
from pathlib import Path

from inverse_state_schedule import evaluate, expression, f32
from ltx_banked_lowering_schedule import load
from ltx_common_mode_gate import NATIVE, forward_offsets, read_files
from ltx_inverse_precision_state import read_operator
from ltx_lowering_receiver_comparison import ARCHIVE, SCHEMES
from ltx_resident_context_replay import PARENT, ROOT, parent
from ltx_sparse_result_frontier import archive_row
from parametric_receiver_admission import (
    bin_deadline, budget_coefficients, common_integer_lattice, controls, covered, minimum_deadlines,
    faster_grid_count, pair_gram, rational_point, tolerance_resolution, value_sign,
)


TRANSPORT = ROOT / "reports/statistics/2026-12-17-ltx-fragment-transport"
DIVISORS = (32, 64, 128, 256, 512)
CAPACITY = 16896


def reconstruct(row, region, planes, bias):
    """Use the same spatial-raster FP32 expression as the timing replay."""
    channels, regions = row["outputs"], row["samples"]
    program = expression("spatial")
    result = array("f", [0.0]) * (32 * channels)
    for tile in range(8):
        source = archive_row("spatial-f2", region, regions, tile, 0)
        base = forward_offsets(channels, 0, (tile % 4) * 2 + tile // 4)
        offsets = [channels * (plane * regions * 8 + source) for plane in range(16)]
        for lane, start in enumerate(range(base, base + len(result), 32)):
            values = [planes[offset + lane] for offset in offsets]
            final = evaluate(values, *program)
            positions = (start, start + 1, start + 4, start + 5)
            for position, value in zip(positions, final, strict=True):
                result[position] = f32(value + bias[lane])
    return result


def error_grams(reference, outputs, stride):
    errors = {mode: [actual - origin for actual, origin in zip(values, reference, strict=True)]
              for mode, values in outputs.items()}
    return pair_gram(reference, stride), {mode: pair_gram(e, stride) for mode, e in errors.items()}


def convolution_moments(profiles):
    ledger, _, _ = load()
    inverse, identity = parent(PARENT, "schedule.json.gz")
    precision = {(row["operator"], row["region"]): row for row in inverse["precision"]["records"]}
    encoded = read_files(ARCHIVE)
    native = read_files(NATIVE)
    requested = {(profile["operator"], profile["region"]) for profile in profiles}
    records = {}
    for row in ledger["operators"]:
        operator = row["operator"]
        selected = sorted(region for op, region in requested if operator == op)
        if not selected:
            continue
        planes, bias, ref, direct, _ = read_operator(row, encoded, native)
        width = 32 * row["outputs"]
        for region in selected:
            view = slice(region * width, (region + 1) * width)
            original, im2col, winograd = common_integer_lattice(
                (ref[view], direct[view], reconstruct(row, region, planes, bias)))
            outputs = dict(zip(SCHEMES, (im2col, winograd), strict=True))
            for direction, stride in (("horizontal", 1), ("temporal", 16)):
                reference, errors = error_grams(original, outputs, stride)
                assert covered((tuple(-v for v in reference),), -1, 1, strict=True)
                records[operator, region, direction] = dict(reference=reference, errors=errors)
                if direction == "horizontal":
                    expected = precision[operator, region]
                    for mode, key in zip(SCHEMES, ("direct", "spatial32"), strict=True):
                        for cut, factors in (("spatial", (1, 0, 1)), ("contrast", (1, -1, 1))):
                            derived = sum(x * f for x, f in zip(errors[mode], factors, strict=True))
                            scale = sum(x * f for x, f in zip(reference, factors, strict=True))
                            archived = expected["errors"][key][cut] / expected["reference"][cut]
                            assert isclose(derived / scale, archived, rel_tol=5e-10, abs_tol=1e-23)
    assert len(records) == 2 * len(requested)
    return records, identity


def deadlines_from_transport(profile, slots, transport):
    options = ("serial",) if transport == "serial" else ("split0", "split4", "split16", "split16-q2")
    times = {}
    for mode in SCHEMES:
        eligible = [row["options"][name]["last"] for row in profile["rows"]
                    if row["mode"] == mode and row["limit"] == slots
                    for name in options if name in row["options"] and row["options"][name]["capacity"] <= CAPACITY]
        if eligible:
            times[mode] = min(eligible)
    return times


def admission(moments, denominator, times):
    budgets = {mode: budget_coefficients(moments["reference"], gram, denominator)
               for mode, gram in moments["errors"].items() if mode in times}
    menu = tuple((times[mode], budget) for mode, budget in budgets.items())
    early, late = minimum_deadlines(menu, -1, 1)
    endpoints = [rational_point(x) for x in (-1, 1)]
    endpoints_only = sorted(times[mode] for mode, budget in budgets.items()
                            if all(value_sign(budget, point) <= 0 for point in endpoints))
    false_endpoint = [mode for mode, budget in budgets.items()
                      if all(value_sign(budget, point) <= 0 for point in endpoints)
                      and not covered((budget,), -1, 1)]
    halves = [minimum_deadlines(menu, low, high)[0] for low, high in ((-1, 0), (0, 1))]
    sign_hint = None if None in halves else max(halves)
    assert sign_hint is None or (late is not None and sign_hint >= late)
    assert early is None or (sign_hint is not None and sign_hint <= early)
    threshold_hint = bin_deadline(menu, 2, -1, 1)
    assert sign_hint is None or (threshold_hint is not None and threshold_hint <= sign_hint)
    assert threshold_hint is None or (late is not None and late <= threshold_hint)
    return dict(early=early, sign_hint=sign_hint, threshold_hint=threshold_hint, late=late, false_endpoint=false_endpoint,
                endpoint_deadline=min(endpoints_only, default=None), faster_grid=faster_grid_count(menu, early))


def convolution():
    source, digest = parent(TRANSPORT, "report.json.gz")
    profiles = source["convolution"]["profiles"]
    moments, inverse = convolution_moments(profiles)
    results = []
    for profile in profiles:
        key = profile["operator"], profile["region"]
        shape = {name: profile[name] for name in
                 ("operator", "region", "shared_ports", "matrix_ticks", "vector_ops")}
        cases = []
        for slots, transport in product((8, "default"), ("serial", "split")):
            times = deadlines_from_transport(profile, slots, transport)
            for direction, denominator in product(("horizontal", "temporal"), DIVISORS):
                record = admission(moments[(*key, direction)], denominator, times)
                cases.append(dict(direction=direction, denominator=denominator, slots=slots,
                                  transport=transport, times=times, **record))
        results.append(dict(**shape, cases=cases))
    assert len(results) == 120
    return dict(transport=digest, inverse=inverse,
                moments=[dict(operator=key[0], region=key[1], direction=key[2], **record, continuous=tolerance_resolution(record["reference"], record["errors"]))
                         for key, record in sorted(moments.items())], profiles=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    from learned_gemm_parametric_receivers import gemm

    report = dict(controls=checks, threshold_checks=controls(extended=True) - checks,
                  convolution=convolution(), gemm=gemm(DIVISORS))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checks} exact controls and {len(report['convolution']['profiles'])} learned profiles.")


if __name__ == "__main__":
    main()
