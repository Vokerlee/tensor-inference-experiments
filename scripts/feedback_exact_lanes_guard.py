"""Check whether a local error bound can certify the mixed feedback records."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from feedback_exact_lanes import CUTS, GRN, record
from grn_fc2_feedback_precision import (
    BLOCKS, K, N, POSITIONS, U16, absolute_bounds, bound_after_cast, carry_bound, dot_segment, gamma, load, operands,
    outward, relative, restore_units, round_bf16,
)


def upward32(value):
    narrowed = np.float32(value)
    if narrowed < value:
        narrowed = np.nextafter(narrowed, np.float32(np.inf))
    assert np.isfinite(narrowed) and narrowed >= value
    return float(narrowed)


def propagate(radius, state, abs_tail, terms):
    if not radius:
        return 0.0
    both_paths = outward(2 * (abs(state.astype(np.float64)) + abs_tail) + radius)
    return float(outward(radius + gamma(terms) * np.linalg.norm(both_paths)))


def finite_bound(state, bias, tail, remaining, radius):
    if not radius:
        return 0.0
    initial = state.astype(np.float64)
    arith = gamma(remaining + 1)
    original_high = outward(abs(initial) + tail + abs(bias) + radius)
    narrow_high = outward(abs(initial) + tail + abs(bias))
    low = np.maximum(0, abs(initial + bias) - tail - radius - outward(arith * original_high))
    base = np.linalg.norm(np.maximum(0, low * (1 - U16))) * (1 - 2**-34)
    if not base:
        return float("inf")
    high = outward(np.stack((original_high, narrow_high)) * (1 + arith))
    # Half of the largest BF16 spacing in each magnitude interval.
    # Clamp the exponent at the minimum normal bin for subnormals.
    half = np.ldexp(np.ones_like(high), np.maximum(-125, np.frexp(high)[1]) - 9)
    cast = np.linalg.norm(half.sum(axis=0))
    return float(outward(propagate(radius, initial, tail + abs(bias), remaining + 1) + cast) / base)


def guarded(lhs, weight, bias, bounds, reference, divisor, kind):
    state = np.zeros((1, N), dtype=np.float32)
    previous = 0.0
    start = 0
    admitted = []
    for stop in (*CUTS, K):
        old = state[0].copy()
        state = dot_segment(lhs[None, :], weight, start, stop, state)
        along = outward(bounds[start // 64:stop // 64].sum(axis=0))
        update = carry_bound if kind == "scalar_max" else propagate
        previous = update(previous, old, along, stop - start)
        if stop == K:
            break
        narrow = record(state[0], 8, "recenter")
        delta = abs(narrow.astype(np.float64) - state[0])
        difference = float(delta.max() if kind == "scalar_max" else np.linalg.norm(delta))
        charge = upward32(float(outward(previous + difference))) if previous or difference else 0.0
        tail = outward(bounds[stop // 64:].sum(axis=0))
        if kind == "scalar_max":
            bound = bound_after_cast(narrow, bias, tail, K - stop, charge, True)
        else:
            bound = finite_bound(narrow, bias, tail, K - stop, charge)
        legal = bound <= 1 / divisor
        if legal:
            state[0] = narrow
            previous = charge
        admitted.append(legal)
        start = stop
    output = (state[0].astype(np.float64) + bias).astype(np.float32)
    actual = relative(round_bf16(output), reference)
    assert actual <= 1 / divisor + 2**-30
    return tuple(admitted), actual


def run():
    data = GRN.read_bytes()
    reports = []
    for block in BLOCKS:
        archive = load(block, POSITIONS)
        weights, x, intercept = operands(archive)
        w = restore_units(weights, -149).astype(np.float64)
        lhs = restore_units(x, -149)
        bias = np.ldexp(np.asarray(intercept, dtype=np.float64), -298)
        initial = np.zeros((len(lhs), N), dtype=np.float32)
        reference = round_bf16((dot_segment(lhs, w, 0, K, initial).astype(np.float64) + bias).astype(np.float32))
        bounds = absolute_bounds(lhs, w)
        evidence = {}
        for divisor in (128, 256):
            row = {}
            for mode in ("scalar_max", "scalar_l2"):
                paired = [guarded(x, w, bias, tail, ref, divisor, mode)
                          for x, tail, ref in zip(lhs, bounds, reference, strict=True)]
                row[mode] = dict(
                    first=sum(a[0] for a, _ in paired), second=sum(a[1] for a, _ in paired),
                    both=sum(all(a) for a, _ in paired), held_both=sum(all(a) for a, _ in paired[len(lhs) // 2:]),
                    max_actual=max(value for _, value in paired),
                )
            evidence[divisor] = row
        reports.append(dict(block=block, rows=len(lhs), decisions=evidence))
        print(block, evidence, flush=True)
    return dict(status="complete", controls_sha256=sha256(data).hexdigest(),
                ready_lhs_assumption="grant 64-lane absolute maxima without observation service", results=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
