"""Replay exact certificates for ReLU and disjoint ReLU-contrast receivers."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from dyadic_signed_observer import constrained_radius_squared, exact_outputs, plan, prepare, square_norm
from learned_rank_geometry_inputs import gemm, sana, wan
from observed_receiver_box import Box, difference, joint_risk, relu_box
from piecewise_receiver_observer import (
    GAIN_SQUARED, ReceiverPlan, admissible, compact_guard, gain_range, guard_terms, sum_of_roots_fits, transport,
)


ROOT = Path(__file__).resolve().parents[1]
RANKS = (0, 4, 16)
DIVISORS = (16, 32, 64)
RATES = (512, 2048)
FORMATS = (8, 4)
GUARD_BITS = (8, 12, 16, 24)
SPATIAL_PAIRS = ((0, 1), (2, 3))


def controls():
    # Check every integer ReLU secant on small input intervals.
    checked = 0
    for center, radius in product(range(-20, 21), range(17)):
        low, high = gain_range(center, radius)
        for offset in range(-radius, radius + 1):
            if not offset:
                continue
            actual = 4 * (max(0, center + offset) - max(0, center)) * (1 if offset > 0 else -1)
            assert low * abs(offset) <= actual <= high * abs(offset)
            checked += 1
    for first, second, target in product(range(20), repeat=3):
        assert sum_of_roots_fits(first**2, second**2, target**2) == (first + second <= target)
        checked += 1
    for first, second, target in product(range(16), repeat=3):
        truth = sum_of_roots_fits(first, second, target)
        for bits in (2, 3, 4, 5):
            decision = compact_guard(first, second, target, bits)
            assert truth or not decision
            checked += 1
    # The source vectors are enumerated independently of the Gram bound.
    for rows in (((10, 0), (0, 1)), ((2, -1), (2, -1)), ((2, 1), (-1, 3))):
        matrix = np.asarray(rows, dtype=object)
        gram = matrix @ matrix.T
        for pairs in ((), ((0, 1),)):
            receiver = ReceiverPlan.prepare(gram, pairs)
            for center in product(range(-8, 9), repeat=2):
                for tail in (1, 2, 5):
                    _, modes, candidate, _, _ = transport(receiver, center, (0, 0), tail, 1)
                    for a, b in product(range(-2, 3), repeat=2):
                        if a*a + b*b > tail:
                            continue
                        error = matrix @ (a, b)
                        actual = receiver.readout((center[0] + error[0], center[1] + error[1]))
                        residual = square_norm(x-y for x, y in zip(actual, candidate, strict=True))
                        assert GAIN_SQUARED * residual <= min(modes.values())
                        checked += 1
    receiver = ReceiverPlan.prepare(np.diag(np.asarray([100, 1], dtype=object)))
    known, modes, output, _, _ = transport(receiver, (-8, 18), (0, 0), 1, 1)
    assert not admissible(known, modes["active_mask"], square_norm(output), 2)
    assert admissible(known, modes["dyadic_secants"], square_norm(output), 2)
    receiver = ReceiverPlan.prepare(np.asarray([[4, 4], [4, 4]], dtype=object), ((0, 1),))
    _, modes, _, _, _ = transport(receiver, (3, 3), (0, 0), 1, 1)
    assert modes["dyadic_secants"] == 0 < modes["active_mask"]
    return checked + 2


def fixtures():
    for case in gemm():
        if case.receiver == "relu":
            yield case, (("relu", ()),)
    for case in wan():
        yield case, (("contrast-relu", ()),)
    for case in sana():
        if case.receiver == "relu":
            yield case, (("relu", ()), ("relu-horizontal", SPATIAL_PAIRS))


def window_ticks(high, low, source, post, rate, accepted):
    pre = -(-source // rate)
    check = -(-post // rate)
    return pre + low + check + (0 if accepted else high)


def service_budget(inputs, outputs, rank, is_pair, mode):
    """Scalar-slot sensitivity model; every modeled primitive occupies one slot."""
    receivers = outputs // 2 if is_pair else outputs
    # Source differences, residual squares and reduction; add signed
    # accumulators and the remaining-energy subtraction for ranked probes.
    source = 3 * inputs + (inputs + 3 * rank if rank else 0)
    # Two norm reductions and one wide guard, including the static lift.
    post = 4 * receivers + 6 + (2 * rank * outputs + outputs if rank else 0)
    if mode.startswith("box"):
        post += 6 * outputs + 6 * receivers
    if mode in ("active_mask", "dyadic_secants", "box_or_secants") or mode.startswith("secants"):
        post += (6 if mode == "active_mask" else 10) * outputs
        # A paired trace compares four corners with integer shifts/adds.
        post += (20 if is_pair else 4) * receivers
        if mode.startswith("secants"):
            post += 10
    return source, post


def certify(receiver, observed, reference, lift, tail, scale, divisor_values):
    known, modes, finite, centers, radii = transport(receiver, observed, lift, tail, scale)
    ideal = receiver.readout(reference)
    center_image = receiver.readout(centers)
    hidden = square_norm(a - b for a, b in zip(ideal, center_image, strict=True)) * GAIN_SQUARED
    assert hidden <= min(modes.values())
    boxes = tuple(relu_box(Box(c - r, c + r)) for c, r in zip(centers, radii, strict=True))
    if receiver.pairs:
        boxes = tuple(difference(boxes[i], boxes[j]) for i, j, _ in receiver.pairs)
    assert all(region.contains(value) for region, value in zip(boxes, ideal, strict=True))
    error, signal = square_norm(a - b for a, b in zip(finite, ideal, strict=True)), square_norm(ideal)
    output_energy = square_norm(finite)
    lift_norm = square_norm(lift) * GAIN_SQUARED * (2 if receiver.pairs else 1)
    assert modes["dyadic_secants"] <= modes["active_mask"] <= modes["centered_global"]
    decisions = {}
    guard_widths = {}
    for divisor in divisor_values:
        actual = error * divisor**2 <= signal
        accepted = {mode: admissible(known, upper, output_energy, divisor) for mode, upper in modes.items()}
        accepted["unshifted_global"] = admissible(lift_norm, modes["centered_global"], output_energy, divisor)
        accepted["box"] = joint_risk(finite, boxes, divisor) <= 0
        accepted["box_or_secants"] = accepted["box"] or accepted["dyadic_secants"]
        terms = guard_terms(known, modes["dyadic_secants"], output_energy, divisor)
        guard_widths[divisor] = max(terms).bit_length()
        for bits in GUARD_BITS:
            compact = compact_guard(*terms, bits)
            assert not compact or accepted["dyadic_secants"]
            accepted[f"secants{bits}"] = compact
        assert actual or not any(accepted.values())
        decisions[divisor] = accepted | {"actual": actual}
    return dict(error=error, reference_energy=signal, shift_energy=known, true_hidden=hidden,
                cap=modes, decisions=decisions, guard_widths=guard_widths)


def study_case(case, readouts, aggregate):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    compiled = prepare(weights, allow_wide=weights.shape[0] <= 4)
    if compiled is None:
        return dict(domain=case.domain, identity=case.identity, route=case.route, unavailable=len(case.inputs))
    matrix, exponent, gram = compiled
    signs = np.where(matrix[np.argmax(gram.diagonal())] >= 0, 1, -1)
    scale = 1 << exponent
    bias = np.asarray(case.exact_bias or (0,) * matrix.shape[0], dtype=object)
    exact = exact_outputs(matrix, case.inputs) * scale + bias
    rows = []
    for rank in RANKS:
        if rank:
            starts, denominator, factors, projections, ceiling, complement = plan(matrix, gram, rank, signs)
        else:
            denominator, ceiling, complement = 1, None, gram
        receivers = [(name, ReceiverPlan.prepare(complement, pairs, ceiling)) for name, pairs in readouts]
        for bits in FORMATS:
            compact = case.encode(bits)
            finite = (exact_outputs(matrix, compact) * scale + bias) * denominator
            delta = np.asarray(compact, dtype=object) - np.asarray(case.inputs, dtype=object)
            if rank:
                sums, tails = constrained_radius_squared(delta, signs, starts, denominator, factors)
                lifts = ((sums * factors) @ projections.T) * scale
            else:
                tails = tuple(square_norm(row) for row in delta)
                lifts = np.zeros_like(finite, dtype=object)
            for name, receiver in receivers:
                for index, (y, r, lift, tail) in enumerate(zip(finite, exact * denominator, lifts, tails, strict=True)):
                    result = certify(receiver, y, r, lift, int(tail), scale, DIVISORS)
                    rows.append(dict(receiver=name, rank=rank, bits=bits, row=index, **result))
                    for divisor, decisions in result["decisions"].items():
                        prefix = f"{case.domain}/{case.route}/{name}/{rank}/{bits}/{divisor}"
                        aggregate[f"{prefix}/cases"] += 1
                        for mode, accepted in decisions.items():
                            aggregate[f"{prefix}/{mode}"] += int(accepted)
                            if mode != "actual" and case.domain != "sana":
                                cost = service_budget(matrix.shape[1], matrix.shape[0], rank, bool(receiver.pairs), mode)
                                for rate in RATES:
                                    ticks = window_ticks(case.K128, case.K256, *cost, rate, accepted)
                                    aggregate[f"{prefix}/{mode}/{rate}/ticks"] += ticks
                        if case.domain != "sana":
                            aggregate[f"{prefix}/wide_ticks"] += case.K128
    return dict(domain=case.domain, identity=case.identity, route=case.route,
                coordinates=matrix.shape[1], lanes=matrix.shape[0], rows=rows,
                wide_static_gram=matrix.dtype == object)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    checked = controls()
    counters = Counter()
    cases = [study_case(case, readouts, counters) for case, readouts in fixtures()]
    spatial = {(tuple(case["identity"]), case["route"]) for case in cases if case["domain"] == "sana"}
    assert len(spatial) == 96
    assert all((key, "im2col") in spatial and (key, "winograd") in spatial
               for key, _ in spatial)
    assert all("rows" in case for case in cases), "Each archived case needs an exact Gram representation"
    document = dict(controls=checked, cases=cases, counters=counters, numpy=np.__version__)
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(document, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"{checked} independent controls and {len(cases)} learned cases", flush=True)


if __name__ == "__main__":
    main()
