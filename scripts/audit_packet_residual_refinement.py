"""Check receiver-directed residual issues against equal-issue wide replacements."""

import argparse
from collections import Counter
import gzip
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from audit_address_observer import frozen_layouts, frozen_partition, identity_key
from audit_bucket_receiver import DIVISORS, encoded_inputs
from audit_receiver_partitions import fixtures, positions
from contrast_operand_lowering import quantize
from dyadic_candidate_norm import CandidateNormEnvelope
from dyadic_packet_refinement import RefinementEnvelope
from dyadic_partition_receiver import PartitionReceiver
from dyadic_signed_observer import exact_outputs, prepare, square_norm
from packet_residual_envelope import partition


ROOT = Path(__file__).resolve().parents[1]


def packet_moments(base, layout, spans, before, partitions):
    """Measure separate packet reductions for each representation."""
    states = []
    first = 0
    for (lo, hi), packet in zip(spans, layout.packets, strict=True):
        last = first + len(packet)
        groups = slice(first, last)
        indices = tuple(tuple(index - lo for index in group) for group in packet)
        start = base.starts[first]
        positions = base.starts[groups] - start
        signs = base.signs[start:start + hi - lo]
        order = np.asarray([lane for group in indices for lane in group])
        operand = before[lo:hi]
        replacement = partitions[lo:hi]
        shifted = np.add.reduceat(((replacement - operand)[order] * signs), positions)
        change = square_norm(replacement) - square_norm(operand)
        states.append((groups, shifted, change))
        first = last
    return states


def controls():
    checked = 0
    cross_signs = set()
    sizes = (2, 1, 2)
    spans = positions(sizes)
    layout = frozen_partition([[0, 1], [2], [3], [4]], sizes)
    signs = np.asarray((1, -1, 1, -1, 1))
    for rows in (((2, -1, 1, 0, 1), (0, 2, -1, 1, 2)),
                 ((-1, 2, 0, -2, 2), (3, 0, -1, 1, -1))):
        matrix = np.asarray(rows, dtype=object)
        base = PartitionReceiver.compile(matrix, matrix @ matrix.T, layout, signs, 2)
        envelope = RefinementEnvelope.compile(base)
        for numbers in product((-2, 0, 1), repeat=5):
            before = np.asarray(numbers, dtype=object)
            after = before // 2
            energy = square_norm(before)
            sums = base.sums(before)
            projection, value = envelope.state(sums, energy)
            actions = [envelope.update(*state) for state in packet_moments(base, layout, spans, before, after)]
            for left, right in combinations(actions, 2):
                cross_signs.add(np.sign(left.change(projection + right.column) - left.change(projection)))
            for mask in product((False, True), repeat=len(sizes)):
                mixed = before.copy()
                held = projection
                score = value
                for selected, (lo, hi), action in zip(mask, spans, actions, strict=True):
                    if selected:
                        score += action.change(held)
                        held = held + action.column
                        mixed[lo:hi] = after[lo:hi]
                energetic = square_norm(mixed)
                summed, tail = base.observe(mixed, energetic)
                exact_state = envelope.state(summed, energetic)
                assert np.array_equal(held, exact_state[0])
                assert score == exact_state[1]
                upper, scale = base.bounds(summed, tail)["packed16"]
                assert envelope.bound(score) == (upper, scale)
                assert square_norm((matrix @ mixed) << 2) * scale <= upper
                checked += 1
    assert cross_signs == {-1, 0, 1}
    return checked


def enumerate_choices(packets):
    return [options for count in range(packets + 1) for options in combinations(range(packets), count)]


def route_path(actions, corrections, projection, value, initial, target, envelope, reference_norm,
               order, maximum):
    """Expose one common nested schedule without looking at the validation target."""
    rows = []
    chosen = []
    remaining = set(range(len(actions)))
    candidate = initial
    signal = square_norm(target)
    lower2, norm_den = reference_norm
    while True:
        upper, den = envelope.bound(value)
        error = square_norm(candidate - target)
        assert error * den <= upper
        observed = square_norm(candidate)
        rows.append(dict(error=error, chosen=tuple(chosen),
                         pre=[divisor for divisor in DIVISORS if divisor**2 * upper * norm_den <= lower2 * den],
                         post=[divisor for divisor in DIVISORS if (divisor + 1)**2 * upper <= observed * den],
                         actual=[divisor for divisor in DIVISORS if divisor**2 * error <= signal]))
        if len(chosen) == maximum:
            return rows
        if order == "certificate":
            packet = min(remaining, key=lambda index: (actions[index].change(projection), index))
        else:
            packet = next(index for index in order if index in remaining)
        chosen.append(packet)
        remaining.remove(packet)
        action = actions[packet]
        value += action.change(projection)
        projection = projection + action.column
        candidate = candidate + corrections[packet]


def subset_optima(actions, gains, value, projection, initial_error, signal, envelope, reference_norm):
    """Separate the limits of the certificate from errors of greedy selection."""
    answers = {mode: {} for mode in ("pre", "actual")}
    low2, norm_den = reference_norm
    for chosen in enumerate_choices(len(actions)):
        held = projection
        score = value
        error = initial_error
        for index in chosen:
            action = actions[index]
            score += action.change(held)
            held = held + action.column
            error = error + gains[index]
        upper, den = envelope.bound(score)
        error2 = square_norm(error)
        assert error2 * den <= upper
        for divisor in DIVISORS:
            if divisor**2 * upper * norm_den <= low2 * den:
                answers["pre"].setdefault(divisor, chosen)
            if divisor**2 * error2 <= signal:
                answers["actual"].setdefault(divisor, chosen)
    return answers


def corrections_for(matrix, ref, spans, exponent, replacement):
    gains = []
    for lo, hi in spans:
        rows = [tuple(row[lo:hi]) for row in ref - replacement]
        values = exact_outputs(matrix[:, lo:hi], rows) << exponent
        gains.append(values)
    return gains


def assess(case, frozen, counts):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    matrix, exponent, gram = prepare(weights, allow_wide=weights.shape[0] <= 4)
    bias = np.asarray(case.exact_bias or (0,)*matrix.shape[0], dtype=object)
    signs = np.asarray(frozen["signs"])
    sizes = partition(case.scale_groups, matrix.shape[1], 256)
    spans = positions(sizes)
    layout = frozen_partition(frozen["layouts"]["24"], sizes)
    base = PartitionReceiver.compile(matrix, gram, layout, signs, exponent)
    reference_norm = CandidateNormEnvelope.compile(matrix, bias, base)
    envelope = RefinementEnvelope.compile(base)
    output = []
    for fmt, records in encoded_inputs(case, spans).items():
        raw, encoded, lifts = zip(*records, strict=True)
        wide = np.asarray(raw, dtype=object)
        q = np.asarray(encoded, dtype=object)
        source_error = wide - q
        digits = np.asarray([tuple(value for lo, hi in spans for value in quantize(row[lo:hi], 8))
                             for row in source_error], dtype=object)
        reference = exact_outputs(matrix, raw) << exponent
        candidate = exact_outputs(matrix, encoded) << exponent
        replacements = {"refine": source_error - digits, "wide": np.zeros_like(source_error)}
        corrections = {name: corrections_for(matrix, source_error, spans, exponent, residual)
                       for name, residual in replacements.items()}
        for index, (x, error, lift) in enumerate(zip(wide, source_error, lifts, strict=True)):
            actual = reference[index] + (bias << lift)
            narrowed = candidate[index] + (bias << lift)
            x_sums, x_remaining = base.observe(x, square_norm(x))
            low, high = reference_norm.range(x_sums, x_remaining, lift)
            signal = square_norm(actual)
            assert low**2 <= signal * base.common**2 <= high**2
            norm = (low**2, base.common**2)
            energy = square_norm(error)
            sums, tail = base.observe(error, energy)
            projection, value = envelope.state(sums, energy)
            assert envelope.bound(value) == base.bounds(sums, tail)["packed16"]
            plans = {}
            for name, residuals in replacements.items():
                updates = packet_moments(base, layout, spans, error, residuals[index])
                actions = [envelope.update(*state) for state in updates]
                gains = [packet[index] for packet in corrections[name]]
                costs = [1] * len(sizes) if name == "refine" else [(size - 1) // 128 for size in sizes]
                energy_order = sorted(range(len(sizes)), key=lambda packet: (updates[packet][2], packet))
                paths = {
                    order: route_path(actions, gains, projection, value, narrowed, actual, envelope, norm,
                                      selector, len(sizes))
                    for order, selector in (("greedy", "certificate"), ("energy", energy_order))
                }
                if name == "wide":
                    assert paths["greedy"][-1]["error"] == 0
                assert paths["greedy"][-1]["error"] == paths["energy"][-1]["error"]
                optimum = (subset_optima(actions, gains, value, projection, narrowed-actual, signal, envelope, norm)
                           if len(sizes) <= 5 else None)
                plans[name] = dict(paths=paths, subset=optimum, extra_issues=costs)
                counts["validations"] += sum(map(len, paths.values()))
            output.append(dict(format=fmt, row=index, signal=signal, signal_lower2=low**2,
                               norm_den=norm[1], plans=plans))
    return dict(domain=case.domain, identity=case.identity, route=case.route, receiver=case.receiver,
                K128=case.K128, K256=case.K256, packet_sizes=sizes,
                packet_issues_128=sum((size + 127) // 128 for size in sizes), rows=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    tested = controls()
    frozen = frozen_layouts()
    counts = Counter()
    cases = []
    for case in fixtures():
        cases.append(assess(case, frozen[identity_key(case)], counts))
        if len(cases) % 25 == 0:
            print(f"{len(cases)} geometries checked", flush=True)
    assert len(cases) == len(frozen) == 199
    report = dict(controls=tested, cases=cases, counts=counts, numpy=np.__version__)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(
        gzip.compress(json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    )
    print(f"{tested} exact controls and {len(cases)} geometry fixtures", flush=True)


if __name__ == "__main__":
    main()
