"""Compare packet-only receiver bounds with counterexamples at the same information."""

import argparse
from collections import Counter
import gzip
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from dyadic_packet_ceiling import PacketCeiling, minimum_bound, round_energy_up, spectral_ceiling
from dyadic_signed_observer import exact_outputs, prepare, square_norm
from dyadic_signed_packet_ceiling import SignedPacketCeiling
from learned_rank_geometry_inputs import gemm, sana, wan
from contrast_operand_lowering import quantize
from packet_cell_witness import reorder_packet
from packet_residual_envelope import packet_gram, partition, query, shift_profiles, source_witness


ROOT = Path(__file__).resolve().parents[1]
PACKETS = (256, 64, 32)
FORMATS = (8, 4)
DIVISORS = (16, 32, 64, 128)
RATES = (512, 2048)


def controls():
    tests = 0
    for columns in (((1, 0), (0, 3), (2, -2)),
                    ((2, 2), (-2, -2), (1, -3)),
                    ((0, 0), (2, 0), (0, 4))):
        matrix = np.asarray(columns, dtype=object).T
        gram = packet_gram(matrix, (1, 2))
        certs = [PacketCeiling.compile(gram, weights, 0) for weights in ((0, 0), (-1, 0), (0, -2))]
        signed = [SignedPacketCeiling.compile(matrix, gram, (1, 2), weights, 0)
                  for weights in ((0, 0), (-1, 0), (0, -2))]
        signed.extend(SignedPacketCeiling.compile(matrix, gram, (1, 2), (0, -2), 0, stability)
                      for stability in ((3, 4), (15, 16)))
        for values in product(range(-4, 5), repeat=3):
            errors = np.asarray(values, dtype=object)
            energies = (values[0]**2, values[1]**2 + values[2]**2)
            exact = square_norm(matrix @ errors)
            for certificate in certs:
                hi, scale = certificate.bound(energies)
                assert exact * scale <= hi
                tests += 1
            for certificate in signed:
                for hi, scale in certificate.bounds(energies, errors).values():
                    assert exact * scale <= hi
                    tests += 1
    for value, bits in product(range(513), (2, 3, 5, 8)):
        upper = round_energy_up(value, bits)
        assert value <= upper and (not value or upper <= value * (1 + 2.0**(1-bits)))
        tests += 1
    matrix = np.asarray(((1., -.5, -.5), (0., np.sqrt(3)/2, -np.sqrt(3)/2)))
    grams = packet_gram(matrix, (1, 1, 1))
    solution = query(grams, np.ones(3))
    true = max(square_norm(np.rint((matrix @ signs) * 2**30)) / 2**60
               for signs in product((-1, 1), repeat=3))
    assert abs(true - 4.) < 1e-8 and np.isclose(solution["upper"], 4.5)
    witness = source_witness(matrix, (1, 1, 1), np.ones(3), solution["direction"])
    assert np.allclose(np.square(witness), 1.) and np.linalg.norm(matrix @ witness)**2 <= true + 1e-8
    assert spectral_ceiling(np.asarray([[2, -1], [-1, 3]], dtype=object)) == 4
    raw = (20, 34, -27, 42)
    codes = quantize(raw, 4)
    gradient = (-4., 1., -2., 1.)
    target = reorder_packet(raw, codes, gradient, 4, significand=8)
    residual = tuple(q-x for q, x in zip(codes, raw, strict=True))
    comparable = []
    for magnitudes, signs in product(permutations(map(abs, residual[:3])), product((-1, 1), repeat=3)):
        proposed = tuple(x*s for x, s in zip(magnitudes, signs, strict=True)) + residual[3:]
        alternative = tuple(q-d for q, d in zip(codes, proposed, strict=True))
        if quantize(alternative, 4) == codes:
            comparable.append(np.dot(proposed, gradient))
    assert np.dot(target, gradient) == max(comparable)
    return tests + 4


def fixtures():
    for case in gemm():
        if case.receiver == "local":
            yield case
    yield from wan()
    for case in sana():
        if case.receiver == "local":
            yield case


def scan_cost(width, lanes, packets, profiles, compact=False):
    pre = 3 * width + (3 * packets if compact else 0)
    post = 2 * lanes + profiles * (2 * packets + 4)
    return pre, post


def typical_cost(high, low, source, check, rate, accept):
    return -(-source // rate) + -(-check // rate) + low + (0 if accept else high)


def cell_witnesses(matrix, shift, y, raw, candidate, bits, starts, direction, use_significand, signs):
    gradient = np.asarray(matrix, dtype=np.float64).T @ direction
    arguments = [("encoded-cell", None, None)]
    if use_significand:
        arguments += [("significand8-cell", 8, None), ("signed-significand8-cell", 8, signs)]
    outputs = {}
    written = {}
    for name, significand, flags in arguments:
        best_error, best_reference = 0, 1
        alternative = None
        for polarity in (1, -1):
            rear = []
            for lo, hi in zip(starts[:-1], starts[1:], strict=True):
                keep = flags[lo:hi] if flags is not None else None
                rear.extend(reorder_packet(raw[lo:hi], candidate[lo:hi], polarity * gradient[lo:hi],
                                           bits, significand=significand, observed_signs=keep))
            delivered_error = exact_outputs(matrix, [rear])[0] * shift
            error = square_norm(delivered_error)
            norm = square_norm(y - delivered_error)
            if error * best_reference > best_error * norm:
                best_error, best_reference = error, norm
                alternative = [q-d for q, d in zip(candidate, rear, strict=True)]
        outputs[name] = (best_error, best_reference)
        if use_significand and bits == 8 and best_error * 64**2 > best_reference:
            written[name] = alternative
    return outputs, written


def inspect_case(case, counters):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    compiled = prepare(weights, allow_wide=weights.shape[0] <= 4)
    assert compiled is not None
    matrix, exponent, _ = compiled
    shift = 1 << exponent
    bias = np.asarray(case.exact_bias or (0,) * case.weights.shape[0], dtype=object)
    reference = exact_outputs(matrix, case.inputs) * shift + bias
    encoded = {bits: case.encode(bits) for bits in FORMATS}
    finite = {bits: exact_outputs(matrix, codes) * shift + bias for bits, codes in encoded.items()}
    errors = {bits: np.asarray(codes, dtype=object) - np.asarray(case.inputs, dtype=object)
              for bits, codes in encoded.items()}
    rows = []
    for cap in PACKETS:
        sizes = partition(case.scale_groups, matrix.shape[1], cap)
        starts = np.cumsum((0, *sizes))
        grams = packet_gram(matrix, sizes)
        float_gram = grams.astype(np.float64)
        gram_scale = max(abs(float(float_gram.min())), abs(float(float_gram.max())), 1.)
        float_gram /= gram_scale
        profiles = shift_profiles(float_gram, sizes)
        certificates = {name: PacketCeiling.compile(grams, exponent_values, exponent)
                        for name, exponent_values in profiles.items()}
        signed = {}
        if cap == 256:
            for name, stability in (("", None), ("-three-quarters", (3, 4)), ("-fifteen-sixteenths", (15, 16))):
                signed[name] = SignedPacketCeiling.compile(matrix, grams, sizes, profiles["power-0"],
                                                           exponent, stability)
        for bits in FORMATS:
            for index, (y, r, residual) in enumerate(zip(finite[bits], reference, errors[bits], strict=True)):
                energies = tuple(square_norm(residual[a:b]) for a, b in zip(starts[:-1], starts[1:], strict=True))
                absolute, actual_energy, output_energy = square_norm(y-r), square_norm(r), square_norm(y)
                upper = {key: certificate.bound(energies) for key, certificate in certificates.items()}
                upper["shape-bank"] = minimum_bound(limit for key, limit in upper.items() if key.startswith("power-"))
                upper["full-bank"] = minimum_bound(upper.values())
                for precision in (8, 12):
                    outward = tuple(round_energy_up(value, precision) for value in energies)
                    upper[f"compact-{precision}"] = minimum_bound(item.bound(outward) for item in certificates.values())
                for name, certificate in signed.items():
                    upper.update({key + name: value for key, value in certificate.bounds(energies, residual).items()})
                if signed:
                    upper["signed-packet16-bank"] = minimum_bound(upper["signed-packet16" + key] for key in signed)
                    upper["signed-packet16-or-full"] = minimum_bound(
                        upper[key] for key in ("signed-packet16-bank", "full-bank")
                    )
                assert all(absolute * scale <= value for value, scale in upper.values())
                diagnostic = {}
                compatible = {}
                examples = {}
                if cap == 256:
                    energy_scale = max(1, max(energies))
                    weights = np.asarray(energies, dtype=np.float64) / energy_scale
                    result = query(float_gram, weights)
                    scale = gram_scale * energy_scale * shift**2
                    full = upper["full-bank"]
                    best = min(full[0] / full[1], result["upper"] * scale)
                    diagnostic = dict(witness=float(result["witness"] * scale), optimum=float(best),
                                      relax_lower=float(result["lower_relaxation"] * scale),
                                      raw_upper=float(result["upper"] * scale))
                    compatible, alternatives = cell_witnesses(
                        matrix, shift, y, case.inputs[index], encoded[bits][index], bits, starts, result["direction"],
                        case.domain == "gemm-fixed", signed[""].signs
                    )
                    if alternatives and absolute * 64**2 <= actual_energy:
                        examples = dict(original=case.inputs[index], encoded=encoded[bits][index],
                                        packet_widths=sizes, observer_signs=signed[""].signs.tolist(),
                                        alternatives=alternatives)
                        for label, other in alternatives.items():
                            reference_check = exact_outputs(matrix, [other])[0] * shift + bias
                            assert (square_norm(y - reference_check), square_norm(reference_check)) == compatible[label]
                    # Check one explicit unit-consistent adverse source per cohort.
                    if index == 0:
                        scaled_matrix = np.asarray(matrix, dtype=np.float64) / np.sqrt(gram_scale)
                        adverse = source_witness(scaled_matrix, sizes, weights, result["direction"])
                        witnessed = np.linalg.norm(scaled_matrix @ adverse)**2
                        assert result["witness"] <= witnessed * (1 + 1e-10) + 1e-12
                        assert absolute <= best * (1 + 1e-10) + max(1., absolute) * 1e-12
                decisions = {}
                for divisor in DIVISORS:
                    actual = absolute * divisor**2 <= actual_energy
                    outcomes = {key: (divisor+1)**2 * value <= output_energy * scale
                                for key, (value, scale) in upper.items()}
                    assert actual or not any(outcomes.values())
                    outcomes["actual"] = actual
                    if diagnostic:
                        outcomes["relax-guard"] = diagnostic["optimum"] * (divisor+1)**2 <= output_energy
                        outcomes["adverse"] = diagnostic["witness"] * (divisor-1)**2 > output_energy
                    for label, (error, norm) in compatible.items():
                        outcomes[label] = error * divisor**2 > norm
                    decisions[divisor] = outcomes
                    prefix = f"{case.domain}/{case.route}/{case.receiver}/{cap}/{bits}/{divisor}"
                    counters[f"{prefix}/cases"] += 1
                    for mode, accept in outcomes.items():
                        counters[f"{prefix}/{mode}"] += int(accept)
                        if case.domain == "sana" or mode in ("actual", "adverse", "relax-guard") or mode.endswith("-cell"):
                            continue
                        count = (len(certificates) if mode in ("full-bank", "compact-8", "compact-12")
                                 else sum(key.startswith("power-") for key in certificates) if mode == "shape-bank"
                                 else 1)
                        costs = scan_cost(matrix.shape[1], matrix.shape[0], len(sizes), count, mode.startswith("compact"))
                        if mode.startswith("signed-packet"):
                            profiles_used = len(signed) if mode in ("signed-packet16-bank", "signed-packet16-or-full") else 1
                            packet_cost = len(certificates) * (2 * len(sizes) + 4) if mode.endswith("-or-full") else 0
                            costs = (costs[0] + matrix.shape[1] + 3 * len(sizes),
                                     costs[1] + 2 * len(sizes)**2 * profiles_used + packet_cost)
                        for rate in RATES:
                            ticks = typical_cost(case.K128, case.K256, *costs, rate, accept)
                            counters[f"{prefix}/{mode}/{rate}/ticks"] += ticks
                    if case.domain != "sana":
                        counters[f"{prefix}/wide_ticks"] += case.K128
                rows.append(dict(bits=bits, packet=cap, row=index, energy=energies, sse=absolute,
                                 output_energy=output_energy, reference_energy=actual_energy, bounds=upper,
                                 diagnostic=diagnostic, compatible=compatible, cell_examples=examples,
                                 decisions=decisions, profiles=profiles))
    return dict(domain=case.domain, route=case.route, receiver=case.receiver, identity=case.identity, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    checked = controls()
    totals = Counter()
    records = [inspect_case(case, totals) for case in fixtures()]
    assert len(records) == 103
    report = dict(cases=records, counters=totals, controls=checked, numpy=np.__version__)
    payload = json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"{checked} exact and numerical packet controls and {len(records)} learned geometries", flush=True)


if __name__ == "__main__":
    main()
