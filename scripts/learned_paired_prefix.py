"""Replay useful-prefix receiver bounds on pairs of learned GEMM source rows."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from math import isqrt
from pathlib import Path

from learned_gemm_causal_scales import (
    K, PROTOCOL, captured, chunks, compile_kernel, dot, encode, gram, header,
    output, solve, spectral_cap, tail_kernel, width_bound,
)
from ltx_resident_context_replay import GEMM, parent
from paired_convolution_lowering import study as study_lowering
from paired_prefix_bound import add, controls, fixed_guard_controls, pair_energy, prefix_dyadic, prefix_encloses, reduced_guard_controls, scaled, subtract
from paired_prefix_service import study as study_service
from parametric_receiver_admission import budget_coefficients, covered
from receiver_spectral_information import controls as spectral_controls, dyadic_metric, spectral_window


DIVISORS = (16, 32, 64, 128)
RANGES = ((-1, 1), (-1, 0), (0, 1))
PREFIXES = {0: 23, 1: 23, 2: 22}


def loewner_upper(actual, bound):
    first, cross, second = subtract(bound, actual)
    return first >= 0 and second >= 0 and cross**2 <= 4 * first * second


def unsigned_gram(gramian, high):
    a, _, c = gramian
    radius = isqrt(a * c)
    if radius * radius < a * c:
        radius += 1
    return a, (2 if high > 0 else -2) * radius, c


def sector(gramian, low, high, predicate):
    if low < 0 < high:
        return all(predicate(unsigned_gram(gramian, end), start, end) for start, end in ((low, 0), (0, high)))
    return predicate(unsigned_gram(gramian, high), low, high)


def choose_lanes(kernel, count):
    width = len(kernel.matrix) // count
    return tuple(max(range(i, i + width), key=lambda lane: dot(kernel.matrix[lane], kernel.matrix[lane]))
                 for i in range(0, len(kernel.matrix), width))


def sources(rows, bias, full, suffix, prefix, bits):
    raw = []
    for index, row in enumerate(rows):
        remains = row[prefix * K:]
        anchor = [b + dot(weight[:prefix * K], row[:prefix * K]) for weight, b in zip(full.matrix, bias, strict=True)]
        reference = [a + dot(weight, remains) for weight, a in zip(suffix.matrix, anchor, strict=True)]
        minima = tuple(header(max(map(abs, values))) for values in chunks(remains, K))
        exponents, _ = solve(minima, suffix.shifts, suffix.bounds, bits)
        assert exponents is not None and width_bound(exponents, suffix) <= bits
        residual = [(packed << shift) - x for values, shift in zip(chunks(remains, K), exponents, strict=True)
                    for packed, x in zip(encode(values, shift), values, strict=True)]
        reconstructed = output(suffix, remains, exponents, anchor, (127,) * len(exponents))
        errors = [value - target for value, target in zip(reconstructed, reference, strict=True)]
        assert errors == [dot(weight, residual) for weight in suffix.matrix]
        raw.append(dict(row=index, input=remains, exponents=exponents, anchor=anchor,
                        reference=reference, residual=residual, errors=errors,
                        tail=[y - a for y, a in zip(reference, anchor, strict=True)]))
    return raw


def decisions(energy, divisor, low, high):
    reference, exact_error = energy["reference"], energy["exact_error"]
    signed_error = energy["signed_error_bound"]
    bound = energy["signed_tail_bound"]
    anchor = energy["anchor"]
    truth = covered((budget_coefficients(reference, exact_error, divisor),), low, high)
    verdicts = dict(truth=truth)
    for count, floor in energy["probes"].items():
        verdicts[f"probe{count}"] = covered((budget_coefficients(floor, signed_error, divisor),), low, high)
        verdicts[f"probe{count}_ideal_error"] = covered((budget_coefficients(floor, exact_error, divisor),), low, high)
    verdicts["ideal_reference"] = covered((budget_coefficients(reference, signed_error, divisor),), low, high)
    verdicts["tight_ideal_reference"] = covered((budget_coefficients(reference, energy["tight_error_bound"], divisor),), low, high)
    verdicts["optimistic_ideal_reference"] = covered(
        (budget_coefficients(reference, energy["optimistic_error_bound"], divisor),), low, high)
    verdicts["anchor_tight"] = prefix_encloses(anchor, energy["tight_tail_bound"], energy["tight_error_bound"],
                                              divisor, low, high)
    for label, metric in energy["dyadic_metrics"].items():
        scale = 1 << metric["exponent"]
        ref_scaled = scaled(reference, scale)
        a_scaled = scaled(anchor, scale)
        assert loewner_upper(scaled(exact_error, scale), metric["error"])
        assert loewner_upper(scaled(energy["exact_tail"], scale), metric["tail"])
        verdicts[f"{label}_ideal_reference"] = covered(
            (budget_coefficients(ref_scaled, metric["error"], divisor),), low, high)
        verdicts[f"{label}_anchor"] = prefix_encloses(a_scaled, metric["tail"], metric["error"],
                                                     divisor, low, high)
    verdicts["anchor_signed"] = prefix_encloses(anchor, bound, signed_error, divisor, low, high)
    verdicts["anchor_exact_tail"] = prefix_encloses(anchor, energy["exact_tail"], signed_error, divisor, low, high)
    verdicts["anchor_exact_error"] = prefix_encloses(anchor, bound, exact_error, divisor, low, high)
    verdicts["anchor_both_exact"] = prefix_encloses(anchor, energy["exact_tail"], exact_error, divisor, low, high)
    verdicts["anchor_unsigned_error"] = sector(
        signed_error, low, high, lambda error, start, end: prefix_encloses(anchor, bound, error, divisor, start, end))
    verdicts["ideal_reference_unsigned"] = sector(
        signed_error, low, high, lambda error, start, end: covered((budget_coefficients(reference, error, divisor),), start, end))
    # Testing a fixed coefficient across the whole interval underlies
    # a simpler observer with a quadratic check only.
    error = scaled(signed_error, divisor**2)
    verdicts["anchor_young"] = any(
        covered((subtract(add(scaled(bound, 1 + theta), scaled(error, 1 + 1 / theta)), anchor),), low, high)
        for theta in (Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4))
    )
    assert all(not admitted or truth for name, admitted in verdicts.items() if name != "optimistic_ideal_reference")
    assert not verdicts["ideal_reference"] or verdicts["tight_ideal_reference"]
    assert not verdicts["tight_ideal_reference"] or verdicts["optimistic_ideal_reference"]
    assert not verdicts["anchor_signed"] or verdicts["anchor_tight"]
    assert not verdicts["anchor_unsigned_error"] or verdicts["anchor_signed"]
    assert not verdicts["anchor_young"] or verdicts["anchor_signed"]
    assert not verdicts["anchor_signed"] or verdicts["ideal_reference"]
    assert not verdicts["anchor_signed"] or verdicts["anchor_exact_tail"]
    assert not verdicts["anchor_exact_tail"] or verdicts["anchor_both_exact"]
    for count in energy["probes"]:
        assert not verdicts[f"probe{count}"] or verdicts[f"probe{count}_ideal_error"]
    return dict(divisor=divisor, low=low, high=high, accepted=verdicts)



def protected_first(energy, right, spectral):
    # Execute the first source row exactly. The second row's error
    # contributes only through t, including when both anchors are still
    # the useful wide prefix at the decision boundary.
    actual = (dot(right["errors"], right["errors"]), 0, 0)
    upper = (spectral["upper"] * dot(right["residual"], right["residual"]), 0, 0)
    assert loewner_upper(actual, upper)
    choices = []
    for divisor, (low, high) in product(DIVISORS, RANGES):
        truth = covered((budget_coefficients(energy["reference"], actual, divisor),), low, high)
        prefix = prefix_encloses(energy["anchor"], energy["tight_tail_bound"], upper, divisor, low, high)
        assert not prefix or truth
        fixed = {str(d): prefix_dyadic(energy["anchor"], energy["tight_tail_bound"], upper,
                                      divisor, low, high, d) for d in (2, 4, 8)}
        assert not any(fixed.values()) or prefix
        fixed30 = {str(d): prefix_dyadic(energy["anchor"], energy["tight_tail_bound"], upper,
                                        divisor, low, high, d, payload_bits=30) for d in (2, 4, 8)}
        assert all(not admitted or fixed[mode] for mode, admitted in fixed30.items())
        choices.append(dict(divisor=divisor, low=low, high=high, truth=truth, prefix=prefix,
                            fixed=fixed, fixed30=fixed30))
    return dict(exact_error=actual, error_bound=upper, choices=choices)

def pair_evidence(left, right, spectral, lanes, metrics, pairing):
    physical = {name: pair_energy(left[name], right[name])
                for name in ("anchor", "reference", "input", "residual", "errors", "tail")}
    probes = {str(count): pair_energy([left["reference"][i] for i in indices], [right["reference"][i] for i in indices])
              for count, indices in lanes.items()}
    error_upper = scaled(physical["residual"], spectral["baseline"])
    tail_upper = scaled(physical["input"], spectral["baseline"])
    assert loewner_upper(physical["errors"], error_upper) and loewner_upper(physical["tail"], tail_upper)
    assert all(loewner_upper(floor, physical["reference"]) for floor in probes.values())
    energy = dict(anchor=physical["anchor"], reference=physical["reference"], exact_error=physical["errors"],
                  signed_error_bound=error_upper, exact_tail=physical["tail"], signed_tail_bound=tail_upper,
                  probes=probes, tight_error_bound=scaled(physical["residual"], spectral["upper"]),
                  tight_tail_bound=scaled(physical["input"], spectral["upper"]),
                  optimistic_error_bound=scaled(physical["residual"], int(spectral["lower"])))
    energy["dyadic_metrics"] = {}
    for metric in metrics:
        result = dict(exponent=metric["exponent"])
        for src, name in (("residual", "error"), ("input", "tail")):
            left_scaled = [v << shift for v, shift in zip(left[src], metric["shifts"], strict=True)]
            right_scaled = [v << shift for v, shift in zip(right[src], metric["shifts"], strict=True)]
            result[name] = scaled(pair_energy(left_scaled, right_scaled), metric["cap"])
        energy["dyadic_metrics"][f"dyadic{metric['group']}"] = result
    assert loewner_upper(physical["errors"], energy["tight_error_bound"])
    assert loewner_upper(physical["tail"], energy["tight_tail_bound"])
    verdicts = [decisions(energy, div, *interval) for div, interval in product(DIVISORS, RANGES)]
    return dict(left=left["row"], right=right["row"], pairing=pairing,
                exponents=[left["exponents"], right["exponents"]], energy=energy, decisions=verdicts,
                protected_first=protected_first(energy, right, spectral))


def experiment():
    source_archive, digest = parent(GEMM, "learned-gemm-causal-scales.json.gz")
    protocol = PROTOCOL.read_bytes()
    assert source_archive["sha"] == sha256(protocol).hexdigest()
    weights, source_rows, bias, _, source = captured(json.loads(protocol))
    assert source == source_archive["source"] and len(source_rows) == 48
    full = compile_kernel(weights, "lane")
    lanes = {count: choose_lanes(full, count) for count in (4, 8, 16)}
    cases = []
    for prefix, bits in PREFIXES.items():
        suffix = tail_kernel(full, prefix)
        covariance = gram(list(zip(*suffix.matrix, strict=True)))
        spectral = spectral_window(covariance, spectral_cap(covariance))
        raw = sources(source_rows, bias, full, suffix, prefix, bits)
        metrics = [dyadic_metric(suffix.matrix, group, spectral_cap, gram) for group in (1, 16)]
        saved = {(row["row"], row["mode"]): row for row in source_archive["rows"] if row["width"] == 23}
        if prefix == 0:
            assert all(tuple(saved[row["row"], "lane"]["solution"]) == row["exponents"] for row in raw)
        records = [pair_evidence(raw[left], raw[right], spectral, lanes, metrics, kind)
                   for kind, pairs in (("adjacent", ((i, i + 1) for i in range(0, 48, 2))),
                                       ("halves", ((i, i + 24) for i in range(24))))
                   for left, right in pairs]
        cases.append(dict(prefix=prefix, width=bits, spectral_cap=spectral["baseline"],
                          spectral_window=dict(**{key: value for key, value in spectral.items() if key != "lower"},
                                               lower=int(spectral["lower"])), dyadic_metrics=metrics, pairs=records))
    return dict(source=digest, layer=source["layer"], selected=source["selected"], lanes=lanes, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    learned = experiment()
    report = dict(controls=checks, gemm=learned, service=study_service(learned["cases"]),
                  spectral_controls=spectral_controls(), lowering=study_lowering(), fixed_controls=fixed_guard_controls(),
                  reduced_controls=reduced_guard_controls())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checks} exact controls and 144 learned source-pair cases.")


if __name__ == "__main__":
    main()
