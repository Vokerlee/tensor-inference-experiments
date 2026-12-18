"""Verify packet gain fitting and causal normalization bounds with frozen weights."""

import argparse
import gzip
import json
from math import frexp, ldexp, sqrt
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import FORMATS, encode, packets
from learned_rank_geometry_inputs import gemm, wan
from ltx_norm2_lowering_comparison import EPSILON, compare
from packet_gain_reachability import controls as reachability_controls, relative_floor
from paired_activation_metric import prepare
from ray_aligned_source import controls, fit_words, normalized_radius, positive_ray_scale


GAINS = (0, 4, 6)
DIVISORS = (8, 16, 32, 64, 128)


def squared(values):
    return float(values @ values)


def observer(source, decoded, candidate, bias, spectral):
    actual_mass = squared(candidate)
    bias_length = sqrt(squared(bias))
    error = source - decoded
    unscaled = sqrt(spectral * squared(error))
    beta = positive_ray_scale(float(error @ source), squared(source), spectral,
                              bias_length, len(candidate) * EPSILON)
    residual = error + (beta-1)*source
    aligned = sqrt(spectral * squared(residual)) + abs(beta-1)*bias_length
    ordinary = normalized_radius(actual_mass, unscaled, 1., len(candidate), EPSILON)
    ray = normalized_radius(actual_mass, aligned, beta, len(candidate), EPSILON)
    return unscaled, ordinary, beta, aligned, ray


def weight_exponent(cases):
    return frexp(max(float(np.max(np.abs(case.weights))) for case in cases))[1]


def study_case(case, scales, exponent):
    weights = np.ldexp(case.weights, -exponent)
    scaled_bias = np.ldexp(case.bias, -exponent)
    metric = prepare(weights, ())
    spans = packets(case)
    result = []
    for row, (raw, scale) in enumerate(zip(case.inputs, scales, strict=True)):
        initial = np.asarray(raw, dtype=float) / scale
        bias = scaled_bias / scale
        reference = weights @ initial + bias
        for fmt in FORMATS:
            exact, quantized, _, shift, _ = encode(raw, spans, [()] * len(spans), fmt)
            unit = ldexp(1., -shift) / scale
            decoded = np.asarray(quantized, dtype=float) * unit
            baseline = squared(decoded - initial)
            parts = [weights[:, lo:hi] @ decoded[lo:hi] for lo, hi in spans]
            floor = relative_floor(parts, bias, reference)
            paths = {}
            for frac in GAINS:
                words = fit_words(exact, quantized, spans, frac) if frac else [1]*len(spans)
                adjusted = decoded.copy()
                for (left, right), word in zip(spans, words, strict=True):
                    adjusted[left:right] *= ldexp(float(word), -frac)
                assert squared(adjusted-initial) <= baseline + 1e-12*squared(initial)
                assert np.allclose(weights @ adjusted,
                                   sum(part*ldexp(float(gain), -frac)
                                       for part, gain in zip(parts, words, strict=True)),
                                   rtol=2e-10, atol=1e-10)
                candidate = weights @ adjusted + bias
                source, ordinary, beta, aligned, ray = observer(initial, adjusted, candidate, bias,
                                                                metric.spectral_upper)
                actual = compare(reference, candidate)
                relative = actual[1]/actual[0]
                assert floor <= relative + 1e-10
                fudge = 2e-10 * max(sqrt(squared(candidate)), sqrt(squared(reference)), 1.)
                assert sqrt(squared(candidate-reference)) <= source + fudge
                assert sqrt(squared(candidate-beta*reference)) <= aligned + fudge
                assert all(relative <= estimate + 1e-11 for estimate in (ordinary, ray) if estimate is not None)
                upper = min((value for value in (ordinary, ray) if value is not None), default=None)
                admitted = [k for k in DIVISORS if upper is not None and (upper+1e-11)*k*k <= 1.]
                paths[str(frac)] = dict(relative=relative, radius=source, standard=ordinary,
                                        ray=ray, beta=beta, admitted=admitted,
                                        gains=sum(word != 1 << frac for word in words),
                                        payload_gain_bits=(frac if frac else 0)*len(spans))
            result.append(dict(domain=case.domain, identity=case.identity, route=case.route,
                               row=row, format=fmt, terms=len(raw), spans=len(spans), paths=paths,
                               gain_floor=floor))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = controls()+reachability_controls()
    results = []
    temporal = iter(wan(outputs=256))
    for direct, transformed in zip(temporal, temporal, strict=True):
        assert direct.route == 'im2col' and transformed.route == 'winograd'
        assert direct.identity == transformed.identity
        scales = [max(1., float(max(map(abs, a))), float(max(map(abs, b))))
                  for a, b in zip(direct.inputs, transformed.inputs, strict=True)]
        exponent = weight_exponent((direct, transformed))
        for case in (direct, transformed):
            results.extend(study_case(case, scales, exponent))
    matrix = next(gemm())
    scales = [max(1., float(max(map(abs, row)))) for row in matrix.inputs]
    results.extend(study_case(matrix, scales, weight_exponent((matrix,))))
    assert len(results) == 240
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(controls=checks, tolerances=DIVISORS, records=results)
    (args.output/'report.json.gz').write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
