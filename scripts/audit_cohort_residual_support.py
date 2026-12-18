"""Replay dynamic shared sparse repairs on two rows using the same weights."""

import argparse
import gzip
import json
from math import frexp, ldexp, sqrt
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import encode, packets
from cohort_residual_support import compromise, controls, largest, repair_break_even
from contrast_operand_lowering import quantize
from learned_rank_geometry_inputs import gemm, wan
from ltx_norm2_lowering_comparison import EPSILON, compare
from paired_activation_metric import prepare
from ray_aligned_source import normalized_radius


DIVISORS = (8, 16, 32, 64, 128)
FORMAT_PAIRS = (('int4', 'int8'), ('e2m1', 'e4m3'))


def source_row(raw, spans, mode, scale):
    source, codes, _, shift, _ = encode(raw, spans, [()] * len(spans), mode)
    step = ldexp(1., -shift) / scale
    residual = tuple(x-q for x, q in zip(source, codes, strict=True))
    return np.asarray(codes, dtype=float) * step, residual, step


def restored(errors, step, support, widths):
    values = tuple(errors[j] for j in support)
    if widths is None:
        widths = [min(256, len(values)-lo) for lo in range(0, len(values), 256)]
    rounded = []
    start = 0
    for width in widths:
        rounded.extend(quantize(values[start:start+width], 8))
        start += width
    assert start == len(values)
    rounded = np.asarray(rounded, dtype=float)
    return rounded*step, np.asarray(values, dtype=float)*step


def receiver(weights, bias, initial, candidate, reference, spectral):
    output = weights @ candidate + bias
    signal, error, _, _ = compare(reference, output)
    residual = initial-candidate
    radius = sqrt(spectral*float(residual @ residual))
    assert np.linalg.norm(reference-output) <= radius + 1e-10*max(1., np.linalg.norm(reference))
    bound = normalized_radius(float(output @ output), radius, 1., len(output), EPSILON)
    actual = error/signal
    assert bound is None or actual <= bound + 1e-11
    return dict(relative=actual, bound=bound,
                admitted=[k for k in DIVISORS if bound is not None and (bound+1e-11)*k*k <= 1.])


def replay_support(supports, source, weights, biases, spectral, initial, reference, widths=None):
    rows = []
    for (codes, errors, step), x, bias, y, support in zip(
        source, initial, biases, reference, supports, strict=True,
    ):
        repair, exact = restored(errors, step, support, widths)
        candidate = codes.copy()
        candidate[support] += repair
        metric = receiver(weights, bias, x, candidate, y, spectral)
        candidate[support] = codes[support] + exact
        exact_metric = receiver(weights, bias, x, candidate, y, spectral)
        rows.append(dict(repaired=metric, exact=exact_metric['relative']))
    assert len(rows) == 2
    overlap = np.intersect1d(*supports).size
    return dict(rows=rows, overlap=int(overlap))


def run_case(case, scales, power):
    weights = np.ldexp(case.weights, -power)
    bias = np.ldexp(case.bias, -power)
    spectral = prepare(weights, ()).spectral_upper
    column_energy = np.sum(weights**2, axis=0)
    spans = packets(case)
    terms = weights.shape[1]
    original_lanes = 256*len(spans)
    budgets = ((64, 128, 256, 512, terms) if terms <= 768
               else (256, 512, 1024, 2048, 4096))
    records = []
    for start in range(0, len(case.inputs), 2):
        raw = case.inputs[start:start+2]
        inputs = [np.asarray(row, dtype=float)/scale for row, scale in zip(raw, scales[start:start+2], strict=True)]
        offsets = [bias/scale for scale in scales[start:start+2]]
        original = [weights @ x+b for x, b in zip(inputs, offsets, strict=True)]
        for low, high in FORMAT_PAIRS:
            low_rows = [source_row(row, spans, low, scale)
                        for row, scale in zip(raw, scales[start:start+2], strict=True)]
            high_rows = [source_row(row, spans, high, scale)
                         for row, scale in zip(raw, scales[start:start+2], strict=True)]
            low_scores = [receiver(weights, b, x, enc[0], y, spectral)
                          for enc, x, b, y in zip(low_rows, inputs, offsets, original, strict=True)]
            high_scores = [receiver(weights, b, x, enc[0], y, spectral)
                           for enc, x, b, y in zip(high_rows, inputs, offsets, original, strict=True)]
            ranking = np.asarray([(np.asarray(errors, dtype=float)*step)**2 * column_energy
                                  / max(float(x @ x), 1e-18)
                                  for (_, errors, step), x in zip(low_rows, inputs, strict=True)])
            blocks = np.asarray([ranking[:, left:right].sum(axis=1) for left, right in spans]).T
            choices = []
            for count in budgets:
                aggregate = largest(ranking.sum(axis=0), count)
                balanced, lower, upper, scanned = compromise(ranking, count)
                separate = [largest(row, count) for row in ranking]
                repaired = {name: replay_support(supports, low_rows, weights, offsets, spectral,
                                                 inputs, original)
                            for name, supports in (('aggregate', (aggregate, aggregate)),
                                                   ('balanced', (balanced, balanced)),
                                                   ('separate', separate))}
                lanes = ((count+255)//256)*256
                width = weights.shape[0]
                chosen_blocks, block_floor, block_upper, block_scans = compromise(blocks, lanes//256)
                ranges = [spans[i] for i in chosen_blocks]
                joined = np.concatenate([np.arange(lo, hi) for lo, hi in ranges])
                aligned = replay_support((joined, joined), low_rows, weights, offsets, spectral,
                                         inputs, original, [hi-lo for lo, hi in ranges])
                repaired['resident'] = aligned
                choices.append(dict(count=count, lanes=lanes, lower=lower, upper=upper, scanned=scanned,
                                    extra_issues_per_n128=lanes//256,
                                    dynamic_source_bytes=lanes+2*(lanes//256),
                                    resident_source_bytes=lanes+2*(lanes//256)+(len(spans)+7)//8,
                                    resident_values=len(joined), block_floor=block_floor,
                                    block_upper=block_upper, block_scans=block_scans,
                                    right_bytes_packed=lanes*width,
                                    index_bytes=2*count,
                                    break_even=(repair_break_even(original_lanes, lanes, count, width, 1),
                                                repair_break_even(original_lanes, lanes, count, width, 2)),
                                    repairs=repaired))
            records.append(dict(domain=case.domain, identity=case.identity, route=case.route, first=start,
                                low=low, high=high, terms=terms, outputs=weights.shape[0],
                                original_lanes=original_lanes, baseline=low_scores,
                                strong=high_scores, choices=choices))
    return records


def exponent(cases):
    return frexp(max(float(np.max(np.abs(case.weights))) for case in cases))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    records = []
    temporal = iter(wan(outputs=256))
    for direct, transformed in zip(temporal, temporal, strict=True):
        assert direct.route == 'im2col' and transformed.route == 'winograd'
        assert direct.identity == transformed.identity
        scales = [max(1., float(max(map(abs, a))), float(max(map(abs, b))))
                  for a, b in zip(direct.inputs, transformed.inputs, strict=True)]
        power = exponent((direct, transformed))
        for case in (direct, transformed):
            records.extend(run_case(case, scales, power))
    matrix = next(gemm())
    scales = [max(1., float(max(map(abs, row)))) for row in matrix.inputs]
    records.extend(run_case(matrix, scales, exponent((matrix,))))
    assert len(records) == 60
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(controls=checks, tolerances=DIVISORS, records=records)
    (args.output/'report.json.gz').write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(),mtime=0))


if __name__ == '__main__':
    main()
