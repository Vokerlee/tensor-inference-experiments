"""Verify early resident-block repair bounds and bounded service calendars."""

import argparse
import gzip
import json
from math import sqrt
from pathlib import Path

import numpy as np

from audit_cohort_residual_support import exponent, restored, source_row
from audit_paired_activation_rounding import encode, packets
from cohort_residual_support import compromise
from learned_rank_geometry_inputs import gemm
from ltx_norm2_lowering_comparison import EPSILON, compare
from resident_repair_admission import predict, project, radius, spectral_menu
from resident_repair_calendar import controls as calendar_controls, study
from resident_repair_cell import controls as cell_controls, packet_moments, rearranged


DIVISOR = 16


def worst_direction(weights, spans, codes, candidate, proof):
    """Witness two relaxed futures with the observed packet moments held fixed."""
    maps = []
    for lo, hi in spans:
        block = weights[:, lo:hi]
        packet = codes[lo:hi]
        power = float(packet @ packet)
        if power:
            block = block - np.outer(block @ packet, packet / power)
        maps.append(block)
    norm = float(candidate @ candidate)
    projector = np.eye(len(candidate))
    if norm:
        projector -= np.outer(candidate, candidate)/norm
    gram = sum(np.linalg.norm(d)**2 * (w @ w.T) for d, w in zip(proof['source_parts'], maps, strict=True))
    _, vectors = np.linalg.eigh(projector @ gram @ projector)
    axis = vectors[:, -1]
    realized = np.zeros_like(candidate)
    for block, template, (lo, hi) in zip(maps, proof['source_parts'], spans, strict=True):
        direction = block.T @ axis
        square = float(direction @ direction)
        tail = direction*(np.linalg.norm(template)/sqrt(square)) if square else template
        assert abs(float(tail @ codes[lo:hi])) <= 2e-10
        assert np.isclose(tail @ tail, template @ template, rtol=2e-10, atol=1e-14)
        realized += weights[:, lo:hi] @ tail
    errors = []
    for sign in (-1, 1):
        reference = candidate + proof['center'] + sign*realized
        signal, error, _, _ = compare(reference, candidate)
        errors.append(error/signal)
    return max(errors), axis


def controls():
    code = np.array([3., 4.])
    e = np.array([4., -3.])
    coef, rest, power = project(e, code)
    assert coef == 0. and np.array_equal(rest, e) and power == 25.
    coef, rest, power = project(code*2, code)
    assert coef == 2. and not np.any(rest) and power == 0.
    caps = dict.fromkeys(((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)), 1.)
    assert radius([1., 2., 3.], caps) == sqrt(6.)
    return calendar_controls()+cell_controls()+3


def prepare_pair(weights, spans, rows, scales):
    initial = [np.asarray(row, dtype=float)/scale for row, scale in zip(rows, scales, strict=True)]
    source = [source_row(row, spans, 'e2m1', scale) for row, scale in zip(rows, scales, strict=True)]
    energy = np.sum(weights**2, axis=0)
    scores = np.asarray([(np.asarray(errors, dtype=float)*step)**2 * energy / max(float(x @ x), 1e-18)
                         for (_, errors, step), x in zip(source, initial, strict=True)])
    blocks = np.asarray([scores[:, lo:hi].sum(axis=1) for lo, hi in spans]).T
    chosen, _, _, _ = compromise(blocks, 1)
    return initial, source, int(chosen[0])


def evaluate(weights, bias, initial, encoding, spans, spectral, selected):
    codes, error, scale = encoding
    lower, upper = spans[selected]
    correction, _ = restored(error, scale, np.arange(lower, upper), [upper-lower])
    repair = np.zeros_like(codes)
    repair[lower:upper] = correction
    partials = [weights[:, lo:hi] @ codes[lo:hi] for lo, hi in spans]
    base = sum(partials)+bias
    certificate = predict(spans, spectral, initial, codes, repair, partials, base, selected, EPSILON)
    actual = base + weights[:, lower:upper] @ correction
    assert np.allclose(actual, weights @ (codes + repair) + bias, rtol=2e-10, atol=1e-11)
    reference = weights @ initial + bias
    signal, error, _, _ = compare(reference, actual)
    relative = error/signal
    assert certificate['explained_norm_low'] <= np.linalg.norm(actual) + 1e-10
    assert np.linalg.norm(reference-actual) <= certificate['explained_radius'] + 1e-10
    assert all(value is None or relative <= value + 1e-10
               for value in (certificate['partials'], certificate['cone']))
    witness, axis = worst_direction(weights, spans, codes, actual, certificate)
    result = dict(block=selected, relative=relative, cone=certificate['cone'],
                  partials=certificate['partials'], witness=witness,
                  measured=bool(relative*DIVISOR**2 <= 1),
                  certified=bool(certificate['partials'] is not None
                                 and (certificate['partials']+1e-10)*DIVISOR**2 <= 1))
    return result, actual, axis


def finite_collision(weights, bias, spans, rows, scales, index, chosen, candidate, axis):
    raw = rows[index]
    empty = [()] * len(spans)
    source, keys, _, shift, _ = encode(raw, spans, empty, 'e2m1')
    stats = packet_moments(source, keys, spans)
    available = tuple(i for i in range(len(spans)) if i != chosen)
    moves = (*((i,) for i in available), available)
    count = 0
    worst = 0.
    worst_with_wide = 0.
    direction = weights.T @ axis
    for sign in (-1, 1):
        for moved in moves:
            trial = rearranged(raw, keys, sign*direction, spans, moved)
            alt, codes, _, alternate_shift, _ = encode(trial, spans, empty, 'e2m1')
            assert keys == codes and shift == alternate_shift
            assert stats == packet_moments(alt, codes, spans)
            assert max(map(abs, trial)) == max(map(abs, raw))
            lo, hi = spans[chosen]
            assert tuple(raw[lo:hi]) == trial[lo:hi]
            other = list(rows)
            other[index] = trial
            initial, _, new_block = prepare_pair(weights, spans, other, scales)
            if new_block != chosen:
                continue
            count += 1
            ref = weights @ initial[index] + bias/scales[index]
            signal, error, _, _ = compare(ref, candidate)
            relative = error/signal
            worst = max(worst, relative)
            strong, _, _ = source_row(trial, spans, 'e4m3', scales[index])
            _, strong_error, _, _ = compare(ref, weights @ strong + bias/scales[index])
            if strong_error * DIVISOR**2 <= signal:
                worst_with_wide = max(worst_with_wide, relative)
    return dict(valid=count, worst=worst, worst_with_wide=worst_with_wide)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    case = next(gemm())
    power = exponent((case,))
    weights = np.ldexp(case.weights, -power)
    bias = np.ldexp(case.bias, -power)
    spans = packets(case)
    spectral = spectral_menu(weights, spans)
    paired = []
    for start in range(0, len(case.inputs), 2):
        rows = case.inputs[start:start+2]
        scales = [max(1., float(max(map(abs, row)))) for row in rows]
        initial, codes, chosen = prepare_pair(weights, spans, rows, scales)
        results = []
        for index, (scale, x, source) in enumerate(zip(scales, initial, codes, strict=True)):
            result, actual, axis = evaluate(weights, bias/scale, x, source, spans, spectral, chosen)
            result['cell'] = finite_collision(weights, bias, spans, rows, scales, index, chosen, actual, axis)
            results.append(result)
        paired.append(dict(first=start, rows=results, measured=all(x['measured'] for x in results),
                           certified=all(x['certified'] for x in results)))
    assert len(paired) == 24
    # Execute both rows in either the repaired or the wider mode.
    rows = [case for pair in paired for case in (pair, pair)]
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(controls=checked, limit=DIVISOR, paired=paired, profiles=study(rows))
    (args.output/'report.json.gz').write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(),mtime=0))


if __name__ == '__main__':
    main()
