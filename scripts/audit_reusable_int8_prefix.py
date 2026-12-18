"""Verify exact INT8 continuation and characterize its narrow prefixes."""

import argparse
import gzip
from itertools import product
import json
from math import frexp, ldexp, sqrt
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import packets
from contrast_operand_lowering import cover, rnd_div
from learned_rank_geometry_inputs import gemm, wan
from ltx_norm2_lowering_comparison import EPSILON, compare
from paired_activation_metric import prepare
from ray_aligned_source import normalized_radius
from reusable_int8_prefix import MODES, WIDTHS, controls, fields, operands
from reusable_prefix_calendar import controls as calendar_controls, study


DIVISORS = (16, 32, 64)


def decode_rhs(case, spans, exponent):
    encoded = []
    decoded = []
    for lo, hi in spans:
        source = case.weights[:, lo:hi]
        peak = np.max(np.abs(source), axis=1)
        fraction, shift = np.frexp(peak/127)
        shift = np.where(peak > 0, shift-(fraction == .5), 0)
        values = np.rint(np.ldexp(source, -shift[:, None])).astype(np.int32)
        assert np.max(np.abs(values)) <= 127
        step = np.ldexp(np.ones(len(values)), shift-exponent)
        represented = values * step[:, None]
        if case.exact_weights is not None:
            assert np.array_equal(represented, np.ldexp(source, -exponent))
        decoded.append(represented)
        encoded.append((values, step))
    return encoded, np.concatenate(decoded, axis=1)


def source_codes(raw, spans, exponent, width=8):
    fragments = [raw[lo:hi] for lo, hi in spans]
    shift = [cover(fragment, width) for fragment in fragments]
    codes = [np.asarray([rnd_div(x, 1 << step) for x in fragment], dtype=np.int32)
             for fragment, step in zip(fragments, shift, strict=True)]
    assert all(np.max(np.abs(q)) <= 127 for q in codes)
    return codes, [ldexp(1., step-exponent) for step in shift]


def fixed_narrow(raw, source_power, spans, encoded, width, reference, fixed, bias, matrix, cap):
    codes, steps = source_codes(raw, spans, source_power, width)
    partials = [w @ q for (w, _), q in zip(encoded, codes, strict=True)]
    scales = [w_step*step for (_, w_step), step in zip(encoded, steps, strict=True)]
    output = accumulate(partials, scales, bias)
    source = np.concatenate([q*step for q,step in zip(codes, steps, strict=True)])
    original = np.ldexp(np.asarray(raw, dtype=float), -source_power)
    bound = metrics(output, fixed, original, source, bias, matrix, cap, partials, scales)
    signal, error, _, _ = compare(reference, output.astype(np.float64))
    return dict(fixed=bound, broad=error/signal)


def accumulate(parts, scales, bias):
    output = np.zeros(len(bias), dtype=np.float32)
    for values, scale in zip(parts, scales, strict=True):
        output += values.astype(np.float32) * scale.astype(np.float32)
    return output + bias.astype(np.float32)


def state(raw, spans, source_power, rhs, mode, width):
    wide, steps = source_codes(raw, spans, source_power)
    parts = [operands(*fields(code, mode, width), mode, width) for code in wide]
    original = np.ldexp(np.asarray(raw, dtype=float), -source_power)
    coarse = np.concatenate([high*step for (high, _), step in zip(parts, steps, strict=True)])
    fine = np.concatenate([q*step for q, step in zip(wide, steps, strict=True)])
    high_parts, low_parts, direct_parts, scales = [], [], [], []
    for (w, w_step), q, (head, tail), step in zip(rhs, wide, parts, steps, strict=True):
        high, low, full = w @ head, w @ tail, w @ q
        assert np.array_equal(high + low, full)
        assert max(np.max(np.abs(x)) for x in (high, low, full)) < (1 << 23)
        high_parts.append(high)
        low_parts.append(low)
        direct_parts.append(full)
        scales.append(w_step*step)
    return original, coarse, fine, high_parts, low_parts, direct_parts, scales


def rounded_radius(parts, scales, bias):
    count = len(parts)+1
    charge = count*2.**-24
    # Products are exact at the binary32 boundary under this dyadic contract.
    # Use the completed partials for an outward allowance on the ordered additions.
    norm = float(np.linalg.norm(bias))
    for vector, scale in zip(parts, scales, strict=True):
        decoded = vector*scale
        assert np.array_equal(decoded.astype(np.float32).astype(float), decoded)
        norm += float(np.linalg.norm(decoded))
    assert np.array_equal(bias.astype(np.float32).astype(float), bias)
    return norm*(charge/(1-charge)) + count*len(bias)*2.**-149


def metrics(candidate, ref, initial, represented, bias, matrix, cap, parts, scales):
    candidate = candidate.astype(np.float64)
    signal, error, _, _ = compare(ref, candidate)
    x = initial - represented
    wide_result = matrix @ represented + bias
    rounding = np.linalg.norm(candidate-wide_result)
    allowance = rounded_radius(parts, scales, bias)
    assert rounding <= allowance + 1e-10
    radius = sqrt(cap*float(x @ x)) + allowance
    assert np.linalg.norm(ref-candidate) <= radius + 1e-10
    bound = normalized_radius(float(candidate @ candidate), radius,
                              1., len(candidate), EPSILON)
    measured = error/signal
    assert bound is None or measured <= bound + 1e-11
    return measured, bound, float(rounding)


def evaluate(case, powers, weight_exp):
    spans = packets(case)
    encoded, matrix = decode_rhs(case, spans, weight_exp)
    weight = prepare(matrix, ())
    strength = [float(np.sum(matrix[:, lo:hi]**2)) for lo,hi in spans]
    outcomes = []
    for first in range(0, len(case.inputs), 2):
        fixed_profiles = {}
        for width, mode in product(WIDTHS, MODES):
            rows = [state(case.inputs[index], spans, powers[index], encoded, mode, width)
                    for index in (first, first+1)]
            total = np.zeros(len(spans))
            for original, coarse, fine, *_ in rows:
                energy = ((original-coarse)**2-(original-fine)**2)
                total += np.asarray([float(np.sum(energy[lo:hi])) for lo,hi in spans])*strength/max(
                    1e-18, float(original@original))
            selected = int(np.argmax(total))
            cases = []
            for index, row in zip((first, first+1), rows, strict=True):
                original, coarse, fine, high, low, direct, scales = row
                bias = np.ldexp(case.bias, -weight_exp-powers[index])
                reference = np.ldexp(case.weights, -weight_exp) @ original + bias
                rounded_base = accumulate(high, scales, bias)
                merged = [a+b for a,b in zip(high, low, strict=True)]
                rounded_wide = accumulate(direct, scales, bias)
                refined_wide = accumulate(merged, scales, bias)
                assert np.array_equal(rounded_wide.view(np.uint32), refined_wide.view(np.uint32))
                distributed = rounded_base + accumulate(low, scales, np.zeros(len(bias)))
                one = high.copy()
                one[selected] = merged[selected]
                repaired = accumulate(one, scales, bias)
                corrected = coarse.copy()
                lo, hi = spans[selected]
                corrected[lo:hi] = fine[lo:hi]
                # The operating error comparator uses the same fixed
                # decoded weights; include the separate learned weight
                # discrepancy in the realized broader reference score.
                fixed = matrix @ original + bias
                key = (index, width)
                if key not in fixed_profiles:
                    fixed_profiles[key] = fixed_narrow(case.inputs[index], powers[index], spans, encoded,
                                                        width, reference, fixed, bias, matrix,
                                                        weight.spectral_upper)
                stages = [metrics(value, fixed, original, source, bias, matrix, weight.spectral_upper,
                                  partial, scales)
                          for value, source, partial in ((rounded_base, coarse, high),
                                                        (repaired, corrected, one),
                                                        (rounded_wide, fine, direct))]
                broad = []
                for value in (rounded_base, repaired, rounded_wide):
                    signal, error, _, _ = compare(reference, value.astype(np.float64))
                    broad.append(error/signal)
                cases.append(dict(stages=stages, broad=broad, narrow=fixed_profiles[key],
                                  separate_differences=int(np.count_nonzero(distributed.view(np.uint32) != rounded_wide.view(np.uint32))),
                                  words=len(bias)))
            outcomes.append(dict(domain=case.domain, identity=case.identity, route=case.route,
                                 pair=first, mode=mode, width=width, packets=len(spans),
                                 selected=selected, rows=cases))
    return outcomes


def service_profiles(records):
    result = {}
    for width, mode in product(WIDTHS, MODES):
        for k in DIVISORS:
            cohort = []
            for entry in records:
                if entry['domain'] != 'gemm-fixed' or entry['mode'] != mode or entry['width'] != width:
                    continue
                measured = next((stage for stage in range(3)
                                 if all(row['stages'][stage][0]*k*k <= 1 for row in entry['rows'])), 2)
                certified = next((stage for stage in range(2)
                                  if all(row['stages'][stage][1] is not None
                                         and (row['stages'][stage][1]+1e-11)*k*k <= 1 for row in entry['rows'])), 2)
                cohort.extend([dict(measured=measured, certified=certified)]*2)
            result[f'{width}/{mode}/{k}'] = study(cohort, 3, width)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checked = controls() + calendar_controls()
    rows = []
    temporal = iter(wan(outputs=256))
    for direct, winograd in zip(temporal, temporal, strict=True):
        assert direct.identity == winograd.identity
        exponent = frexp(max(float(np.max(np.abs(c.weights))) for c in (direct, winograd)))[1]
        powers = [max(1,max(map(abs,a)),max(map(abs,b))).bit_length()
                  for a,b in zip(direct.inputs, winograd.inputs, strict=True)]
        for case in (direct, winograd):
            rows.extend(evaluate(case, powers, exponent))
    matrix = next(gemm())
    powers = [max(1,max(map(abs,row))).bit_length() for row in matrix.inputs]
    rows.extend(evaluate(matrix, powers, frexp(float(np.max(np.abs(matrix.weights))))[1]))
    assert len(rows) == 90*len(WIDTHS)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(controls=checked, limits=DIVISORS, records=rows, profiles=service_profiles(rows))
    (args.output/'report.json.gz').write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(),mtime=0))


if __name__ == '__main__':
    main()
