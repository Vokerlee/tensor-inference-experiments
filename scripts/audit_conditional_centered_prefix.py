"""Check phase-adaptive prefix fields and zero or constant packet opportunities."""

import argparse
from collections import Counter
import gzip
import json
from math import ceil, frexp
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import packets
from audit_reusable_int8_prefix import accumulate, decode_rhs, metrics, source_codes
from conditional_centered_prefix import MODES, controls, digits, grouped_descriptor_bits
from learned_rank_geometry_inputs import gemm, wan
from ltx_banked_lowering_schedule import load_ledger
from ltx_common_mode_gate import checked_file, read_files
from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE
from paired_activation_metric import prepare
from reusable_int8_prefix import WIDTHS


def shape_counts(q, high, low, active, width, mode, descriptor):
    """Count source packets and RHS-active product opportunities separately."""
    bounds = []
    for data in (q, high, low):
        zero = ~np.any(data, axis=-1)
        uniform = np.min(data, axis=-1) == np.max(data, axis=-1)
        bounds.append((zero, uniform))
    (zero, flat), (zero_head, flat_head), (zero_tail, flat_tail) = bounds

    def weighted(mask):
        return int(np.sum(np.where(mask, active, 0), dtype=np.int64))

    count = q.shape[0]*q.shape[1]
    head_bytes, tail_bytes = width*32, (8-width)*32
    aliases = int(np.count_nonzero(descriptor > 1))
    tags = 2*count+width*aliases if mode in ('endpoint','alias') else 0
    conditional_tags = tags
    if mode == 'alias':
        conditional_tags = (int(np.count_nonzero(descriptor == 0))
                            + 2*int(np.count_nonzero(descriptor < 0))
                            + (width+2)*int(np.count_nonzero(descriptor > 0)))
    grouped_tags = grouped_descriptor_bits(descriptor,width) if mode=='alias' else tags
    both_active = (~zero_head & ~zero_tail)
    extra_zero_issue = (zero & ~zero_head, zero & ~zero_tail)
    assert not np.any(~zero & zero_head & zero_tail)
    assert np.array_equal(flat, flat_head & flat_tail)
    split = weighted(~zero_head) + weighted(~zero_tail)
    canonical = weighted(~zero_head & ~zero) + weighted(~zero_tail & ~zero)
    assert split >= canonical >= weighted(~zero)
    wide_constants = int(np.count_nonzero(flat & ~zero))
    digit_constants = int(np.count_nonzero(flat_head & ~zero_head)+np.count_nonzero(flat_tail & ~zero_tail))
    wide_variable = int(np.count_nonzero(~flat))
    digit_payload = (head_bytes*int(np.count_nonzero(~flat_head))
                     + tail_bytes*int(np.count_nonzero(~flat_tail)))
    assert digit_payload <= 256*wide_variable
    wide_uniform_stream = 2*count + ceil(count/4) + wide_constants + 256*wide_variable
    split_uniform_stream = 2*count + ceil(count/2) + ceil(tags/8) + digit_constants + digit_payload
    return Counter(
        packets=count, all_zero=int(np.count_nonzero(zero)),
        logical_head_zero=int(np.count_nonzero(zero_head)),
        logical_tail_zero=int(np.count_nonzero(zero_tail)),
        head_nonzero_for_zero=int(np.count_nonzero(extra_zero_issue[0])),
        head_constant=int(np.count_nonzero(flat_head)),
        tail_constant=int(np.count_nonzero(flat_tail)),
        descriptor_bits=tags, conditional_descriptor_bits=conditional_tags,
        grouped_descriptor_bits=grouped_tags,
        fallbacks=int(np.count_nonzero(descriptor < 0)),
        aliases=aliases, encoded_high_bytes=count*head_bytes,
        live_products=int(np.sum(active, dtype=np.int64)),
        wide_zero_issues=weighted(~zero), full_zero_issues=split,
        canonical_zero_issues=canonical, both_live_on_nonzero=weighted(both_active & ~zero),
        wide_constant_issues=weighted(~flat),
        full_constant_issues=weighted(~flat_head)+weighted(~flat_tail),
        wide_constants_needing_vector=weighted(flat & ~zero),
        full_constants_needing_vector=weighted(flat_head & ~zero_head)+weighted(flat_tail & ~zero_tail),
        wide_uniform_stream=wide_uniform_stream, split_uniform_stream=split_uniform_stream,
        conditional_uniform_stream=split_uniform_stream-ceil(tags/8)+ceil(conditional_tags/8),
        grouped_uniform_stream=split_uniform_stream-ceil(tags/8)+ceil(grouped_tags/8),
        both_variable=weighted(~flat_head & ~flat_tail),
        wide_nonconstant_packets=wide_variable,
        head_only_variable_packets=int(np.count_nonzero(~flat_head & flat_tail)),
        tail_only_variable_packets=int(np.count_nonzero(flat_head & ~flat_tail)),
        wide_values_byte=256*int(np.count_nonzero(~zero)),
        split_values_byte=head_bytes*int(np.count_nonzero(~zero_head))
                         +tail_bytes*int(np.count_nonzero(~zero_tail)),
        canonical_values_byte=head_bytes*int(np.count_nonzero(~zero_head & ~zero))
                            +tail_bytes*int(np.count_nonzero(~zero_tail & ~zero)),
    )


def audit_archive():
    records = []
    evidence = read_files(ARCHIVE)
    for item in load_ledger()['operators']:
        if not item['layer'].endswith('.conv1.conv'):
            continue
        number = item['operator']
        for route in ('direct-im2col', 'spatial-f2'):
            relative = f'{CAPTURE}/operator{number:03d}-{route}-operands.npz'
            path = checked_file(ARCHIVE, relative, evidence)
            with np.load(path, allow_pickle=False) as archive:
                codes = archive['codes']
                lhs = archive['lhs_nonzero']
                live = archive['rhs_nonzero']
            assert codes.ndim == 4 and codes.shape[-1] == 256
            assert np.array_equal(lhs, np.any(codes, axis=-1))
            profiles = {}
            for width in WIDTHS:
                for mode in MODES:
                    work = Counter()
                    for data, rhs in zip(codes, live, strict=True):
                        high, low, descriptor = digits(data, mode, width)
                        assert np.array_equal(high+low,data)
                        work.update(shape_counts(data, high, low, rhs.sum(axis=-1)[None,:], width, mode, descriptor))
                    profiles[f'{width}/{mode}'] = dict(work)
            records.append(dict(operator=number, route=route, profiles=profiles))
    assert len(records) == 40
    return records


def constant_dot(weights, source, impulse):
    if np.min(source) == np.max(source):
        return impulse*int(source[0])
    return weights @ source


def audit_map(case, source_powers, weight_exp):
    spans = packets(case)
    rhs, matrix = decode_rhs(case, spans, weight_exp)
    upper = prepare(matrix, ()).spectral_upper
    support = [weights.sum(axis=1, dtype=np.int32) for weights, _ in rhs]
    strength = [float(np.sum(matrix[:,lo:hi]**2)) for lo,hi in spans]
    assert all(np.max(np.abs(value)) <= 256*127 for value in support)
    records = []
    for index, (raw, power) in enumerate(zip(case.inputs, source_powers, strict=True)):
        codes, steps = source_codes(raw, spans, power)
        original = np.ldexp(np.asarray(raw, dtype=float), -power)
        bias = np.ldexp(case.bias, -weight_exp-power)
        full = [weights @ q for (weights, _), q in zip(rhs,codes,strict=True)]
        scales = [w_step*step for (_, w_step), step in zip(rhs,steps,strict=True)]
        wide = accumulate(full, scales, bias)
        wide_source = np.concatenate([q*step for q,step in zip(codes,steps,strict=True)])
        fixed = matrix @ original + bias
        for width in WIDTHS:
            for mode in MODES:
                base, tail, narrow = [], [], []
                tags = Counter()
                constant_head = constant_tail = offset_only = 0
                for q, (weight,_), impulse, step in zip(codes,rhs,support,steps,strict=True):
                    high, low, desc = digits(q,mode,width)
                    assert np.array_equal(high+low,q)
                    if mode == 'midrise':
                        physical = high - (1 << (7-width))
                        computed = constant_dot(weight, physical, impulse) + (1 << (7-width))*impulse
                        assert np.array_equal(computed,weight@high)
                        offset_only += int(not np.any(physical) and np.any(computed))
                    constant_head += int(np.min(high) == np.max(high))
                    constant_tail += int(np.min(low) == np.max(low))
                    base.append(constant_dot(weight, high, impulse))
                    tail.append(constant_dot(weight, low, impulse))
                    narrow.extend(high*step)
                    tags[int(desc)] += 1
                combined = [p+r for p,r in zip(base,tail,strict=True)]
                assert all(np.array_equal(a,b) for a,b in zip(combined,full,strict=True))
                assert np.array_equal(accumulate(combined,scales,bias).view(np.uint32),wide.view(np.uint32))
                candidate = accumulate(base,scales,bias)
                narrow = np.asarray(narrow)
                relative,bound,_ = metrics(candidate, fixed, original, narrow, bias, matrix,
                                            upper, base, scales)
                savings = (original-narrow)**2 - (original-wide_source)**2
                chosen = max(range(len(spans)),
                             key=lambda i: strength[i]*float(np.sum(savings[spans[i][0]:spans[i][1]])))
                lo, hi = spans[chosen]
                repaired = narrow.copy()
                repaired[lo:hi] = wide_source[lo:hi]
                one = base.copy()
                one[chosen] = combined[chosen]
                observed = accumulate(one,scales,bias)
                one_relative, one_bound, _ = metrics(observed, fixed, original, repaired, bias, matrix,
                                                    upper, one, scales)
                records.append(dict(domain=case.domain, route=case.route, row=index, width=width, mode=mode,
                                    words=len(wide), relative=relative, bound=bound,
                                    one_relative=one_relative, one_bound=one_bound,
                                    head_constant=constant_head, tail_constant=constant_tail,
                                    offset_only=offset_only, descriptors=dict(tags)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    archived = audit_archive()
    verified = []
    temporal = iter(wan(outputs=256))
    for direct, winograd in zip(temporal, temporal, strict=True):
        assert direct.identity == winograd.identity
        exponent = frexp(max(float(np.max(np.abs(c.weights))) for c in (direct,winograd)))[1]
        powers = [max(1,max(map(abs,a)),max(map(abs,b))).bit_length()
                  for a,b in zip(direct.inputs,winograd.inputs,strict=True)]
        for case in (direct,winograd):
            verified.extend(audit_map(case,powers,exponent))
    matrix = next(gemm())
    powers = [max(1,max(map(abs,row))).bit_length() for row in matrix.inputs]
    verified.extend(audit_map(matrix,powers,frexp(float(np.max(np.abs(matrix.weights))))[1]))
    assert len(verified) == 720
    args.output.mkdir(parents=True,exist_ok=True)
    result = dict(controls=checked, archived=archived, verified=verified)
    (args.output/'report.json.gz').write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))


if __name__ == '__main__':
    main()
