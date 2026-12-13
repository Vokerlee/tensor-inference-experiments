"""Independent interval-union, rational-IEEE and causal source-service audit.

Reuses immutable earlier IEEE primitives and native evidence explicitly; imports
neither new compiler nor producer. Does not replay old native GEMMs or exp.
"""

import argparse
from collections import Counter
import copy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import zipfile

from audit_prepared_probability import (binary, bf16_word, least_bit, quantize,
                                        rounded, value, words)

ROOT = Path(__file__).resolve().parents[1]
OLD = 'reports/statistics/2026-12-13-prepared-probability/evidence.zip'
SHA = '2c1d82f2861817e563398dcf3e1f174df4c9f55d62a60ed892fee6828e525668'
U, ETA = F(1, 2**24), F(1, 2**150)
LARGEST = F((2**24 - 1) * 2**104)


def encoded(x):
    if isinstance(x, F):
        return str(x)
    if isinstance(x, dict):
        return {k: encoded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [encoded(v) for v in x]
    return x


def prior(expected=SHA):
    data = (ROOT / OLD).read_bytes()
    assert sha256(data).hexdigest() == expected
    with zipfile.ZipFile(ROOT / OLD) as z:
        return {Path(n).stem: json.loads(z.read(n)) for n in z.namelist()}


def g(h):
    return h * U / (1 - h * U)


def w32(x):
    if abs(x) >= LARGEST + 2**103:
        return 0x7f800000 | (0x80000000 if x < 0 else 0)
    return struct.unpack('<I', struct.pack('<f', float(rounded(x))))[0]


def ceil_word(x):
    x = F(x)
    assert 0 <= x <= LARGEST
    w = w32(x)
    return w + (value(w) < x)


def down_word(x):
    if x < 0:
        return ceil_word(-x) | 0x80000000
    w = w32(x)
    return w - (value(w) > x)


def amount(profile, k, bucketed):
    if bucketed:
        index = int((k - 1) // F(profile['bucket_width']))
        return F(profile['bucket_prefix'][index])
    return sum((max(abs(quantize(F(w) / k) - quantize(F(w))),
                    abs(quantize(min(F(1), F(w) * k)) - quantize(F(w)))) for w in profile['weights']), F(0))


def coordinate_data(old, mode):
    eps = (1 + U) * (1 + g(8)) / (1 - g(8)) - 1
    s = sum(map(F, old['profile']['codes']), F(0))
    d = sum(map(F, old['profile']['weights']), F(0))
    rows = []
    for w, lo, hi in zip(words(old['native'][0]['outputs'][mode]), old['statistics']['value_min'], old['statistics']['value_max'], strict=True):
        c, lo, hi = value(w), F(lo), F(hi)
        b = bf16_word(c)
        left, right = (value((b - 1) << 16) + value(b << 16)) / 2, (value((b + 1) << 16) + value(b << 16)) / 2
        a = max(abs(lo), abs(hi))
        rows.append(dict(center=c, code=b, left=left, right=right, margin=min(c - left, right - c),
            closed=b % 2 == 0, width=hi - lo, amplitude=a, alpha=a * (1 + eps) / d,
            beta=abs(c) + 2 * a * eps * s / d))
    return rows, s, d, eps


def direct(rows, s, d, eps, mode, k, b):
    if mode == 'matched' and b == 0:
        return True
    for row in rows:
        c, a = row['center'], row['amplitude']
        radius = row['width'] * min(F(1), b / s) + 2 * a * eps if mode == 'matched' else (
            k * a * b / d + abs(c) * (k - 1) + k * s * a * eps / d + k * (s + b) * a * eps / d)
        if bf16_word(c - radius) != row['code'] or bf16_word(c + radius) != row['code']:
            return False
    return True


def check_plan(plan, old, mode, bucketed):
    profile, cap = old['profile'], F(old['profile']['cap'])
    rows, s, d, eps = coordinate_data(old, mode)
    assert plan['mode'] == mode and plan['bucketed'] == bucketed and plan['identity'] == profile['identity']
    assert F(plan['cap']) == cap and F(plan['raw_mass']) == d and F(plan['stored_mass']) == s and F(plan['eps']) == eps
    assert plan['coordinates'] == encoded(rows)
    points = ([1 + j * F(profile['bucket_width']) for j in range(32)] + [cap] if bucketed else
              sorted({F(1), cap} | {F(e[0]) for e in profile['events']}))
    expected, components = [], []
    for lo, hi in zip(points, points[1:]):
        expected += [('point', lo, lo, amount(profile, lo, bucketed)),
                     ('open', lo, hi, amount(profile, (lo + hi) / 2, bucketed))]
    assert len(plan['regions']) == len(expected)
    for p, (kind, lo, hi, b) in zip(plan['regions'], expected, strict=True):
        assert p['kind'] == kind and F(p['low']) == lo and F(p['high']) == hi and F(p['amount']) == b
        if mode == 'matched':
            accept = b == 0 or all((row['width'] * min(F(1), b / s) + 2 * row['amplitude'] * eps < row['margin'] or
                row['width'] * min(F(1), b / s) + 2 * row['amplitude'] * eps == row['margin'] and row['closed']) for row in rows)
            predicate = dict(constant=accept)
        else:
            limits = [((row['margin'] + abs(row['center'])) / (row['alpha'] * b + row['beta']), row['closed'])
                      for row in rows if row['alpha'] * b + row['beta']]
            if limits:
                boundary = min(x for x, _ in limits)
                predicate = dict(limit=boundary, closed=all(c for x, c in limits if x == boundary))
            else:
                predicate = dict(constant=True)
        assert p['predicate'] == encoded(predicate)
        # Build every admitted component independently, then union; do not copy
        # the candidate's first-failed-piece stopping algorithm.
        if kind == 'point':
            if direct(rows, s, d, eps, mode, lo, b):
                components.append([lo, lo, True, True])
        elif predicate.get('constant') is True:
            components.append([lo, hi, False, False])
        elif 'limit' in predicate and predicate['limit'] > lo:
            upper = min(hi, predicate['limit'])
            components.append([lo, upper, False, upper < hi and predicate['closed']])
    union = []
    for lo, hi, lc, hc in components:
        if union and (lo < union[-1][1] or lo == union[-1][1] and (lc or union[-1][3])):
            previous = union[-1]
            if hi > previous[1]:
                previous[1], previous[3] = hi, hc
            elif hi == previous[1]:
                previous[3] |= hc
        else:
            union.append([lo, hi, lc, hc])
    assert len(union) <= 1
    if union:
        assert union[0][0] == 1 and union[0][2]
        cut = dict(empty=False, value=union[0][1], closed=union[0][3])
    else:
        cut = dict(empty=True, value=F(1), closed=False)
    assert plan['cut'] == encoded(cut)
    assert plan['preparation'] == dict(receiver_coordinates=128, region_count=len(expected),
        coordinate_region_upper=128 * len(expected), profile_event_count=256, new_sort_comparisons=0,
        coordinate_scalar_operation_upper=96 * 128 * len(expected))
    return rows, s, d, eps


def check_service(service, plan, old, anchor, epoch):
    scale = value(0x3db504f3)
    c_a = scale * (g(7) + U * (1 + g(7)))
    maximum, ranges = list(map(F, old['statistics']['maxabs'])), list(map(F, old['statistics']['ranges']))
    c0 = c_a * sum((abs(value(q << 16)) * a for q, a in zip(anchor, maximum, strict=True)), F(0))
    width = scale * sum((abs(value(q << 16)) * a for q, a in zip(anchor, ranges, strict=True)), F(0))
    r0 = (2 + 2 * U) * c0 + U * width + 2 * ETA
    d = [scale * r for r in ranges]
    b = [(2 + 2 * U) * c_a * a + U * scale * r for a, r in zip(maximum, ranges, strict=True)]
    cut = plan['cut']
    theta = 1 - (1 + U) / ((1 - U) * F(cut['value']))
    dw, ew = [ceil_word(x / (1 - U)) for x in d], list(map(ceil_word, b))
    rword = ceil_word(r0 + ETA * sum(map(value, dw), F(0)))
    rho = 512 * ETA / (1 - 10 * U)
    const = old['statistics']['guards'][0]
    guards = dict(nonempty=not cut['empty'], threshold=0 <= theta < 1,
        exp_range=(1 + U) * (width + 2 * c0 + max(F(0), theta)) + ETA <= 64,
        qk_range=max(F(0), theta) / (2 * c_a) * (1 + g(7)) * max(F(1), scale) < LARGEST / 4,
        **{k: const['checks'][k] for k in ('numerator_grid', 'numerator_range', 'division_grid')})
    expected = dict(epoch=epoch, anchor=anchor, cut=cut, theta=theta, guards=guards, enabled=all(guards.values()),
        c_a=c_a, c0=c0, w0=width + 2 * c0, r0=r0, d=d, b=b, D=dw, E=ew, R0=rword,
        rho=rho, threshold=down_word((1 - g(10)) * theta - rho), closed=cut['closed'], key_lsb=const['key_lsb'],
        scale_lsb=least_bit(scale), preparation=dict(coefficient_upper_rounds=257, threshold_lower_rounds=1,
            source_statistic_scalar_upper=16 * 66560), runtime_memory=dict(coefficient_fp32_bytes=1024,
            anchor_bf16_bytes=256, constant_fp32_bytes=8, epoch_fields=5, extra_grid_exponents=2))
    assert service == encoded(expected)


def check_arithmetic(result, service, query):
    work = Counter()
    trace = dict(differences=[], products=[], levels=[], final=None)
    def finish(stage, accepted=False):
        assert result == dict(stage=stage, accepted=accepted, trace=trace, work=dict(work))
    for q, q0 in zip(query, service['anchor'], strict=True):
        exact = value(q << 16) - value(q0 << 16)
        w = w32(exact)
        trace['differences'].append(w)
        work['subtract'] += 1
        work['finite_checks'] += 1
        if w & 0x7f800000 == 0x7f800000:
            finish('difference-nonfinite')
            return
    for i, (q, z) in enumerate(zip(query, trace['differences'], strict=True)):
        for coefficient, source in ((service['D'][i], value(z)), (service['E'][i], value(q << 16))):
            w = w32(value(coefficient) * abs(source))
            trace['products'].append(w)
            work['absolute'] += 1
            work['multiply'] += 1
            work['finite_checks'] += 1
            if w & 0x7f800000 == 0x7f800000:
                finish('product-nonfinite')
                return
    level = trace['products']
    while len(level) > 1:
        following = []
        trace['levels'].append(following)
        for a, b in zip(level[::2], level[1::2], strict=True):
            w = w32(value(a) + value(b))
            following.append(w)
            work['add'] += 1
            work['finite_checks'] += 1
            if w & 0x7f800000 == 0x7f800000:
                finish('sum-nonfinite')
                return
        level = following
    trace['final'] = w32(value(level[0]) + value(service['R0']))
    work['add'] += 1
    work['finite_checks'] += 1
    if trace['final'] & 0x7f800000 == 0x7f800000:
        finish('sum-nonfinite')
        return
    observed, threshold = value(trace['final']), value(service['threshold'])
    work['threshold_comparisons'] += 1
    finish('compared', observed <= threshold if service['closed'] else observed < threshold)
    t = value(service['R0']) + sum((value(a) * abs(value(z)) + value(b) * abs(value(q << 16))
        for a, b, q, z in zip(service['D'], service['E'], query, trace['differences'], strict=True)), F(0))
    assert abs(observed - t) <= g(10) * t + 512 * ETA / (1 - 10 * U)


def check_row(row, service, old, queries, key):
    i, query = row['query'], queries[row['query']]
    mode, kind = key.split('/')
    r = F(service['r0']) + sum((F(a) * abs(value(q << 16) - value(q0 << 16)) + F(b) * abs(value(q << 16))
        for a, b, q, q0 in zip(service['d'], service['b'], query, queries[0], strict=True)), F(0))
    assert r == F(row['exact_source_radius']) == F(old['traces'][i]['source_bound']['radius'])
    rational = bool(old['traces'][i].get('certificates', {}).get(mode, {}).get(kind, {}).get('accepted'))
    assert row['predicate'] == key and row['rational_accepted'] == rational
    result = row['filter']
    if not service['enabled']:
        assert result == dict(stage='preparation-refuse', accepted=False,
            work=dict(epoch_field_comparisons=5, query_word_inspections=0))
    else:
        eq = min(least_bit(value(q << 16)) for q in query if q & 0x7fff)
        source_work = dict(epoch_field_comparisons=5, query_word_inspections=128, grid_comparisons=2)
        if eq + service['key_lsb'] < -126 or eq + service['key_lsb'] + service['scale_lsb'] < -126:
            assert result == dict(stage='grid-refuse', accepted=False, work=source_work)
        else:
            assert result['source_work'] == source_work
            check_arithmetic({k: v for k, v in result.items() if k != 'source_work'}, service, query)
    if result['accepted']:
        assert rational and r <= F(service['theta'])
        if not service['closed']:
            assert r < F(service['theta'])
        assert old['native'][i]['stored'][mode] == old['native'][0]['stored'][mode]
    duplicate = query == queries[0]
    assert row['duplicate'] == duplicate and row['policy_accepted'] == (duplicate or result['accepted'])
    assert row['policy_executes_filter'] == (not duplicate)
    assert row['policy_work'] == dict(query_word_comparisons=128, reused_output_bf16_words=128 if row['policy_accepted'] else 0,
                                    duplicate_epoch_field_comparisons=5 if duplicate else 0)
    assert row['fallback'] == ({} if row['policy_accepted'] else dict(common=old['cache'][i]['common_work'], model=old['cache'][i]['model_work'][mode]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    folder = parser.parse_args().directory
    load = lambda name: json.loads((folder / (name + '.json')).read_text())
    old, source = prior(), load('source')
    assert source['sha256'] == SHA and source['path'] == OLD and not source['full_native_recomputed']
    assert source['shared_preparation'] == old['traces'][0]['preparation']
    assert old['audit']['passed'] and source['revision'] == old['report']['source_revision'] == '0be01f9ecd12cdbe6300582a2b34673fa39edcc5'
    q = words(old['inputs']['queries'], 2)
    queries = [q[i:i + 128] for i in range(0, len(q), 128)]
    plans, services, probes, rows = (load(n) for n in ('plans', 'services', 'probes', 'rows'))
    keys = ['raw/exact', 'raw/bucketed', 'matched/exact', 'matched/bucketed']
    assert list(plans) == list(services) == keys and len(rows) == 32
    probe_count = 0
    for key in keys:
        mode, kind = key.split('/')
        p, s = plans[key], services[key]
        coords, stored, raw, eps = check_plan(p, old, mode, kind == 'bucketed')
        check_service(s, p, old, queries[0], source['epoch'])
        expected_values = {F(1), F(p['cap']), F(p['cap']) + F(1, 100)}
        for region in p['regions']:
            lo, hi, lim = F(region['low']), F(region['high']), region['predicate']
            expected_values.add(lo)
            if lo < hi:
                expected_values.add((lo + hi) / 2)
                if 'limit' in lim and lo < F(lim['limit']) < hi:
                    root = F(lim['limit'])
                    expected_values.update((root, (lo + root) / 2, (root + hi) / 2))
        assert [F(r['multiplier']) for r in probes[key]] == sorted(expected_values)
        for probe in probes[key]:
            k, cut = F(probe['multiplier']), p['cut']
            valid = 1 <= k < F(p['cap'])
            b = amount(old['profile'], k, kind == 'bucketed') if valid else None
            accepted = direct(coords, stored, raw, eps, mode, k, b) if valid else False
            by_cut = valid and not cut['empty'] and (k < F(cut['value']) or k == F(cut['value']) and cut['closed'])
            assert probe == encoded(dict(multiplier=k, amount=b, accepted=accepted)) and accepted == by_cut
            probe_count += 1
        selected = [r for r in rows if r['predicate'] == key]
        assert [r['query'] for r in selected] == list(range(8))
        for row in selected:
            check_row(row, s, old, queries, key)
    controls = load('controls')
    assert [c['name'] for c in controls] == ['boundary', 'slack', 'underflow', 'structural-zero-refusal', 'overflow']
    for c, (query, anchor, d, theta) in zip(controls, (
            ([0x3c00] * 128, [0] * 128, F(1), F(1)),
            ([0x3c00] * 128, [0] * 128, F(1), F(2)),
            ([1] + [0] * 127, [0] * 128, F(1, 2), F(0)),
            ([0x3c00] * 128, [0] * 128, F(0), F(0)),
            ([0x7f7f] * 128, [0xff7f] * 128, F(1), F(1))), strict=True):
        assert c['query'] == query and F(c['theta']) == theta
        assert c['service'] == dict(anchor=anchor, D=[w32(d)] * 128, E=[0] * 128, R0=0,
            threshold=down_word((1 - g(10)) * theta - 512 * ETA / (1 - 10 * U)), closed=True)
        check_arithmetic(c['result'], c['service'], c['query'])
        if c['result']['accepted']:
            exact = value(c['service']['R0']) + sum((value(d) * abs(value(q << 16) - value(a << 16))
                for d, q, a in zip(c['service']['D'], c['query'], c['service']['anchor'], strict=True)), F(0))
            assert exact <= F(c['theta'])
    epochs = load('epochs')
    assert [e['field'] for e in epochs] == ['values', 'codec']
    for e in epochs:
        assert e['supplied_epoch'] != source['epoch']
        assert e['result'] == dict(stage='epoch-refuse', accepted=False, work=dict(epoch_field_comparisons=5, query_word_inspections=0))
    def reject(function):
        try:
            function()
        except (AssertionError, KeyError, ValueError, IndexError):
            return
        raise AssertionError('Corruption accepted')
    altered = copy.deepcopy(plans['matched/exact'])
    altered['cut']['closed'] = not altered['cut']['closed']
    reject(lambda: check_plan(altered, old, 'matched', False))
    for field in ('D', 'threshold', 'epoch'):
        bad = copy.deepcopy(services['matched/exact'])
        if field == 'D':
            bad[field][0] ^= 1
        elif field == 'threshold':
            bad[field] ^= 1
        else:
            bad[field]['values'] += 1
        reject(lambda: check_service(bad, plans['matched/exact'], old, queries[0], source['epoch']))
    bad = copy.deepcopy(controls[1]['result'])
    bad['trace']['final'] ^= 1
    reject(lambda: check_arithmetic(bad, controls[1]['service'], controls[1]['query']))
    reject(lambda: prior('changed-source-digest'))
    report = load('report')
    accepted = {k: [r['query'] for r in rows if r['predicate'] == k and r['filter']['accepted']] for k in keys}
    policies = {k: [r['query'] for r in rows if r['predicate'] == k and r['policy_accepted']] for k in keys}
    assert report['filter_accepted'] == accepted and report['policy_accepted'] == policies
    assert report['probe_counts'] == {k: len(v) for k, v in probes.items()} and report['predicates'] == 4 and report['rows'] == 32
    assert report['compiled_cuts'] == {k: v['cut'] for k, v in plans.items()}
    assert report['source_preparation_scalar_upper'] == 16 * 66560
    result = dict(passed=True, compiled_predicates=4, regions=sum(len(p['regions']) for p in plans.values()),
        receiver_coordinates=512, direct_probes=probe_count, query_rows=32, scalar_controls=5, epoch_refusals=2,
        filter_accepted=accepted, policy_accepted=policies, old_native_recomputed=False,
        old_source_sha256=SHA, corruption_rejections=['cut-ownership', 'source-coefficient', 'guard-threshold', 'epoch', 'observer-word', 'source-binding'],
        forbidden_imports={n: n in sys.modules for n in ('compiled_observer', 'probe_compiled_observer', 'prepared_probability', 'directed_packing', 'numpy', 'torch')})
    assert not any(result['forbidden_imports'].values())
    (folder / 'audit.json').write_text(json.dumps(result, separators=(',', ':')) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
