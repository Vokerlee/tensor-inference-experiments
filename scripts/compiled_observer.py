"""Compile one fixed sufficient receiver predicate and evaluate a finite guard.

This is a declared FP32 graph, not device code or an optimal filter compiler.
Exact preparation and all epoch/source-domain obligations remain explicit.
"""

from collections import Counter
from fractions import Fraction as F
import math

from directed_packing import from_bf16, from_word32, word32
from prepared_probability import accumulation_allowance, bf16_fraction, gamma

U, ETA = F(1, 2**24), F(1, 2**150)
SCALE = F(from_word32(0x3db504f3))
LARGEST = F((2**24 - 1) * 2**104)


def scalar(word):
    return F(from_word32(word))


def ceil_positive(x):
    x = F(x)
    if not 0 <= x <= LARGEST:
        raise ValueError('Finite nonnegative prepared constant required')
    code = word32(float(x))
    while scalar(code) < x:
        code += 1
    while code and scalar(code - 1) >= x:
        code -= 1
    return code


def floor_word(x):
    x = F(x)
    if x < 0:
        return ceil_positive(-x) | 0x80000000
    code = ceil_positive(x)
    return code - (scalar(code) > x)


def pieces(profile, bucketed=False):
    cap = F(profile['cap'])
    if bucketed:
        width = F(profile['bucket_width'])
        points = [1 + i * width for i in range(len(profile['bucket_prefix']))] + [cap]
        def response(k, after):
            return F(profile['bucket_prefix'][min(len(points) - 2, int((k - 1) // width))])
    else:
        events = [(F(t), phase, F(delta)) for t, phase, delta, _ in profile['events']]
        points = list(dict.fromkeys([F(1)] + [t for t, _, _ in events] + [cap]))
        changes = {}
        for t, phase, delta in events:
            changes.setdefault(t, [F(0), F(0)])[phase] += delta
        amounts, running = {}, F(0)
        for t in points[:-1]:
            closed, opened = changes.get(t, (F(0), F(0)))
            at_point = running + closed
            running = at_point + opened
            amounts[t] = at_point, running
        def response(k, after):
            return amounts[k][int(after)]
    result = []
    for low, high in zip(points, points[1:]):
        result.append(dict(kind='point', low=low, high=low, amount=response(low, False)))
        result.append(dict(kind='open', low=low, high=high, amount=response(low, True)))
    return result


def cell(center):
    center = F(center)
    code = bf16_fraction(center)
    if not 0 < code < 0x7f7f:
        raise ValueError('Positive receiver cell with finite adjacent codes required')
    middle = F(from_bf16(code))
    left = (F(from_bf16(code - 1)) + middle) / 2
    right = (middle + F(from_bf16(code + 1))) / 2
    return dict(center=center, code=code, left=left, right=right,
                margin=min(center - left, right - center), closed=code % 2 == 0)


def limit_for(rows, amount, mode, stored_mass, eps):
    if mode == 'matched':
        if amount == 0:
            return dict(constant=True)
        for row in rows:
            radius = row['width'] * min(F(1), amount / stored_mass) + 2 * row['amplitude'] * eps
            if radius > row['margin'] or radius == row['margin'] and not row['closed']:
                return dict(constant=False)
        return dict(constant=True)
    limits = [(row['margin'] + abs(row['center'])) / (row['alpha'] * amount + row['beta'])
              for row in rows if row['alpha'] * amount + row['beta']]
    if not limits:
        return dict(constant=True)
    limit = min(limits)
    closed = all(row['closed'] for row in rows if row['alpha'] * amount + row['beta'] and
                 (row['margin'] + abs(row['center'])) / (row['alpha'] * amount + row['beta']) == limit)
    return dict(limit=limit, closed=closed)


def at(limit, k):
    if 'constant' in limit:
        return limit['constant']
    return k < limit['limit'] or k == limit['limit'] and limit['closed']


def compile_certificate(profile, centers, lows, highs, mode, bucketed=False):
    if mode not in ('raw', 'matched'):
        raise ValueError('Declared normalizer required')
    raw_mass = sum(map(F, profile['weights']), F(0))
    stored_mass = sum(map(F, profile['codes']), F(0))
    if min(raw_mass, stored_mass) <= 0:
        raise ValueError('Positive masses required')
    eps = accumulation_allowance()
    rows = []
    for center, low, high in zip(centers, lows, highs, strict=True):
        row = cell(center)
        low, high = F(low), F(high)
        if high < low:
            raise ValueError('Ordered value extrema required')
        amplitude = max(abs(low), abs(high))
        row.update(width=high - low, amplitude=amplitude,
                   alpha=amplitude * (1 + eps) / raw_mass,
                   beta=abs(F(center)) + 2 * amplitude * eps * stored_mass / raw_mass)
        rows.append(row)
    if not rows:
        raise ValueError('Nonempty receiver required')
    regions = pieces(profile, bucketed)
    for region in regions:
        region['predicate'] = limit_for(rows, region['amount'], mode, stored_mass, eps)
    cut = dict(empty=False, value=F(profile['cap']), closed=False)
    for region in regions:
        lo, hi, bound = region['low'], region['high'], region['predicate']
        if region['kind'] == 'point':
            if not at(bound, lo):
                cut = dict(empty=lo == 1, value=lo, closed=False)
                break
        elif bound.get('constant') is False or 'limit' in bound and bound['limit'] <= lo:
            cut = dict(empty=False, value=lo, closed=True)
            break
        elif 'limit' in bound and bound['limit'] < hi:
            cut = dict(empty=False, value=bound['limit'], closed=bound['closed'])
            break
    return dict(mode=mode, bucketed=bucketed, identity=profile['identity'], cap=F(profile['cap']),
                raw_mass=raw_mass, stored_mass=stored_mass, eps=eps, coordinates=rows, regions=regions, cut=cut,
                preparation=dict(receiver_coordinates=len(rows), region_count=len(regions),
                                 coordinate_region_upper=len(rows) * len(regions),
                                 profile_event_count=len(profile['events']), new_sort_comparisons=0,
                                 coordinate_scalar_operation_upper=96 * len(rows) * len(regions)))


def cut_accept(compiled, k):
    k = F(k)
    c = compiled['cut']
    return not c['empty'] and 1 <= k < compiled['cap'] and (k < c['value'] or k == c['value'] and c['closed'])


def prepare_service(compiled, anchor, stats, epoch):
    q0 = [F(from_bf16(w)) for w in anchor]
    maximum, ranges = list(map(F, stats['maxabs'])), list(map(F, stats['ranges']))
    assert len(q0) == len(maximum) == len(ranges) == 128
    c_a = SCALE * (gamma(7) + U * (1 + gamma(7)))
    c0 = c_a * sum((abs(q) * a for q, a in zip(q0, maximum, strict=True)), F(0))
    key_width = SCALE * sum((abs(q) * r for q, r in zip(q0, ranges, strict=True)), F(0))
    w0 = key_width + 2 * c0
    r0 = (2 + 2 * U) * c0 + U * key_width + 2 * ETA
    d = [SCALE * r for r in ranges]
    b = [(2 + 2 * U) * c_a * a + U * SCALE * r for a, r in zip(maximum, ranges, strict=True)]
    cut = compiled['cut']
    theta = 1 - (1 + U) / ((1 - U) * cut['value'])
    constants = stats['guards'][0]
    constant_guards = {name: constants['checks'][name] for name in ('numerator_grid', 'numerator_range', 'division_grid')}
    guards = dict(nonempty=not cut['empty'], threshold=0 <= theta < 1,
                  exp_range=(1 + U) * (w0 + max(F(0), theta)) + ETA <= 64,
                  qk_range=max(F(0), theta) / (2 * c_a) * (1 + gamma(7)) * max(F(1), SCALE) < LARGEST / 4,
                  **constant_guards)
    d_words = [ceil_positive(x / (1 - U)) for x in d]
    e_words = list(map(ceil_positive, b))
    r_word = ceil_positive(r0 + ETA * sum(map(scalar, d_words), F(0)))
    rho = 512 * ETA / (1 - 10 * U)
    threshold_word = floor_word((1 - gamma(10)) * theta - rho)
    return dict(epoch=epoch, anchor=anchor, cut=cut, theta=theta, guards=guards, enabled=all(guards.values()),
                c_a=c_a, c0=c0, w0=w0, r0=r0, d=d, b=b, D=d_words, E=e_words, R0=r_word,
                rho=rho, threshold=threshold_word, closed=cut['closed'], key_lsb=constants['key_lsb'],
                scale_lsb=-27, preparation=dict(coefficient_upper_rounds=257, threshold_lower_rounds=1,
                    source_statistic_scalar_upper=stats['statistic_reduction_scalar_upper_bound']),
                runtime_memory=dict(coefficient_fp32_bytes=1024, anchor_bf16_bytes=256,
                    constant_fp32_bytes=8, epoch_fields=len(epoch), extra_grid_exponents=2))


def minimum_lsb(words):
    exponents = []
    for word in words:
        exp, tail = (word >> 7) & 255, word & 127
        if exp == 255:
            return None, False
        mantissa = tail if exp == 0 else tail + 128
        if mantissa:
            exponents.append((-133 if exp == 0 else exp - 134) + (mantissa & -mantissa).bit_length() - 1)
    return min(exponents) if exponents else None, True


def rounded_word(x):
    try:
        return word32(x)
    except OverflowError:
        return word32(math.copysign(math.inf, x))


def arithmetic_guard(service, query):
    work = Counter()
    trace = dict(differences=[], products=[], levels=[], final=None)
    def finish(stage, accepted=False):
        return dict(stage=stage, accepted=accepted, trace=trace, work=dict(work))
    if len(query) != len(service['anchor']) or len(query) != 128:
        return finish('shape-refuse')
    for q, old in zip(query, service['anchor'], strict=True):
        w = rounded_word(from_bf16(q) - from_bf16(old))
        trace['differences'].append(w)
        work['subtract'] += 1
        work['finite_checks'] += 1
        if not math.isfinite(from_word32(w)):
            return finish('difference-nonfinite')
    for i, (q, z) in enumerate(zip(query, trace['differences'], strict=True)):
        for coefficient, source in ((service['D'][i], from_word32(z)), (service['E'][i], from_bf16(q))):
            w = rounded_word(from_word32(coefficient) * abs(source))
            trace['products'].append(w)
            work['absolute'] += 1
            work['multiply'] += 1
            work['finite_checks'] += 1
            if not math.isfinite(from_word32(w)):
                return finish('product-nonfinite')
    level = trace['products']
    while len(level) > 1:
        following = []
        trace['levels'].append(following)
        for a, b in zip(level[::2], level[1::2], strict=True):
            w = rounded_word(from_word32(a) + from_word32(b))
            following.append(w)
            work['add'] += 1
            work['finite_checks'] += 1
            if not math.isfinite(from_word32(w)):
                return finish('sum-nonfinite')
        level = following
    trace['final'] = rounded_word(from_word32(level[0]) + from_word32(service['R0']))
    work['add'] += 1
    work['finite_checks'] += 1
    if not math.isfinite(from_word32(trace['final'])):
        return finish('sum-nonfinite')
    value, threshold = from_word32(trace['final']), from_word32(service['threshold'])
    work['threshold_comparisons'] += 1
    return finish('compared', value <= threshold if service['closed'] else value < threshold)


def evaluate_service(service, query, epoch):
    work = dict(epoch_field_comparisons=len(service['epoch']), query_word_inspections=0)
    if epoch != service['epoch']:
        return dict(stage='epoch-refuse', accepted=False, work=work)
    if not service['enabled']:
        return dict(stage='preparation-refuse', accepted=False, work=work)
    minimum, finite = minimum_lsb(query)
    work['query_word_inspections'] = len(query)
    if not finite or minimum is None:
        return dict(stage='input-refuse', accepted=False, work=work)
    work['grid_comparisons'] = 2
    if minimum + service['key_lsb'] < -126 or minimum + service['key_lsb'] + service['scale_lsb'] < -126:
        return dict(stage='grid-refuse', accepted=False, work=work)
    result = arithmetic_guard(service, query)
    result['source_work'] = work
    return result
