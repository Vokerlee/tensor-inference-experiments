"""Independent exact-IEEE, Decimal-exp, response and incremental-cache replay.

No candidate, native producer, NumPy or Torch imports. Rational IEEE primitives
are reused from the immutable earlier audit; all source bindings are replayed.
"""

import argparse
import base64
from bisect import bisect_right
from collections import Counter
import copy
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache, cmp_to_key
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import sys

from audit_packing_comparison import bf16_word, power, rounded

U, ETA = F(1, 2**24), F(1, 2**150)
SCALE = 0x3db504f3


def encoded(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {str(k): encoded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encoded(v) for v in value]
    return value


def words(text, width=4):
    data = base64.b64decode(text, validate=True)
    assert len(data) % width == 0
    return list(struct.unpack('<' + ('I' if width == 4 else 'H') * (len(data) // width), data))


@lru_cache(maxsize=131072)
def value(word):
    assert (word & 0x7f800000) != 0x7f800000
    return F(struct.unpack('<f', struct.pack('<I', word))[0])


def w32(x):
    return struct.unpack('<I', struct.pack('<f', float(rounded(x))))[0]


def binary(a, b, operation):
    x, y = value(a), value(b)
    if operation == 'mul':
        return ((a ^ b) & 0x80000000) if not x or not y else w32(x * y)
    if operation == 'sub':
        return binary(a, b ^ 0x80000000, 'add')
    if operation == 'div':
        assert y
        return ((a ^ b) & 0x80000000) if not x else w32(x / y)
    if operation == 'max':
        return a if x >= y else b
    result = x + y
    return (0x80000000 if not x and not y and a & b & 0x80000000 else 0) if not result else w32(result)


@lru_cache(maxsize=4096)
def exponential(word):
    x = value(word)
    assert -64 <= x <= 0
    answers = []
    for precision in (80, 120):
        with localcontext() as c:
            c.prec = 160
            decimal_x = Decimal(x.numerator) / Decimal(x.denominator)
            assert F(decimal_x) == x
            c.prec = precision
            y = decimal_x.exp()
            c.prec = 160
            ulp = Decimal(1).scaleb(y.adjusted() - precision + 1)
            low, high = F(y - ulp), F(y + ulp)
        lo, hi = w32(low), w32(high)
        assert lo == hi
        answers.append(lo)
    assert answers[0] == answers[1]
    return answers[0]


BOOK = [F(bits & 7) * power(-17) if bits < 8 else F(8 + (bits & 7)) * power((bits >> 3) - 18)
        for bits in range(121)]
MID = [(a + b) / 2 for a, b in zip(BOOK, BOOK[1:])]
OWNERS = [(i + 1) % 2 == 0 for i in range(120)]
CAP = min(b / a for a, b in zip(MID, MID[1:]))
IDENTITY = sha256(json.dumps(encoded([BOOK, OWNERS]), separators=(',', ':')).encode()).hexdigest()


def quantize(x):
    assert x >= 0
    k = bisect_right(MID, x)
    if k and x == MID[k - 1] and not OWNERS[k - 1]:
        k -= 1
    return BOOK[k]


def direct(weights, upper, k):
    return sum((max(abs(quantize(w / k) - quantize(w)), abs(quantize(min(upper, w * k)) - quantize(w)))
                for w in weights), F(0))


def check_profile(record):
    weights, upper = list(map(F, record['weights'])), F(record['upper'])
    assert weights and upper > 0 and all(0 <= w <= upper for w in weights)
    assert record['identity'] == IDENTITY and F(record['cap']) == CAP
    assert list(map(F, record['codes'])) == list(map(quantize, weights))
    actual = [[(F(t), phase, F(delta), i) for t, phase, delta, i in events] for events in record['coordinate_events']]
    assert len(actual) == len(weights)
    # Inspect ALL codebook midpoints and response jumps, not the candidate's neighbor formulas.
    for i, w in enumerate(weights):
        critical = set()
        if w:
            for b in MID:
                for t in (b / w, w / b):
                    if 1 <= t < CAP:
                        critical.add(t)
        thresholds = sorted(critical)
        expected = {}
        current = F(0)
        for index, t in enumerate(thresholds):
            at = direct([w], upper, t)
            after = direct([w], upper, (t + (thresholds[index + 1] if index + 1 < len(thresholds) else CAP)) / 2)
            if at > current:
                expected[(t, 0)] = at - current
            if after > at:
                expected[(t, 1)] = after - at
            assert at >= current and after >= at
            current = after
        combined = {}
        for t, phase, delta, source in actual[i]:
            assert source == i and phase in (0, 1) and delta > 0 and 1 <= t < CAP
            combined[(t, phase)] = combined.get((t, phase), F(0)) + delta
        assert combined == expected and len(actual[i]) <= 2
    unsorted = [event for row in actual for event in row]
    count = 0
    def compare(a, b):
        nonlocal count
        count += 1
        return (a[:2] > b[:2]) - (a[:2] < b[:2])
    ordered = sorted(unsorted, key=cmp_to_key(compare))
    assert [(F(t), phase, F(delta), i) for t, phase, delta, i in record['events']] == ordered
    assert record['sort_comparisons'] == count
    prefix, total = [F(0)], F(0)
    buckets = [F(0)] * 32
    width = (CAP - 1) / 32
    for t, _, increment, _ in ordered:
        total += increment
        prefix.append(total)
        buckets[min(31, int((t - 1) // width))] += increment
    assert list(map(F, record['prefix'])) == prefix and F(record['bucket_width']) == width
    total, bucket_prefix = F(0), []
    for x in buckets:
        total += x
        bucket_prefix.append(total)
    assert list(map(F, record['bucket_prefix'])) == bucket_prefix
    return weights, upper, ordered, prefix, bucket_prefix


def check_response(record, k, result, bucketed=False):
    if not 1 <= k < CAP:
        assert result is None
        return
    weights, upper = list(map(F, record['weights'])), F(record['upper'])
    exact = direct(weights, upper, k)
    if bucketed:
        index = min(31, int((k - 1) // ((CAP - 1) / 32)))
        assert F(result[0]) == F(record['bucket_prefix'][index]) >= exact and result[1] == 1
    else:
        events = [(F(t), phase, F(delta), i) for t, phase, delta, i in record['events']]
        expected = sum((delta for t, phase, delta, _ in events if t < k or t == k and phase == 0), F(0))
        assert F(result[0]) == expected == exact
        assert 0 <= result[1] <= (len(events) + 1).bit_length()


def check_local(rows):
    expected = [[w] for w in BOOK] + [[F(0)], [F(1)]]
    triplets = []
    for i, b in enumerate(MID):
        bits = w32(b)
        triple = [value(bits + delta) for delta in (-1, 0, 1)]
        expected.extend([[x] for x in triple])
        if i in (0, 60, 119):
            triplets += triple
    expected += [triplets] + [[b * F(99, 100), b] for b in MID[:2]]
    assert len(rows) == len(expected) == 486
    combinations, queries = 0, 0
    for index, (row, inputs) in enumerate(zip(rows, expected, strict=True)):
        upper = F(1) if index < 484 else MID[index - 484]
        assert list(map(F, row['weights'])) == inputs and F(row['upper']) == upper
        check_profile(row['profile'])
        assert row['profile']['weights'] == row['weights'] and F(row['profile']['upper']) == upper
        observed = set()
        for q in row['queries']:
            k = F(q['multiplier'])
            assert k not in observed
            observed.add(k)
            check_response(row['profile'], k, q['result'])
            check_response(row['profile'], k, q['bucketed'], True)
            if 1 <= k < CAP:
                assert F(q['direct']) == direct(inputs, upper, k)
                if 'combination_distances' in q:
                    pairs = [(quantize(w / k), quantize(min(upper, k * w))) for w in inputs]
                    assert q['endpoint_codes'] == encoded(pairs)
                    distances = [sum((abs(pair[bit] - quantize(w)) for pair, bit, w in zip(pairs, bits, inputs, strict=True)), F(0))
                                 for bits in product((0, 1), repeat=len(inputs))]
                    assert list(map(F, q['combination_distances'])) == distances
                    assert max(distances) == F(q['direct'])
                    combinations += len(distances)
            queries += 1
        assert {F(1), (1 + CAP) / 2, CAP, CAP + F(1, 100)} <= observed
    return queries, combinations


def tree_check(data, leaves, operation='add'):
    n, offset, level = len(leaves), 0, list(leaves)
    assert len(data) == 2 * n - 1 and data[:n] == level
    while n > 1:
        following = [binary(a, b, operation) for a, b in zip(level[::2], level[1::2], strict=True)]
        offset += n
        n //= 2
        assert data[offset:offset + n] == following
        level = following
    assert all((w & 0x7fffffff) == 0 or w & 0x7f800000 for w in data)
    return level[0]


def unpack_native(record):
    result = {k: words(record[k]) for k in ('qk', 'pv', 'scores', 'maxima', 'shifts', 'raw', 'decoded')}
    assert len(result['qk']) == 256 * 255 and len(result['pv']) == 128 * 511
    assert all(len(result[k]) == 256 for k in ('scores', 'shifts', 'raw', 'decoded'))
    assert len(result['maxima']) == 511
    result['denominators'] = {m: words(record['denominators'][m]) for m in ('raw', 'matched')}
    result['outputs'] = {m: words(record['outputs'][m]) for m in ('raw', 'matched')}
    result['stored'] = record['stored']
    return result


def check_outputs(n):
    for mode in ('raw', 'matched'):
        denominator = n['denominators'][mode][-1]
        expected = [binary(n['pv'][j * 511 + 510], denominator, 'div') for j in range(128)]
        assert n['outputs'][mode] == expected
        assert n['stored'][mode] == [bf16_word(value(w)) for w in expected]


def expected_inputs(inputs):
    assert inputs['shape'] == [8, 128, 256, 128] and inputs['scale_word'] == SCALE
    q0 = [bf16_word(F((-1 if h % 2 else 1) * (32 + (7 * h) % 17), 512)) for h in range(128)]
    queries = [q0, q0.copy()]
    for positions in ([0], range(0, 128, 16), range(0, 128, 4), range(128)):
        row = q0.copy()
        for h in positions:
            row[h] += -1 if row[h] & 0x8000 else 1
        queries.append(row)
    queries += [[bf16_word(2 * value(w << 16)) for w in q0], [w ^ 0x8000 for w in q0]]
    keys = [[bf16_word(F((17 * t + 13 * h + (t * h) % 19) % 65 - 32, 16)) for h in range(128)] for t in range(256)]
    values = [[bf16_word(F(256 + (11 * t + 7 * j + (t * j) % 13) % 17 - 8, 32)) for j in range(128)] for t in range(256)]
    for key, matrix in (('queries', queries), ('keys', keys), ('values', values)):
        assert words(inputs[key], 2) == [w for row in matrix for w in row]
    return queries, keys, values


def check_native(rows, queries, keys, values):
    assert len(rows) == 8
    parsed = []
    for i, row in enumerate(rows):
        n = unpack_native(row)
        scores = []
        for t in range(256):
            leaves = [binary(a << 16, b << 16, 'mul') for a, b in zip(queries[i], keys[t], strict=True)]
            assert all(value(w) == value(a << 16) * value(b << 16) for w, a, b in zip(leaves, queries[i], keys[t], strict=True))
            root = tree_check(n['qk'][t * 255:(t + 1) * 255], leaves)
            scores.append(binary(root, SCALE, 'mul'))
        assert n['scores'] == scores
        maximum = tree_check(n['maxima'], scores, 'max')
        assert n['shifts'] == [binary(w, maximum, 'sub') for w in scores]
        assert n['raw'] == [exponential(w) for w in n['shifts']]
        assert n['decoded'] == [w32(quantize(value(w))) for w in n['raw']]
        assert all(w == bf16_word(value(w)) << 16 for w in n['decoded'])
        for j in range(128):
            leaves = [binary(n['decoded'][t], values[t][j] << 16, 'mul') for t in range(256)]
            assert all(value(w) == value(n['decoded'][t]) * value(values[t][j] << 16) for t, w in enumerate(leaves))
            tree_check(n['pv'][j * 511:(j + 1) * 511], leaves)
        for mode, source in (('raw', n['raw']), ('matched', n['decoded'])):
            tree_check(n['denominators'][mode], source)
        check_outputs(n)
        parsed.append(n)
    return parsed


def expected_mask(anchor, target, dirty, operation, count):
    size, offset = (len(anchor) + 1) // 2, 0
    addresses = set(dirty)
    count['cache_leaf_writes'] += len(dirty)
    count['cache_reads'] += len(dirty)
    count['cache_comparisons'] += len(dirty)
    changes = {i for i in dirty if target[i] != anchor[i]}
    while size > 1:
        next_offset = offset + size
        parents = {i // 2 for i in changes}
        count['add' if operation == 'add' else 'maximum'] += len(parents)
        count['cache_reads'] += 3 * len(parents)
        count['cache_comparisons'] += len(parents)
        count['cache_node_writes'] += len(parents)
        addresses |= {next_offset + i for i in parents}
        changes = {i for i in parents if target[next_offset + i] != anchor[next_offset + i]}
        offset, size = next_offset, size // 2
    raw = bytearray((len(anchor) + 7) // 8)
    for address in addresses:
        raw[address // 8] |= 1 << (address % 8)
    return dict(mask=base64.b64encode(raw).decode(), updated_nodes=len(addresses))


def check_cache(rows, native, queries):
    assert len(rows) == 8
    a = native[0]
    for i, cache in enumerate(rows):
        target = native[i]
        changes = [h for h in range(128) if queries[i][h] != queries[0][h]]
        assert cache['outputs'] == target['outputs']
        if not changes:
            assert cache == dict(duplicate=True, common_work={'query_word_comparisons': 128},
                                 model_work={'raw': {}, 'matched': {}}, qk=[], pv=[], denominator={}, outputs=target['outputs'])
            continue
        work = Counter(query_word_comparisons=128, cache_vector_copy_words=768, control_comparisons=769)
        qk = []
        for t in range(256):
            old, new = a['qk'][t * 255:(t + 1) * 255], target['qk'][t * 255:(t + 1) * 255]
            qk.append(expected_mask(old, new, changes, 'add', work))
            work['multiply'] += len(changes)
            work['operand_reads'] += 2 * len(changes)
            work['scale_multiply'] += old[-1] != new[-1]
        changed_scores = [t for t in range(256) if a['scores'][t] != target['scores'][t]]
        maximum = expected_mask(a['maxima'], target['maxima'], changed_scores, 'max', work)
        dirty_exp = list(range(256)) if a['maxima'][-1] != target['maxima'][-1] else changed_scores
        for t in dirty_exp:
            work['subtract'] += 1
            work['control_comparisons'] += 1
            if a['shifts'][t] != target['shifts'][t]:
                work['exponential'] += 1
                work['control_comparisons'] += 1
                work['codec'] += a['raw'][t] != target['raw'][t]
        changed_codes = [t for t in range(256) if a['decoded'][t] != target['decoded'][t]]
        pv = []
        for j in range(128):
            pv.append(expected_mask(a['pv'][j * 511:(j + 1) * 511], target['pv'][j * 511:(j + 1) * 511], changed_codes, 'add', work))
            work['multiply'] += len(changed_codes)
            work['operand_reads'] += 2 * len(changed_codes)
        modes, denominators = {}, {}
        for mode, source in (('raw', 'raw'), ('matched', 'decoded')):
            local = Counter(control_comparisons=256)
            changed = [t for t in range(256) if a[source][t] != target[source][t]]
            denominators[mode] = expected_mask(a['denominators'][mode], target['denominators'][mode], changed, 'add', local)
            for j in range(128):
                old, new = a['pv'][j * 511 + 510], target['pv'][j * 511 + 510]
                local['control_comparisons'] += 1 + (old == new)
                if old != new or a['denominators'][mode][-1] != target['denominators'][mode][-1]:
                    local['divide'] += 1
                    local['control_comparisons'] += 1
                    local['bf16_cast'] += a['outputs'][mode][j] != target['outputs'][mode][j]
            modes[mode] = {k: v for k, v in local.items() if v}
        # Counter may retain explicit zeros; compare semantically, then validate masks.
        assert Counter(cache['common_work']) == work and all(Counter(cache['model_work'][m]) == Counter(modes[m]) for m in modes)
        assert cache['qk'] == qk and cache['pv'] == pv and cache['maximum'] == maximum and cache['denominator'] == denominators
        assert cache['code_changes'] == changed_codes and cache['exponent_indices'] == dirty_exp
        assert cache['qk_overlay_words_verified'] == sum(m['updated_nodes'] for m in qk)


def g(depth):
    return depth * U / (1 - depth * U)


def least_bit(x):
    n = abs(x.numerator)
    return (n & -n).bit_length() - x.denominator.bit_length()


def check_statistics(stats, queries, keys, vals):
    k = [[value(w << 16) for w in row] for row in keys]
    v = [[value(w << 16) for w in row] for row in vals]
    maxabs = [max(abs(row[h]) for row in k) for h in range(128)]
    ranges = [max(row[h] for row in k) - min(row[h] for row in k) for h in range(128)]
    lo = [min(row[j] for row in v) for j in range(128)]
    hi = [max(row[j] for row in v) for j in range(128)]
    assert stats['maxabs'] == encoded(maxabs) and stats['ranges'] == encoded(ranges)
    assert stats['value_min'] == encoded(lo) and stats['value_max'] == encoded(hi)
    ek = min(least_bit(x) for row in k for x in row if x)
    ev = min(least_bit(x) for row in v for x in row if x)
    eb = min(least_bit(x) for x in BOOK if x)
    for i, query in enumerate(queries):
        q = [value(w << 16) for w in query]
        eq = min(least_bit(x) for x in q if x)
        amplitude = sum((abs(x) * a for x, a in zip(q, maxabs, strict=True)), F(0))
        quantum, nq = power(eq + ek), power(eb + ev)
        scaled = quantum * power(least_bit(value(SCALE)))
        bound = 256 * max(map(abs, lo + hi)) * (1 + g(8))
        checks = dict(qk_grid=quantum >= power(-126), scaled_grid=scaled >= power(-126),
                      qk_range=amplitude * (1 + g(7)) * max(F(1), value(SCALE)) < F((2**24 - 1) * 2**104, 4),
                      numerator_grid=nq >= power(-126), numerator_range=bound < F((2**24 - 1) * 2**104, 4),
                      division_grid=nq / (256 * (1 + g(8))) >= power(-126))
        assert stats['guards'][i] == encoded(dict(query_lsb=eq, key_lsb=ek, value_lsb=ev, book_lsb=eb,
                     quantum=quantum, scaled_quantum=scaled, numerator_quantum=nq, numerator_bound=bound,
                     checks=checks, passed=all(checks.values())))
    assert stats['source_entries_visited'] == 66560 and stats['statistic_reduction_scalar_upper_bound'] == 16 * 66560
    return maxabs, ranges, lo, hi


def bound_for(q, q0, maxabs, ranges):
    def stats(x):
        a = sum((abs(t) * m for t, m in zip(x, maxabs, strict=True)), F(0))
        c = value(SCALE) * (g(7) + U * (1 + g(7))) * a
        width = value(SCALE) * sum((abs(t) * r for t, r in zip(x, ranges, strict=True)), F(0)) + 2 * c
        return c, width
    c, width = stats(q)
    c0, width0 = stats(q0)
    r = value(SCALE) * sum((abs(a - b) * t for a, b, t in zip(q, q0, ranges, strict=True)), F(0))
    r += 2 * (c + c0) + U * (width + width0) + 2 * ETA
    valid = r < 1 and (1 + U) * max(width, width0) + ETA <= 64
    return dict(radius=r, score_error=c, anchor_score_error=c0, score_width=width, anchor_score_width=width0,
                domain=valid, multiplier=(1 + U) / ((1 - U) * (1 - r)) if valid else None)


def check_trace(t, i, queries, native, stats, profile):
    maxabs, ranges, lows, highs = stats
    b = bound_for([value(w << 16) for w in queries[i]], [value(w << 16) for w in queries[0]], maxabs, ranges)
    b['normal_guard'] = True
    assert t['source_bound'] == encoded(b) and t['query'] == i and t['duplicate'] == (queries[i] == queries[0])
    if not b['domain']:
        assert t['status'] == 'source-domain-abstain'
        return
    k = b['multiplier']
    old = [value(w) for w in native[0]['raw']]
    assert all(w / k <= value(x) <= min(F(1), k * w) for w, x in zip(old, native[i]['raw'], strict=True))
    maxima = [max(old[:128]), max(old[128:])]
    packets = dict(maxima=maxima, interval=[sum(quantize(w / k) > 0 for w in maxima), sum(quantize(min(F(1), w * k)) > 0 for w in maxima)], packet=128)
    assert t['packets'] == encoded(packets)
    actual_active = sum(any(native[i]['decoded'][j] & 0x7fffffff for j in range(start, start + 128)) for start in (0, 128))
    assert packets['interval'][0] <= actual_active <= packets['interval'][1]
    check_response(profile, k, t['response'])
    check_response(profile, k, t['bucketed_response'], True)
    if k >= CAP:
        assert t['status'] == 'profile-cap-abstain'
        return
    assert t['status'] == 'profile-admitted'
    d0, s0 = sum(old, F(0)), sum(map(quantize, old), F(0))
    eps = (1 + U) * (1 + g(8)) / (1 - g(8)) - 1
    for mode in ('raw', 'matched'):
        for kind, response in (('exact', t['response']), ('bucketed', t['bucketed_response'])):
            amount = F(response[0])
            c = t['certificates'][mode][kind]
            assert F(c['mass_raw']) == d0 and F(c['mass_stored']) == s0
            assert c['exact_codes'] == (mode == 'matched' and amount == 0)
            assert len(c['coordinates']) == 128
            for j, coord in enumerate(c['coordinates']):
                center = value(native[0]['outputs'][mode][j])
                a = max(abs(lows[j]), abs(highs[j]))
                if mode == 'matched':
                    radius = (highs[j] - lows[j]) * min(F(1), amount / s0) + 2 * a * eps
                else:
                    radius = k * a * amount / d0 + abs(center) * (k - 1) + k * s0 * a * eps / d0 + k * (s0 + amount) * a * eps / d0
                interval = [center - radius, center + radius]
                images = list(map(bf16_word, interval))
                anchor = bf16_word(center)
                assert coord == encoded(dict(interval=interval, rounded=images, anchor=anchor,
                                             accepted=images[0] == images[1] == anchor))
                assert interval[0] <= value(native[i]['outputs'][mode][j]) <= interval[1]
            assert c['accepted'] == (c['exact_codes'] or all(x['accepted'] for x in c['coordinates']))
            if c['accepted']:
                assert native[i]['stored'][mode] == native[0]['stored'][mode]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    folder = parser.parse_args().directory
    load = lambda name: json.loads((folder / (name + '.json')).read_text())
    book = load('book')
    assert book == encoded(dict(values=BOOK, owners=OWNERS, midpoints=MID, cap=CAP, identity=IDENTITY, scale=256))
    local = load('local')
    local_queries, combinations = check_local(local)
    inputs = load('inputs')
    queries, keys, values = expected_inputs(inputs)
    native_rows = load('native')
    native = check_native(native_rows, queries, keys, values)
    cache = load('cache')
    check_cache(cache, native, queries)
    statistics = load('statistics')
    stats = check_statistics(statistics, queries, keys, values)
    profile = load('profile')
    check_profile(profile)
    assert profile['weights'] == encoded([value(w) for w in native[0]['raw']]) and F(profile['upper']) == 1
    traces = load('traces')
    assert len(traces) == 8
    for i, t in enumerate(traces):
        check_trace(t, i, queries, native, stats, profile)
        assert t['preparation'] == dict(source_statistics=16 * 66560,
               global_sort_comparator_calls=profile['sort_comparisons'], coordinate_sort_comparison_upper_bound=512,
               profile_codec_lookups=512, event_prefix_additions=len(profile['events']),
               profile_scalar_operation_upper_bound=65536, bucket_initializations=32,
               bucket_event_updates=len(profile['events']), bucket_prefix_additions=32, profile_event_upper_bound=512)
        assert t['query_work_upper'] == dict(bound_scalar_operations=8192, certificate_scalar_operations_per_model=12288)
        if t['status'] == 'profile-admitted':
            assert t['direct_endpoint_codec_lookups'] == 512
    def reject(function, argument):
        try:
            function(argument)
        except (AssertionError, KeyError, ValueError, IndexError, ZeroDivisionError):
            return
        raise AssertionError('Corruption accepted')
    altered = copy.deepcopy(next(row['profile'] for row in local if row['profile']['events']))
    altered['events'][0][1] ^= 1
    reject(check_profile, altered)
    altered = copy.deepcopy(profile)
    index = next(i for i, x in enumerate(altered['bucket_prefix']) if F(x))
    altered['bucket_prefix'][index] = str(F(altered['bucket_prefix'][index]) / 2)
    reject(check_profile, altered)
    altered = copy.deepcopy(traces[0])
    altered['source_bound']['multiplier'] = str(F(altered['source_bound']['multiplier']) / 2)
    reject(lambda t: check_trace(t, 0, queries, native, stats, profile), altered)
    altered = copy.deepcopy(native[0])
    altered['outputs']['raw'][0] ^= 1
    reject(check_outputs, altered)
    altered = copy.deepcopy(profile)
    altered['identity'] = 'changed-book-or-scale'
    reject(check_profile, altered)
    altered = copy.deepcopy(traces[0])
    altered['packets']['packet'] = 64
    reject(lambda t: check_trace(t, 0, queries, native, stats, profile), altered)
    report = load('report')
    assert report['local_cases'] == 486 and report['source_queries'] == 8 and report['full_native_operand_words'] == 66560
    assert report['scalar_control_queries'] == local_queries and report['profile_events'] == len(profile['events'])
    cache_words = sum(len(native[0][k]) for k in ('qk', 'pv', 'maxima', 'scores', 'shifts', 'raw', 'decoded'))
    cache_words += sum(map(len, native[0]['denominators'].values()))
    assert report['native_cache_serialized_word_bytes'] == 4 * (cache_words + 256) + 2 * 256
    assert report['full_native_work_per_query_per_model'] == dict(multiply=65536, add=65407, maximum=255,
            scale_multiply=256, subtract=256, exponential=256, codec=256, divide=128, bf16_cast=128)
    assert report['prepared_memory'] == dict(anchor_weight_scalars=256, anchor_code_scalars=256,
            anchor_output_scalars_per_model=128, key_statistic_scalars=256, value_statistic_scalars=256,
            event_records=len(profile['events']), prefix_scalars=len(profile['events']) + 1,
            bucket_prefix_scalars=32, packet_max_scalars=2)
    assert report['controls'] == dict(direct_endpoint_codec_lookups_per_query=512,
            packet_max_codec_lookups_per_query=4, packet_max_comparisons_preparation=254,
            static_ungated_numerical_observations=0, qk_panels=2, pv_panels=2,
            ones_column_N129_panels=2, ordinary_N128_panels=1)
    accepted = {mode: {kind: [t['query'] for t in traces if t.get('certificates', {}).get(mode, {}).get(kind, {}).get('accepted')]
                       for kind in ('exact', 'bucketed')} for mode in ('raw', 'matched')}
    assert report['accepted'] == accepted
    audit = dict(passed=True, local_cases=486, local_queries=local_queries, endpoint_combinations=combinations,
                 source_queries=8, source_words=66560, qk_products=262144, pv_products=262144,
                 exponential_inputs=2048, distinct_exponential_checks=exponential.cache_info().currsize,
                 native_cache_queries=8, profile_events=len(profile['events']), accepted=accepted,
                 nonidentical_accepted={m: {k: [i for i in ids if i >= 2] for k, ids in kinds.items()} for m, kinds in accepted.items()},
                 domain_abstentions=sum(t['status'] == 'source-domain-abstain' for t in traces),
                 cap_abstentions=sum(t['status'] == 'profile-cap-abstain' for t in traces),
                 corruption_rejections=['event-tie', 'later-bucket', 'source-ratio', 'receiver-word', 'book-scale-identity', 'packet-identity'],
                 forbidden_imports={name: name in sys.modules for name in ('prepared_probability', 'prepared_probability_native',
                                    'probe_prepared_probability', 'directed_packing', 'numpy', 'torch')})
    assert not any(audit['forbidden_imports'].values())
    (folder / 'audit.json').write_text(json.dumps(audit, separators=(',', ':')) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
