"""Independent rational native source, ABI and explicit-plan comparison audit.

Only immutable rational IEEE primitives are reused. No new candidate/producer,
Geometry, NumPy or Torch import. Full scalar aliases and matrix trace bindings
are checked; hosted verification resources are not device performance.
"""

import argparse
import copy
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import struct
import sys

from audit_packing_comparison import bf16_word, floor_log, integer_rne, power, rounded

EPS = [0, F(1, 512), F(1, 256), F(1, 128), F(1, 4)]
CODECS, FILLERS = ['symmetric8', 'zero-point8'], ['ones', 'zeros']


def word32(value):
    return struct.unpack('<I', struct.pack('<f', float(value)))[0]


def value16(word):
    return F(struct.unpack('<f', struct.pack('<I', word << 16))[0])


def native(codec, filler, phases):
    source = [v for u in phases for v in ([F(255, 4) if u else F(127, 2)] +
                                        [F(1) if filler == 'ones' else F(0)] * 255)]
    limit = 127 if codec == 'symmetric8' else 255
    quotient = rounded(max(source) / limit, 53, -1022, 1023)
    step = rounded(quotient)
    if step < quotient:
        step += power(floor_log(step) - 23)
    center = 0 if codec == 'symmetric8' else 128
    unsigned = [integer_rne(rounded(x / step)) for x in source]
    if center:
        unsigned = [max(0, min(255, q)) for q in unsigned]
    codes = [q - center for q in unsigned]
    original = list(map(bf16_word, source))
    decoded = [bf16_word(rounded((q + center) * step)) for q in codes]
    error = max(abs(value16(a) - value16(b)) for a, b in zip(original, decoded, strict=True))
    return dict(codec=codec, filler=filler, phases=list(phases), source_words=original,
                codes=codes, decoded_words=decoded, step_word=word32(step), error=float(error))


def identifier(codec, filler, phases):
    return codec + '/' + filler + '/' + ''.join(map(str, phases))


def check_native(rows):
    expected = {}
    for codec, filler in product(CODECS, FILLERS):
        for size in (1, 2):
            for phases in product((0, 1), repeat=size):
                expected[identifier(codec, filler, phases)] = native(codec, filler, phases)
    assert len(rows) == len(expected) == 24
    assert {row['id']: row['native'] for row in rows} == expected
    return expected


def check_records(rows, table):
    assert len(rows) == 120
    indexed = {}
    for row in rows:
        key = (row['native'], row['epsilon'])
        assert key not in indexed and key[0] in table and key[1] in range(5)
        n, eps = table[key[0]], EPS[key[1]]
        r = row['record']
        failed = F(n['error']) > eps
        mode = 1 if failed else (0 if n['codec'] == 'symmetric8' else 2)
        values = n['source_words'] if failed else n['codes']
        step = F(1) if failed else F(struct.unpack('<f', struct.pack('<I', n['step_word']))[0])
        raw = struct.pack('<Bf11x', mode, float(step)) + struct.pack('<' + ('H' if failed else 'b') * len(values), *values)
        final = n['source_words'] if failed else n['decoded_words']
        assert r == dict(failed=failed, mode=mode, bytes=len(raw), record_hex=raw.hex(), final_words=final)
        assert len(raw) % 16 == 0 and raw[5:16] == bytes(11)
        # Replay the stored payload/scale independently, including explicit mode2 center.
        stored_mode, stored_float = struct.unpack('<Bf', raw[:5])
        stored = F(stored_float)
        payload = struct.unpack('<' + ('H' if stored_mode == 1 else 'b') * len(values), raw[16:])
        replay = list(payload) if stored_mode == 1 else [bf16_word(rounded(stored * (q + (128 if stored_mode == 2 else 0)))) for q in payload]
        assert replay == final
        assert max(abs(value16(a) - value16(b)) for a, b in zip(replay, n['source_words'], strict=True)) <= eps
        if eps == 0:
            assert replay == n['source_words']
        indexed[key] = r
    assert set(indexed) == {(name, e) for name in table for e in range(5)}
    return indexed


def check_geometry(g):
    items = []
    for row in range(2):
        for column in range(2):
            scalar = [((row + dy) * 4 + column + dx) * 256 + ch
                      for dy in range(3) for dx in range(3) for ch in range(256)]
            for position, start in enumerate(range(0, len(scalar), 512)):
                words = scalar[start:start + 512]
                cells = list(dict.fromkeys(word // 256 for word in words))
                natives = list(dict.fromkeys(word // 128 for word in words))
                items.append(dict(window=2 * row + column, position=position, cells=cells, native_cells=natives))
    plans = [[dict(window=i['window'], position=i['position'], merge=(i['window'], i['position']) in selection)
              for i in items] for selection in ({(0, 3), (2, 1), (3, 1)}, {(1, 2)})]
    assert g == dict(occurrences=items, plans=plans, source_count=16)
    return items, plans


def reference_profile(items, plans, records, codec, filler, epsilon, phases):
    totals, actions = [0, 0], []
    for k, item in enumerate(items):
        values = [phases[i] for i in item['cells']]
        row = []
        for side in (0, 1):
            groups = [values] if plans[side][k]['merge'] or len(values) == 1 else [[u] for u in values]
            totals[side] += sum(records[(identifier(codec, filler, group), epsilon)]['bytes'] for group in groups)
            row.append(groups)
        actions.append(row)
    return dict(bytes=totals, difference=totals[0] - totals[1], actions=actions)


def check_comparison(c, items, plans, records):
    codec, filler, e = c['codec'], c['filler'], c['epsilon']
    assert codec in CODECS and filler in FILLERS and e in range(5)
    assert c['id'] == f'{codec}/{filler}/{e}'
    def evaluate(phases):
        return reference_profile(items, plans, records, codec, filler, e, phases)['difference']
    origin = [0] * 16
    constant = evaluate(origin)
    singles, unary, pairs = [], [], []
    for i in range(16):
        phases = origin.copy()
        phases[i] = 1
        value = evaluate(phases)
        singles.append(value)
        if value != constant:
            unary.append([i, value - constant])
    for i in range(16):
        for j in range(i + 1, 16):
            phases = origin.copy()
            phases[i] = phases[j] = 1
            weight = evaluate(phases) - singles[i] - singles[j] + constant
            if weight:
                pairs.append([i, j, weight])
    bounds = [0, 0]
    for k, item in enumerate(items):
        differences = []
        for bits in product((0, 1), repeat=len(item['cells'])):
            values = []
            for side in (0, 1):
                groups = [bits] if plans[side][k]['merge'] or len(bits) == 1 else [(u,) for u in bits]
                values.append(sum(records[(identifier(codec, filler, group), e)]['bytes'] for group in groups))
            differences.append(values[0] - values[1])
        bounds[0] += min(differences)
        bounds[1] += max(differences)
    compiled = dict(constant=constant, unary=unary, pairs=pairs, independent=bounds)
    assert c['compiled'] == compiled
    support = sorted({i for i, _ in unary} | {i for a, b, _ in pairs for i in (a, b)})
    assert set(support) <= {6, 7, 8, 9}
    # Quadraticity follows from admitted at-most-two distinct cells per occurrence.
    values = []
    for bits in product((0, 1), repeat=4):
        phases = origin.copy()
        for i, bit in zip((6, 7, 8, 9), bits, strict=True):
            phases[i] = bit
        value = evaluate(phases)
        assert value == constant + sum(w * phases[i] for i, w in unary) + sum(w * phases[i] * phases[j] for i, j, w in pairs)
        values.append(value)
    exact = c['exact']
    interval = [min(values), max(values)]
    assert exact['support'] == support and exact['interval'] == interval
    assert exact['independent_endpoints_attained'] == [a == b for a, b in zip(interval, bounds, strict=True)]
    for witness, value in zip(exact['witnesses'], interval, strict=True):
        assert len(witness) == 16 and all(type(u) is int and u in (0, 1) for u in witness)
        assert evaluate(witness) == value


def check_matrix(m):
    assert m['shape'] == [16, 128, 256]
    x = [[bf16_word(F(127, 2)) if k == 0 else bf16_word(F(1)) if k == 4 else 0 for k in range(128)] for _ in range(16)]
    x[9][1:4] = [bf16_word(F(1, 8)), bf16_word(power(-19)), bf16_word(power(-19))]
    weights = {}
    for filler in FILLERS:
        weights[filler] = [[bf16_word(F(1)) if (j == 0 and k < 4) or (j > 0 and k == 4 and filler == 'ones') else 0
                            for j in range(256)] for k in range(128)]
    assert m['x_words'] == x and m['weights'] == weights
    identities = set()
    for index, record in enumerate(m['traces']):
        row, column, order = record['row_words'], record['column_words'], record['order']
        assert record['id'] == index and order in ('H', 'L') and len(row) == len(column) == 128
        identity = (tuple(row), tuple(column), order)
        assert identity not in identities
        identities.add(identity)
        p = [rounded(value16(a) * value16(b)) for a, b in zip(row, column, strict=True)]
        partials = []
        if order == 'H':
            while len(p) > 1:
                p = [rounded(p[i] + p[i + 1]) for i in range(0, len(p), 2)]
                partials.append(list(map(word32, p)))
            result = p[0]
        else:
            result = p[0]
            for v in p[1:]:
                result = rounded(result + v)
                partials.append(word32(result))
        expected = dict(products=[word32(rounded(value16(a) * value16(b))) for a, b in zip(row, column, strict=True)],
                        partials=partials, output_word=word32(result), bf16_word=bf16_word(result))
        assert record['trace'] == expected
    assert len(m['traces']) == len(identities) == 12
    sources = {}
    for source in m['sources']:
        filler, order = source['filler'], source['order']
        key = filler + '/' + order
        assert key == source['id'] and key not in sources
        assert len(source['bindings']) == len(source['output_words']) == len(source['bf16_words']) == 4096
        for i in range(16):
            for j in range(256):
                index = 256 * i + j
                record = m['traces'][source['bindings'][index]]
                assert record['row_words'] == x[i]
                assert record['column_words'] == [weights[filler][k][j] for k in range(128)]
                assert record['order'] == order
                assert source['output_words'][index] == record['trace']['output_word']
                assert source['bf16_words'][index] == record['trace']['bf16_word']
                wanted = (bf16_word(F(255, 4)) if i == 9 and order == 'H' else bf16_word(F(127, 2))) if j == 0 else bf16_word(F(filler == 'ones'))
                assert source['bf16_words'][index] == wanted
        expected_phases = [int(i == 9 and order == 'H') for i in range(16)]
        assert source['phases'] == expected_phases
        expected_output = F(509, 8) + (power(-18) if order == 'H' else 0)
        assert source['output_words'][9 * 256] == word32(expected_output)
        sources[key] = source
    assert set(sources) == {f + '/' + o for f in FILLERS for o in ('H', 'L')}
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    load = lambda name: json.loads((directory / (name + '.json')).read_text())
    inputs, report = load('inputs'), load('report')
    assert inputs == dict(geometry=[4, 4, 256, 256], epsilons=list(map(float, EPS)), codecs=CODECS, fillers=FILLERS,
                          source_variables=[6, 7, 8, 9], record_header='<Bf11x', source_words=[0x427e, 0x427f])
    native_rows, record_rows, geometry, matrix = (load(n) for n in ('native', 'records', 'geometry', 'matrix'))
    table = check_native(native_rows)
    records = check_records(record_rows, table)
    items, plans = check_geometry(geometry)
    sources = check_matrix(matrix)
    comparisons = load('comparisons')
    assert len(comparisons) == 20
    by_case = {c['id']: c for c in comparisons}
    assert len(by_case) == 20
    for c in comparisons:
        check_comparison(c, items, plans, records)
    expected_keys = {(c['id'], 'cube/' + ''.join(map(str, bits))) for c in comparisons for bits in product((0, 1), repeat=4)}
    expected_keys |= {(c['id'], 'matrix/' + source) for c in comparisons for source, s in sources.items() if s['filler'] == c['filler']}
    seen, bound_profiles = set(), {}
    for trace in load('traces'):
        key = (trace['case'], trace['source'])
        assert key in expected_keys and key not in seen
        seen.add(key)
        c, source = by_case[trace['case']], trace['source']
        if source.startswith('cube/'):
            phases = [0] * 16
            for i, u in zip((6, 7, 8, 9), source[5:], strict=True):
                phases[i] = int(u)
        else:
            s = sources[source[7:]]
            assert s['filler'] == c['filler']
            phases = s['phases']
            # Bind every source BF16 word to the native local table, not just phases.
            for i in range(16):
                assert s['bf16_words'][i * 256:(i + 1) * 256] == table[identifier(c['codec'], c['filler'], [phases[i]])]['source_words']
        assert trace['phases'] == phases
        expected = reference_profile(items, plans, records, c['codec'], c['filler'], c['epsilon'], phases)
        assert trace['profile'] == expected
        if source.startswith('matrix/'):
            bound_profiles[key] = expected['bytes']
    assert seen == expected_keys and len(seen) == 360
    def reject(function, value):
        try:
            function(value)
        except (AssertionError, KeyError, ValueError, IndexError, struct.error):
            return
        raise AssertionError('Corruption accepted')
    altered = copy.deepcopy(geometry)
    altered['occurrences'][0]['cells'][0] = 15
    reject(check_geometry, altered)
    altered = copy.deepcopy(geometry)
    altered['plans'][0][0]['merge'] = True
    reject(check_geometry, altered)
    altered = copy.deepcopy(native_rows)
    altered[0]['native']['decoded_words'][0] ^= 1
    reject(check_native, altered)
    altered = copy.deepcopy(record_rows)
    altered[0]['record']['record_hex'] = '00' + altered[0]['record']['record_hex'][2:]
    if altered == record_rows:
        altered[0]['record']['record_hex'] = 'ff' + altered[0]['record']['record_hex'][2:]
    reject(lambda rows: check_records(rows, table), altered)
    altered = copy.deepcopy(matrix)
    altered['sources'][0]['output_words'][0] ^= 1
    reject(check_matrix, altered)
    altered = copy.deepcopy(comparisons[0])
    altered['compiled']['constant'] += 1
    reject(lambda c: check_comparison(c, items, plans, records), altered)
    summary = []
    for c in comparisons:
        h = bound_profiles[(c['id'], 'matrix/' + c['filler'] + '/H')]
        l = bound_profiles[(c['id'], 'matrix/' + c['filler'] + '/L')]
        summary.append(dict(case=c['id'], H=h, L=l, H_difference=h[0] - h[1], L_difference=l[0] - l[1],
                            reversed=(h[0] - h[1]) * (l[0] - l[1]) < 0,
                            independent=c['compiled']['independent'], exact=c['exact']['interval']))
    assert (report['local_cases'], report['records'], report['occurrences'], report['comparisons'], report['traces']) == (24, 120, 20, 20, 360)
    assert (report['cube_profiles'], report['matrix_profiles'], report['matrix_sources'], report['unique_reductions'], report['operand_words']) == (320, 40, 4, 12, 67584)
    audit = dict(passed=True, local_cases=24, records=120, source_occurrences=20, comparisons=20,
                 cube_profiles=320, matrix_profiles=40, source_bindings=16384, operand_words=67584,
                 unique_reductions=12, unique_products=1536, unique_additions=1524,
                 corruptions_rejected=['source-alias', 'plan-action', 'native-decode', 'record-byte', 'producer-output', 'comparison-coefficient'],
                 forbidden_imports={name: name in sys.modules for name in
                                    ('directed_packing', 'probe_directed_packing', 'packing_comparison', 'finite_window_feeder', 'numpy', 'torch')},
                 matrix_contrasts=summary)
    assert not any(audit['forbidden_imports'].values())
    (directory / 'audit.json').write_text(json.dumps(audit, separators=(',', ':')) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
