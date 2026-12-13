"""Independent common-refinement, native product and state-transition audit."""

import argparse
import base64
from bisect import bisect_left, bisect_right
import copy
from fractions import Fraction as F
from functools import lru_cache
import json
from pathlib import Path
import struct
import sys

from audit_prepared_probability import BOOK, MID, OWNERS, IDENTITY, bf16_word, power, rounded, value, words


def encoded(x):
    if isinstance(x, F):
        return str(x)
    if isinstance(x, dict):
        return {k: encoded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [encoded(v) for v in x]
    return x


def bytes_in(text):
    return base64.b64decode(text, validate=True)


def w32(x):
    return struct.unpack('<I', struct.pack('<f', float(rounded(x))))[0]


def quantize(x):
    i = bisect_right(MID, x)
    return i - (i > 0 and x == MID[i - 1] and not OWNERS[i - 1])


@lru_cache(maxsize=2)
def critical_points(ceiling):
    owners = {}
    for r in range(20):
        for midpoint, owner in zip(MID, OWNERS, strict=True):
            t = midpoint * 2**r
            if t < ceiling:
                assert owners.get(t, owner) == owner
                owners[t] = owner
            elif t == ceiling:
                assert not owner
    return sorted(owners), owners


def encode_ordered(x, critical, owners):
    k = bisect_left(critical, x)
    return k + (k < len(critical) and x == critical[k] and owners[x])


def expected_representatives():
    critical, _ = critical_points(2)
    ends = [F(0)] + critical + [F(2)]
    result = []
    for low, high in zip(ends, ends[1:]):
        midpoint = (low + high) / 2
        w = bf16_word(midpoint)
        assert value(w << 16) == midpoint
        result.append(w)
    return result


RTO_GRID = [F(j) * power(-19) for j in range(32)] + [F(m) * power(e - 5)
    for e in range(-14, 1) for m in range(32, 64)] + [F(2)]


def odd_value(x):
    i = bisect_left(RTO_GRID, x)
    if RTO_GRID[i] == x:
        return RTO_GRID[i]
    return RTO_GRID[i - 1] if (i - 1) % 2 else RTO_GRID[i]


def check_source(record, expected):
    assert words(record['words']) == expected
    critical, owners = critical_points(2)
    codes = bytes_in(record['code8'])
    odd = words(record['round_odd'], 2)
    assert len(codes) == len(odd) == len(expected)
    for w, c, o in zip(expected, codes, odd, strict=True):
        x = value(w)
        assert c == encode_ordered(x, critical, owners)
        assert value(o << 16) == odd_value(x)
    return codes, odd


def check_lookup(record):
    representatives = words(record['representatives'], 2)
    assert representatives == expected_representatives()
    transitions = bytes_in(record['transitions'])
    assert len(transitions) == 5120
    critical, owners = critical_points(2)
    for c, rep in enumerate(representatives):
        for r in range(20):
            product = value(rep << 16) * power(-r)
            assert transitions[c * 20 + r] == encode_ordered(product, critical, owners)
        assert transitions[c * 20] == c and transitions[c * 20 + 19] == 0
    for c in range(256):
        for r in range(20):
            for s in range(20):
                assert transitions[transitions[c * 20 + r] * 20 + s] == transitions[c * 20 + min(19, r + s)]
    assert words(record['round_odd_words'], 2) == [bf16_word(v) for v in RTO_GRID]
    return representatives, transitions


def check_matrix(record, sources):
    assert record['shape'] == [len(sources), 20]
    products, outputs = words(record['products']), bytes_in(record['outputs'])
    assert len(products) == len(outputs) == len(sources) * 20
    for i, source in enumerate(sources):
        x = value(source)
        for r in range(20):
            pos = i * 20 + r
            exact = x * power(-r)
            assert products[pos] == w32(exact)
            assert outputs[pos] == quantize(value(products[pos]))
    return products, outputs


def check_witness(record, low):
    assert record['low'] == low and record['high'] == low + 1
    x, y = value(low << 16), value((low + 1) << 16)
    a = w32(F(1)) if low == 0x3680 else w32(2 * power(-18) / (x + y))
    assert record['factor'] == a and 0 <= value(a) <= 1
    native = [w32(value(a) * z) for z in (x, y)]
    result = list(map(lambda w: quantize(value(w)), native))
    assert record['products'] == native and record['outputs'] == result and result[0] == 0 and result[1] > 0
    critical, owners = critical_points(2)
    assert record['codes8'] == [encode_ordered(z, critical, owners) for z in (x, y)]
    assert record['codes12'] == [max(0, low - 0x3680), low + 1 - 0x3680]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    load = lambda n: json.loads((directory / (n + '.json')).read_text())
    book = load('book')
    assert book['values'] == encoded(BOOK) and book['midpoints'] == encoded(MID) and book['owners'] == OWNERS
    assert book['identity'] == IDENTITY and book['ceilings'] == [1, 2] and book['exponents'] == list(range(20))
    assert words(book['factors']) == [w32(power(-r)) for r in range(20)]
    for ceiling, expected in ((1, 239), (2, 255)):
        critical, _ = critical_points(ceiling)
        assert len(critical) == expected and book['thresholds'][str(ceiling)] == encoded(critical)
    critical, owners = critical_points(2)
    source_words = dict(bf16=[w << 16 for w in range(0x4001)],
        fp32_boundary=sorted({0, w32(F(2))} | {w32(t) + d for t in critical for d in (-1, 0, 1)}))
    assert len(source_words['bf16']) == 16385 and len(source_words['fp32_boundary']) == 767
    sources, lookup, native = load('sources'), load('lookup'), load('native')
    codes, odd = {}, {}
    for name in source_words:
        codes[name], odd[name] = check_source(sources[name], source_words[name])
    representatives, transitions = check_lookup(lookup)
    _, rep_outputs = check_matrix(lookup['native'], [w << 16 for w in representatives])
    odd_words = words(lookup['round_odd_words'], 2)
    _, odd_outputs = check_matrix(lookup['round_odd_native'], [w << 16 for w in odd_words])
    odd_index = {w: i for i, w in enumerate(odd_words)}
    query_count = 0
    matrices = {}
    for name, src in source_words.items():
        products, outputs = check_matrix(native[name], src)
        matrices[name] = products, outputs
        for i, (c, o) in enumerate(zip(codes[name], odd[name], strict=True)):
            for r in range(20):
                observed = outputs[i * 20 + r]
                assert observed == rep_outputs[c * 20 + r] == odd_outputs[odd_index[o] * 20 + r]
                assert encode_ordered(value(products[i * 20 + r]), critical, owners) == transitions[c * 20 + r]
                query_count += 1
    c12 = words(sources['bf16']['code12'], 2)
    payload = bytes_in(sources['bf16']['payload12'])
    assert c12 == [max(0, w - 0x3680) for w in range(0x4001)]
    assert len(payload) == (12 * len(c12) + 7) // 8
    payload_integer = int.from_bytes(payload, 'little')
    assert [(payload_integer >> (12 * i)) & 4095 for i in range(len(c12))] == c12
    assert payload_integer >> (12 * len(c12)) == 0
    witnesses = load('witnesses')
    assert len(witnesses) == 2432
    for record, low in zip(witnesses, range(0x3680, 0x4000), strict=True):
        check_witness(record, low)
    report = load('report')
    assert report['bf16_sources'] == 16385 and report['fp32_boundary_sources'] == 767 and report['source_queries'] == query_count == 343040
    classes = {str(h): len({rep_outputs[c * 20:(c + 1) * 20] for c in range(240 if h == 1 else 256)}) for h in (1, 2)}
    assert classes == report['classes_dyadic'] == {'1': 240, '2': 256}
    assert report['classes_arbitrary_bf16'] == {'1': 2305, '2': 2433}
    assert report['round_odd_states'] == {'1': 481, '2': 513}
    assert len({c for c in codes['bf16'][:0x3f81]}) == 240 and len(set(codes['bf16'])) == 256
    assert len(set(odd['bf16'][:0x3f81])) == 481 and len(set(odd['bf16'])) == 513
    assert report['native_factor_witnesses'] == 2432 and report['transition_compositions'] == 102400
    assert report['payload_bytes'] == dict(bf16_source=32770, carrier8=16385, carrier12=24578,
        representative_table=512, transition_table=5120, native_K128_decoded_bf16=256,
        K128_carrier8=128, K128_carrier12=192, result_fp32_scalars=128, result_bytes=512)
    collision = report['ordinary_fp8_collision']
    a, b, r = collision['low'], collision['high'], collision['exponent']
    outputs = matrices['bf16'][1]
    assert outputs[a * 20] == outputs[b * 20] == collision['initial_code']
    assert codes['bf16'][a] != codes['bf16'][b]
    assert collision['future_codes'] == [outputs[a * 20 + r], outputs[b * 20 + r]]
    assert collision['future_codes'][0] != collision['future_codes'][1]
    obstruction = report['arbitrary_factor_obstruction']
    assert obstruction in witnesses and obstruction['codes8'][0] == obstruction['codes8'][1]
    def reject(function):
        try:
            function()
        except (AssertionError, KeyError, ValueError, IndexError):
            return
        raise AssertionError('Corruption accepted')
    bad = copy.deepcopy(sources['bf16'])
    altered = list(source_words['bf16']); altered[0] = 1
    bad['words'] = base64.b64encode(struct.pack('<' + 'I' * len(altered), *altered)).decode()
    reject(lambda: check_source(bad, source_words['bf16']))
    bad = copy.deepcopy(sources['bf16'])
    altered = bytearray(bytes_in(bad['code8'])); altered[0x3680] ^= 1
    bad['code8'] = base64.b64encode(altered).decode()
    reject(lambda: check_source(bad, source_words['bf16']))
    bad_lookup = copy.deepcopy(lookup)
    altered = words(bad_lookup['representatives'], 2); altered[0] ^= 1
    bad_lookup['representatives'] = base64.b64encode(struct.pack('<' + 'H' * len(altered), *altered)).decode()
    reject(lambda: check_lookup(bad_lookup))
    bad_factor = dict(book); bad_factor['factors'] = book['factors']
    def check_factors(data):
        assert words(data['factors']) == [w32(power(-r)) for r in range(20)]
    factors = words(book['factors']); factors[0] ^= 1
    bad_factor['factors'] = base64.b64encode(struct.pack('<20I', *factors)).decode()
    reject(lambda: check_factors(bad_factor))
    bad_lookup = copy.deepcopy(lookup)
    altered = bytearray(transitions); altered[0] ^= 1
    bad_lookup['transitions'] = base64.b64encode(altered).decode()
    reject(lambda: check_lookup(bad_lookup))
    bad_witness = copy.deepcopy(witnesses[1]); bad_witness['factor'] = w32(F(1))
    reject(lambda: check_witness(bad_witness, 0x3681))
    audit = dict(passed=True, bf16_sources=16385, fp32_boundary_sources=767,
        source_queries=query_count, representative_queries=5120, round_odd_queries=10260,
        classes_dyadic=classes, classes_arbitrary_bf16={'1': 2305, '2': 2433},
        transition_compositions=102400, native_factor_witnesses=2432, codec12_payload_bytes=len(payload),
        encoded_source_updates_checked=query_count, exhaustive_all_fp32_sources=False, all_arbitrary_fp32_factors_enumerated=False,
        corruption_rejections=['source-binding', 'encoder-tie', 'representative', 'factor-word', 'state-transition', 'arbitrary-witness'],
        forbidden_imports={n: n in sys.modules for n in ('future_rescale_carrier', 'probe_future_rescale_carrier',
            'compiled_observer', 'prepared_probability', 'directed_packing', 'numpy', 'torch')})
    assert not any(audit['forbidden_imports'].values())
    (directory / 'audit.json').write_text(json.dumps(audit, separators=(',', ':')) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
