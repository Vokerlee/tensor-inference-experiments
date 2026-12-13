"""Frozen complete BF16 carrier construction and native continuation evidence."""

import argparse
import base64
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import platform
import struct
import subprocess

from directed_packing import from_bf16, from_word32, word32
from future_rescale_carrier import (BOOK, decode_twelve, distinguishing_factor, encode_twelve,
    encode_word, final_code, multiply_words, pack_twelve, quantize_word, representative,
    rescale_word, round_odd_word, state_count, update, upper_owns)
from prepared_probability import encode

ROOT = Path(__file__).resolve().parents[1]
FILES = ['scripts/future_rescale_carrier.py', 'scripts/probe_future_rescale_carrier.py',
    'scripts/audit_future_rescale_carrier.py', 'tests/test_future_rescale_carrier.py',
    '.github/workflows/future-rescale-carrier.yml', 'scripts/research_log_capsule.py',
    'scripts/compiled_observer.py', 'scripts/prepared_probability.py', 'scripts/directed_packing.py',
    'scripts/audit_prepared_probability.py', 'scripts/audit_packing_comparison.py']


def packed(values, width):
    data = bytes(values) if width == 1 else struct.pack('<' + ('H' if width == 2 else 'I') * len(values), *values)
    return base64.b64encode(data).decode()


def save(path, value):
    path.write_text(json.dumps(encode(value), separators=(',', ':')) + '\n')


def thresholds(ceiling):
    return [F(j, 2**18) for j in range(1, 16)] + [F(m) * F(2) ** (e - 4)
        for e in range(-14, 0 if ceiling == 1 else 1) for m in range(16, 32)]


def native_matrix(sources):
    products, outputs = [], []
    for source in sources:
        for r in range(20):
            w = rescale_word(source, r)
            products.append(w)
            outputs.append(quantize_word(w))
    return dict(shape=[len(sources), 20], products=packed(products, 4), outputs=packed(outputs, 1)), products, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=False)
    critical = thresholds(2)
    boundary_words = sorted({0, word32(2.0)} | {word32(float(t)) + d for t in critical for d in (-1, 0, 1)})
    bf_sources = [w << 16 for w in range(0x4001)]
    source_sets = dict(bf16=bf_sources, fp32_boundary=boundary_words)
    save(folder / 'book.json', dict(values=BOOK.values, midpoints=BOOK.midpoints, owners=BOOK.owners,
        identity=BOOK.identity, thresholds={str(h): thresholds(h) for h in (1, 2)},
        ceilings=[1, 2], exponents=list(range(20)), factors=packed([word32(2.0**-r) for r in range(20)], 4)))
    source_records = {name: dict(words=packed(src, 4), code8=packed(list(map(encode_word, src)), 1),
        round_odd=packed([round_odd_word(w) for w in src], 2)) for name, src in source_sets.items()}
    c12 = [encode_twelve(w) for w in range(0x4001)]
    source_records['bf16']['code12'] = packed(c12, 2)
    source_records['bf16']['payload12'] = base64.b64encode(pack_twelve(c12)).decode()
    save(folder / 'sources.json', source_records)
    representatives = [representative(c) for c in range(256)]
    trans = [[update(c, r) for r in range(20)] for c in range(256)]
    lookup, _, lookup_out = native_matrix([w << 16 for w in representatives])
    rto_words = sorted({w for src in source_sets.values() for w in map(round_odd_word, src)})
    rto_lookup, _, rto_out = native_matrix([w << 16 for w in rto_words])
    save(folder / 'lookup.json', dict(representatives=packed(representatives, 2),
        transitions=packed([x for row in trans for x in row], 1), native=lookup,
        round_odd_words=packed(rto_words, 2), round_odd_native=rto_lookup))
    matrices, unpacked = {}, {}
    for name, src in source_sets.items():
        record, products, outputs = native_matrix(src)
        matrices[name], unpacked[name] = record, (products, outputs)
    save(folder / 'native.json', matrices)
    witnesses = []
    for low in range(0x3680, 0x4000):
        a = distinguishing_factor(low, low + 1)
        products = [multiply_words(w << 16, a) for w in (low, low + 1)]
        witnesses.append(dict(low=low, high=low + 1, factor=a, products=products,
            outputs=list(map(quantize_word, products)), codes8=[encode_word(w << 16) for w in (low, low + 1)],
            codes12=[encode_twelve(w) for w in (low, low + 1)]))
    save(folder / 'witnesses.json', witnesses)
    rto_indices = {w: i for i, w in enumerate(rto_words)}
    for name, src in source_sets.items():
        products, outputs = unpacked[name]
        for i, w in enumerate(src):
            c, odd = encode_word(w), rto_indices[round_odd_word(w)]
            for r in range(20):
                assert lookup_out[c * 20 + r] == rto_out[odd * 20 + r] == outputs[i * 20 + r]
                assert encode_word(products[i * 20 + r]) == trans[c][r]
    for row in witnesses:
        assert row['outputs'][0] == 0 and row['outputs'][1] > 0
    for c in range(256):
        assert trans[c][0] == c and trans[c][19] == 0
        for r in range(20):
            for s in range(20):
                assert trans[trans[c][r]][s] == trans[c][min(19, r + s)]
    assert all(decode_twelve(c12[w]) == (0 if w <= 0x3680 else w) for w in range(0x4001))
    ordinary = None
    first = {}
    outputs = unpacked['bf16'][1]
    for w in range(0x4001):
        key, c = outputs[w * 20], encode_word(w << 16)
        if key in first and encode_word(first[key] << 16) != c:
            low = first[key]
            r = next(r for r in range(20) if outputs[low * 20 + r] != outputs[w * 20 + r])
            ordinary = dict(low=low, high=w, initial_code=key, exponent=r,
                            future_codes=[outputs[low * 20 + r], outputs[w * 20 + r]])
            break
        first.setdefault(key, w)
    obstruction = next(row for row in witnesses if row['codes8'][0] == row['codes8'][1])
    summary = dict(source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        python=platform.python_version(), source_sha256={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES},
        bf16_sources=len(bf_sources), fp32_boundary_sources=len(boundary_words), source_queries=20 * (len(bf_sources) + len(boundary_words)),
        classes_dyadic={str(h): len({bytes(lookup_out[c * 20:(c + 1) * 20]) for c in range(state_count(h))}) for h in (1, 2)},
        classes_arbitrary_bf16={str(h): len({encode_twelve(w, h) for w in range(0x3f81 if h == 1 else 0x4001)}) for h in (1, 2)},
        round_odd_states={str(h): len({round_odd_word(w << 16) for w in range(0x3f81 if h == 1 else 0x4001)}) for h in (1, 2)},
        native_factor_witnesses=len(witnesses), transition_compositions=256 * 20 * 20,
        ordinary_fp8_collision=ordinary, arbitrary_factor_obstruction=obstruction,
        payload_bytes=dict(bf16_source=2 * len(bf_sources), carrier8=len(bf_sources), carrier12=len(pack_twelve(c12)),
            representative_table=512, transition_table=5120, native_K128_decoded_bf16=256,
            K128_carrier8=128, K128_carrier12=192, result_fp32_scalars=128, result_bytes=512),
        ledger_scope='bit/exponent encoding, payload packing, shared representative/native/transition lookup and factor metadata; no device cost assigned',
        not_claimed=['established novelty/new generic apparatus', 'NN quality/prevalence', 'hardware cycles/energy',
                     'narrowed native matrix input/result interface', 'full online PV accumulator preservation',
                     'native arbitrary-factor FP32 minimum', 'lossless original-source reconstruction', 'all FP32 values enumerated'])
    save(folder / 'report.json', summary)
    print(json.dumps(encode(summary)), flush=True)


if __name__ == '__main__':
    main()
