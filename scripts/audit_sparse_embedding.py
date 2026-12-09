"""Independent fragment decode and exact-rational T-FDPA(8,24,RZ32) replay.

No fixture generator or device producer is imported. This tests an existing
MMA-Sim model applied to gathered sparse products, not a new arithmetic law.
Only finite FP16 inputs and the represented finite FP32 outputs are covered.
"""

import argparse
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def power(exponent):
    return F(2**exponent) if exponent >= 0 else F(1, 2**-exponent)


@lru_cache(maxsize=65536)
def decode(word, fraction_bits, exponent_bits, bias):
    fraction = word & ((1 << fraction_bits) - 1)
    exponent = (word >> fraction_bits) & ((1 << exponent_bits) - 1)
    if exponent == (1 << exponent_bits) - 1:
        raise ValueError('nonfinite operand outside the declared domain')
    sign = -1 if word >> (fraction_bits + exponent_bits) else 1
    significand = fraction if exponent == 0 else (1 << fraction_bits) + fraction
    value = sign * significand * power((1 - bias if exponent == 0 else exponent - bias) - fraction_bits)
    return value, 1 - bias if exponent == 0 else exponent - bias


def exponent(value):
    value = abs(value)
    result = value.numerator.bit_length() - value.denominator.bit_length()
    return result - (value < power(result))


def output_word(value):
    if not value:
        return 0
    step = power(max(-149, exponent(value) - 23))
    rounded = int(abs(value) / step) * step
    if rounded >= power(128):
        raise ValueError('overflow outside this replay domain')
    return struct.unpack('<I', struct.pack('<f', float(-rounded if value < 0 else rounded)))[0]


@lru_cache(maxsize=100000)
def stage(first, second, cword):
    terms, exponents = [], []
    for a, b in zip(first, second, strict=True):
        av, ae = decode(a, 10, 5, 15)
        bv, be = decode(b, 10, 5, 15)
        if av and bv:
            terms.append(av * bv)
            exponents.append(ae + be)
    c, ce = decode(cword, 23, 8, 127)
    if c:
        terms.append(c)
        exponents.append(ce)
    if not terms:
        return 0
    step = power(max(exponents) - 24)
    total = sum(int(value / step) for value in terms) * step
    return output_word(total)


def fragments(words):
    ac, bc = np.empty((16, 8), dtype=np.uint16), np.empty((8, 8), dtype=np.uint16)
    af, bf = np.empty((16, 16), dtype=np.uint16), np.empty((16, 8), dtype=np.uint16)
    c = np.empty((16, 8), dtype=np.uint32)
    half = lambda word, position: (int(word) >> (16 * position)) & 65535
    for lane in range(32):
        group, thread = lane // 4, lane % 4
        for i in range(4):
            ac[group + (8 if i >= 2 else 0), 2 * thread + i % 2] = half(words[2 * lane + i // 2], i % 2)
            c[group + (8 if i >= 2 else 0), 2 * thread + i % 2] = words[288 + 4 * lane + i]
            bf[2 * thread + i % 2 + (8 if i >= 2 else 0), group] = half(words[224 + 2 * lane + i // 2], i % 2)
        for i in range(2):
            bc[2 * thread + i, group] = half(words[64 + lane], i)
        for i in range(8):
            row = group if i in (0, 1, 4, 5) else group + 8
            column = 2 * thread + i % 2 + (8 if i >= 4 else 0)
            af[row, column] = half(words[96 + 4 * lane + i // 2], i % 2)
    selected = np.empty((16, 8), dtype=np.int16)
    for row in range(16):
        word = int(words[416 + 4 * (row % 8)])
        base = 16 if row >= 8 else 0
        for quad in range(4):
            nibble = (word >> (base + 4 * quad)) & 15
            first, second = nibble & 3, nibble >> 2
            assert 0 <= first < second < 4
            selected[row, 2 * quad:2 * quad + 2] = 4 * quad + first, 4 * quad + second
    for row in range(16):
        restored = np.zeros(16, dtype=np.uint16)
        restored[selected[row]] = ac[row]
        assert np.array_equal(restored, af[row]), 'expanded A does not match sparse metadata'
    return ac, bc, af, bf, c, selected


def decode_output(fragment):
    result = np.empty((16, 8), dtype=np.uint32)
    for lane in range(32):
        for i in range(4):
            result[lane // 4 + (8 if i >= 2 else 0), 2 * (lane % 4) + i % 2] = fragment[lane, i]
    return result


def audit(folder):
    report = json.loads((folder / 'report.json').read_text())
    assert report['status'] == 'complete'
    for name in ('inputs.npz', 'outputs.npz', 'probe.ptx'):
        assert sha256(folder / name) == report[name + '_sha256']
    with np.load(folder / 'inputs.npz', allow_pickle=False) as data:
        words = data['words']
    with np.load(folder / 'outputs.npz', allow_pickle=False) as data:
        outputs = data['outputs'].view(np.uint32)
    assert words.shape == (len(report['records']), 448)
    decoded, output_matrices = [], []
    for index, row in enumerate(report['records']):
        ac, bc, af, bf, c, selected = fragments(words[index])
        observed = [decode_output(outputs[index, path]) for path in range(3)]
        expected = np.empty((3, 16, 8), dtype=np.uint32)
        for i in range(16):
            for j in range(8):
                first, second = tuple(map(int, ac[i])), tuple(map(int, bc[:, j]))
                expected[0, i, j] = stage(first, second, int(c[i, j]))
                wide_a, wide_b = tuple(map(int, af[i])), tuple(map(int, bf[:, j]))
                partial = stage(wide_a[:8], wide_b[:8], int(c[i, j]))
                expected[1, i, j] = stage(wide_a[8:], wide_b[8:], partial)
                gathered = tuple(map(int, bf[selected[i], j]))
                expected[2, i, j] = stage(first, gathered, int(c[i, j]))
        np.testing.assert_array_equal(np.stack(observed), expected, err_msg=f'record {index}')
        decoded.append((ac, bc, c, selected, bf))
        output_matrices.append(observed)
    if 'cases' in report:
        for case in report['cases']:
            ac, _, c, selected, bf = decoded[case['original']]
            for row, oracle in enumerate(case['row_oracles']):
                oa, ob, oc, _, _ = decoded[oracle]
                assert np.array_equal(oa, np.broadcast_to(ac[row], (16, 8)))
                assert np.array_equal(ob, bf[selected[row]])
                assert np.array_equal(oc, np.broadcast_to(c[row], (16, 8)))
                assert np.array_equal(output_matrices[case['original']][2][row], output_matrices[oracle][0][0])
    else:
        for ac, bc, _, selected, bf in decoded:
            assert all(np.array_equal(bc, bf[indices]) for indices in selected)
    result = dict(status='complete', records=len(words), model_output_words=len(words) * 3 * 128,
                  metadata_and_real_product_identity_checked=True,
                  existing_t_fdpa_model='Lmax8/F24/raw product exponents/RZ32',
                  model_cache_entries=stage.cache_info().currsize)
    (folder / 'independent-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    audit(parser.parse_args().folder.resolve())
