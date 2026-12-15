"""Independent bitfield/direct-output audit; imports neither observer nor producer."""

import argparse
import ast
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import struct
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BASE = Path("reports/statistics/2026-12-04-packet-heldout/cpu-grn-heldout-fine8-200-holdout-20261204")
FILES = {
    "fixed-weight-vectors.npz": "7bdd14b59236e894dc119b923519913cfddc69cb98f6746920194e72df52baca",
    "fine8-sources-000.npz": "2db144367f8151c39aa9f716c53da3dfc0f10b1a3dcbde9d5f3f8bfcf1467238",
    "report.json.gz": "9ce61626f288c1b4d067b644b2023e9b1c691eb53a586c5db91dc8309e2dfe90",
}
LEVELS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 384]
K, N = 384, 96
STATIC = {"retained_source_words_bytes", "source_residual_pass_values",
          "level_descriptor_payload", "direct_products", "dense_residual_products"}


def value(word):
    assert type(word) is int and 0 <= word < 2**32
    field, mantissa = (word >> 23) & 255, word & 0x7FFFFF
    assert field != 255
    number = Q(mantissa, 2**149) if not field else Q(2**23 + mantissa) * Q(2) ** (field - 150)
    return -number if word & 0x80000000 else number


def word(number, up=False):
    """Independent candidate-neighbor distance search, not significand rounding."""
    if number < 0:
        assert not up
        return word(-number) | 0x80000000
    if number == 0:
        return 0
    trial = struct.unpack('<I', struct.pack('<f', float(number)))[0]
    candidates = range(max(0, trial - 2), min(0x7F800000, trial + 3))
    if up:
        return min((v for v in candidates if value(v) >= number), key=value)
    return min(candidates, key=lambda v: (abs(value(v) - number), v & 1))


def array(archive, name, dtype, shape):
    info = archive.getinfo(name)
    assert 0 < info.file_size < 128 * 1024
    with archive.open(info) as stream:
        assert stream.read(6) == b'\x93NUMPY'
        version = stream.read(2)
        assert version in (b'\x01\x00', b'\x02\x00')
        size = 2 if version[0] == 1 else 4
        n = int.from_bytes(stream.read(size), 'little')
        assert 0 < n < 65536
        h = ast.literal_eval(stream.read(n).decode('latin1'))
        assert h == {'descr': dtype, 'fortran_order': False, 'shape': shape}
        data = stream.read()
    count = 1
    for dimension in shape:
        count *= dimension
    code = {'|i1': 'b', '<f4': 'I', '<i8': 'q'}[dtype]
    assert len(data) == count * struct.calcsize(code)
    return [v[0] for v in struct.iter_unpack('<' + code, data)]


def fresh_inputs(block):
    layer = f'stages.0.blocks.{block}.mlp.fc2'
    with zipfile.ZipFile(ROOT / BASE / 'fixed-weight-vectors.npz') as z:
        codes = array(z, layer + '.codes.npy', '|i1', (N, 2, 256))
        steps = array(z, layer + '.steps.npy', '<f4', (N, 2))
    assert all(0x00800000 <= s < 0x7F800000 for s in steps)
    assert not any(codes[j * 512 + i] for j in range(N) for i in range(K, 512))
    weights = [[word(Q(codes[j * 512 + i]) * value(steps[j * 2 + i // 256]))
                for i in range(K)] for j in range(N)]
    with zipfile.ZipFile(ROOT / BASE / 'fine8-sources-000.npz') as z:
        source = array(z, f'grn_{block:05d}_sample_result.npy', '<f4', (4, K))
        indices = array(z, f'grn_{block:05d}_sample_indices.npy', '<i8', (4,))
    assert indices == [0, 1045, 2090, 3135]
    return weights, [source[i * K:(i + 1) * K] for i in range(4)], indices


def checked_descriptor(layer, weights, output):
    decoded = [[value(w) for w in row] for row in weights]
    we = min(1 - x.denominator.bit_length() for row in decoded for x in row)
    ge, unit = 2 * we, Q(2) ** (2 * we)
    integers = [[int(x / Q(2) ** we) for x in row] for row in decoded]
    gram = [[0] * K for _ in range(K)]
    # Accumulate outer products of output rows, unlike the producer's column dots.
    for row in integers:
        for i in range(K):
            v = row[i]
            for j in range(i, K):
                gram[i][j] += v * row[j]
    for i in range(K):
        for j in range(i):
            gram[i][j] = gram[j][i]
    expected, ordered, radii = bytearray(), [], {n: [] for n in LEVELS}
    for i in range(K):
        indices = [i] + sorted([j for j in range(K) if j != i], key=lambda j: (-abs(gram[i][j]), j))
        row = []
        for j in indices:
            w = word(gram[i][j] * unit)
            coefficient = value(w) / unit
            assert coefficient.denominator == 1
            row.append((j, coefficient.numerator))
            expected.extend(struct.pack('<HI', j, w))
        ordered.append(row)
        for count in LEVELS:
            chosen = dict(row[:count])
            # Direct residual reconstruction includes rounding of selected coefficients.
            residual = sum(abs(gram[i][j] - chosen.get(j, 0)) for j in range(K))
            rw = word(residual * unit, up=True)
            r = value(rw) / unit
            assert r.denominator == 1
            radii[count].append(r.numerator)
    raw = (output / layer['descriptors']['path']).read_bytes()
    assert len(raw) == layer['descriptors']['bytes'] and sha256(raw).hexdigest() == layer['descriptors']['sha256']
    assert raw == expected
    expected_radii = b''.join(struct.pack('<I', word(r * unit, up=True)) for n in LEVELS for r in radii[n])
    raw_radii = (output / layer['radii']['path']).read_bytes()
    assert raw_radii == expected_radii and len(raw_radii) == layer['radii']['bytes']
    assert sha256(raw_radii).hexdigest() == layer['radii']['sha256']
    mass = [sum(map(abs, row)) for row in gram]
    assert layer['row_mass'] == mass and layer['gamma'] == max(mass)
    assert layer['gram_exponent'] == ge and layer['shape'] == [N, K]
    assert layer['preparation_products'] == N * K * (K + 1) // 2
    prep = layer['preparation_work']
    assert prep['weight_reconstruction_products'] == N*K and prep['weight_scale_reads'] == N*K
    assert prep['padded_weight_code_values'] == N*512
    assert prep['gram_products'] == prep['gram_accumulations'] == N*K*(K+1)//2
    assert prep['coefficient_rounds'] == K*K and prep['radius_rounds'] == K*len(LEVELS)
    assert prep['magnitude_sort_keys'] == K*(K-1)
    assert layer['distinct_output_rows'] == len(set(map(tuple, weights)))
    assert layer['distinct_input_columns'] == len(set(zip(*weights)))
    return dict(values=decoded, we=we, ge=ge, rows=ordered, radii=radii, mass=mass,
                descriptor_bytes=bytes(expected))


def expected_encoding(source, bits):
    x = list(map(value, source))
    fine, coarse, scales, fc, cc = [], [], [], [], []
    stride = 2**(8 - bits)
    for start in range(0, K, 256):
        cells = x[start:start + 256]
        maximum = max(abs(v) for v in cells)
        sw = word(maximum / 127 if maximum else Q(1), up=True)
        assert 0x00800000 <= sw < 0x7F800000
        scales.append(sw)
        for v in cells:
            f = min(127, max(-127, round(value(word(v / value(sw))))))
            c = min(2**(bits - 1) - 1, max(-2**(bits - 1), round(Q(f, stride))))
            fc.append(f)
            cc.append(c)
            fine.append(word(f * value(sw)))
            coarse.append(word(c * stride * value(sw)))
    return dict(fine=fine, coarse=coarse, scale_words=scales, fine_codes=fc, coarse_codes=cc)


def checked_case(case, source, spatial_index, descriptor):
    assert case['source_words'] == source and case['spatial_index'] == spatial_index and case['input_index'] == 0
    assert case['bits'] in (4, 6) and len(case['outcomes']) == 10
    encoding = expected_encoding(source, case['bits'])
    assert case['encoding'] == encoding
    x, f, c = ([value(v) for v in words] for words in (source, encoding['fine'], encoding['coarse']))
    be = min(1 - v.denominator.bit_length() for row in (x, f, c) for v in row)
    a = [int((v - z) / Q(2)**be) for v, z in zip(f, x)]
    c = [int((v - z) / Q(2)**be) for v, z in zip(c, x)]
    d, u = [v - z for v, z in zip(c, a)], [v + z for v, z in zip(c, a)]
    assert case['state'] == dict(a=a, c=c, d=d, u=u, exponent=be)
    assert case['contrast_exponent'] == descriptor['ge'] + 2 * be
    setup = case['setup_work']
    assert all(setup[k] == v for k,v in dict(source_words=K, source_magnitudes=K,
        maximum_comparisons=K-2, scale_upward_conversions=2, source_divisions=K,
        quotient_rounds=K, integer_rounds=2*K, reconstruction_products=2*K,
        reconstruction_rounds=2*K, residual_add_subtracts=4*K,
        cheap_control_products=3*K+1, cheap_control_accumulations=2*K).items())
    # Independent direct Fraction receiving outputs, not the Gram contrast identity.
    av = [sum((v * Q(z) * Q(2)**be for v, z in zip(row, a)), Q()) for row in descriptor['values']]
    cv = [sum((v * Q(z) * Q(2)**be for v, z in zip(row, c)), Q()) for row in descriptor['values']]
    exponent = descriptor['we'] + be
    ai, ci = [int(v / Q(2)**exponent) for v in av], [int(v / Q(2)**exponent) for v in cv]
    ea, ec = sum(v*v for v in ai), sum(v*v for v in ci)
    assert case['truth'] == dict(fine_outputs=ai, coarse_outputs=ci, fine_energy=ea,
                                coarse_energy=ec, output_exponent=exponent, contrast=ec-ea)
    mass = descriptor['mass']
    cheap = dict(norm=max(mass)*sum(v*v for v in c), weighted=sum(m*v*v for m,v in zip(mass,c)))
    active = [i for i in range(K) if d[i]]
    lower = upper = None
    cumulative = {}
    for index, count in enumerate(LEVELS):
        row = case['outcomes'][index]
        assert row['count'] == count
        selected = [(i,j,b) for i in active for j,b in descriptor['rows'][i][:count]]
        z = sum(d[i]*b*u[j] for i,j,b in selected)
        radius = max(map(abs,u))*sum(abs(d[i])*descriptor['radii'][count][i] for i in active)
        assert all(row[k] == v for k,v in dict(z=z, radius=radius, raw_lower=z-radius, raw_upper=z+radius, changed=len(active)).items())
        lower = z-radius if lower is None else max(lower,z-radius)
        upper = z+radius if upper is None else min(upper,z+radius)
        assert lower <= ec-ea <= upper
        if not count:
            cheap['paired_zero'] = z+radius
        control = min(cheap.values())
        assert ec-ea <= control
        assert row['lower'] == lower and row['upper'] == upper and row['control_upper'] == control
        assert row['no_increase_admitted'] == (upper <= 0)
        assert row['nonnegative_unique_interval'] == ([max(0,upper),control] if max(0,upper)<control else None)
        s = len(active)
        work = dict(selected_coefficient_products=len(selected), selected_accumulations=len(selected),
                    outer_products=s, outer_accumulations=s, tail_products=s+1, tail_accumulations=s,
                    descriptor_payload_reads=6*len(selected)+4*s, source_word_gather_bytes=12*len(selected),
                    retained_source_words_bytes=12*K, source_residual_pass_values=K,
                    level_descriptor_payload=6*K*count+4*K, direct_products=N*(K+s), dense_residual_products=2*N*K)
        assert row['work'] == work
        for key,v in work.items():
            cumulative[key] = v if key in STATIC else cumulative.get(key,0)+v
        assert row['cumulative_work'] == cumulative
    assert case['controls'] == cheap


def rejected(function):
    try:
        function()
    except (AssertionError, ValueError):
        return True
    raise AssertionError('required corruption was accepted')


def run(output):
    report = json.loads((output/'report.json').read_text())
    assert report['status'] == 'complete' and report['active_complete_before_labels'] is True
    assert report['files'] == FILES and report['data_base'] == BASE.as_posix() and report['levels'] == LEVELS
    assert len(report['layers']) == 3 and len(report['cases']) == 24
    assert not any(report['claims'].values())
    for name,digest in FILES.items():
        p = ROOT/BASE/name
        assert p.stat().st_size < 32*1024**2 and sha256(p.read_bytes()).hexdigest() == digest
    first = None
    for block,layer in enumerate(report['layers']):
        assert layer['layer'] == f'stages.0.blocks.{block}.mlp.fc2'
        weights,sources,indices = fresh_inputs(block)
        descriptor = checked_descriptor(layer,weights,output)
        for i in range(4):
            for q,bits in enumerate((4,6)):
                case = report['cases'][block*8+i*2+q]
                assert case['layer'] == layer['layer'] and case['source_row'] == i and case['bits'] == bits
                checked_case(case,sources[i],indices[i],descriptor)
        if first is None:
            first = (descriptor,sources,indices,layer)
    descriptor,sources,indices,layer = first
    original = report['cases'][0]
    faults = {}
    damaged = deepcopy(original);damaged['source_words'] = sources[1];damaged['spatial_index'] = indices[1]
    faults['wrong_source_association'] = rejected(lambda:checked_case(damaged,sources[0],indices[0],descriptor))
    damaged = deepcopy(original);damaged['outcomes'].pop()
    faults['deleted_outcome'] = rejected(lambda:checked_case(damaged,sources[0],indices[0],descriptor))
    damaged = deepcopy(original)
    target = next(v for v in damaged['outcomes'] if v['radius'] > 0);target['radius'] = 0
    faults['omitted_tail_radius'] = rejected(lambda:checked_case(damaged,sources[0],indices[0],descriptor))
    damaged = deepcopy(original)
    j = next(i for i,(d,u) in enumerate(zip(damaged['state']['d'],damaged['state']['u'])) if not d and u)
    damaged['state']['u'][j] = 0
    faults['missing_unchanged_u'] = rejected(lambda:checked_case(damaged,sources[0],indices[0],descriptor))
    changed = bytearray(descriptor['descriptor_bytes']);changed[2] ^= 1
    def descriptor_check():
        assert bytes(changed) == descriptor['descriptor_bytes']
    faults['mutated_prepared_coefficient'] = rejected(descriptor_check)
    result = dict(status='PASSED', scope='Independent exact decoded-real forward loss and interval/data/work validation; not native or energy evidence',
                  cases=24, levels=240, fault_controls=faults,
                  limitations='One frozen image; rational online observer; partial abstract operation ledger, not complete host/device cost')
    (output/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    run(parser.parse_args().output)
