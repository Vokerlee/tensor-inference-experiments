"""Independent frozen-input replay of observer representations and work.

Does not import the new producer or representation implementation. Exact
dyadic oracles are offline audit work, never additional runtime receiving GEMMs.
"""

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from audit_finite_dither_observer import upper_root
from audit_full_operator_geometry import load_tensor, prepare
from audit_low_precision_observer import arrays, squared_difference
from audit_native_generic_gate import Replay, compare_words, encode, exact_squared, fraction, gamma, parent


OPS = ('add', 'mul', 'div', 'sqrt', 'ulp_step', 'compare', 'sub', 'scale', 'rne', 'abs', 'max',
       'integer_square', 'integer_add', 'integer_bitop', 'convert_fp32', 'exponent_select')


def identity(values):
    a = np.ascontiguousarray(values)
    return dict(dtype=a.dtype.str, shape=list(a.shape), sha256=sha256(a.tobytes()).hexdigest())


def reconstruct_candidate(x):
    """Independent nearest-grid decoder with integer-code zero semantics."""
    q, se = np.empty_like(x), []
    for first in range(0, x.shape[1], 256):
        block = x[:, first:first + 256]
        maximum = np.max(np.abs(block), axis=1)
        e = np.array([math.ceil(math.log2(float(v) / 127)) if v else 0 for v in maximum], dtype=np.int32)
        code = np.rint(np.ldexp(block, -e[:, None])).astype(np.int64)
        q[:, first:first + 256] = np.ldexp(code.astype(np.float32), e[:, None])
        se.append(e)
    return q, np.stack(se, axis=1)


def source_encoding(x, q, se, old):
    residual = q - x
    dc = np.empty(x.shape, dtype=np.int32)
    decoded = np.empty_like(x)
    model = Replay()
    bounds = []
    rho = np.float32(0)
    norms = old['receiving_bridge']['weight_norm_up']['256']
    for g, first in enumerate(range(0, x.shape[1], 256)):
        dc[:, first:first + 256] = np.rint(np.ldexp(residual[:, first:first + 256].astype(float), 7 - se[:, g, None])).astype(np.int32)
        decoded[:, first:first + 256] = np.ldexp(dc[:, first:first + 256].astype(np.float32), se[:, g, None] - 7)
        maxima = np.ldexp(np.ones(len(x), dtype=np.float32), se[:, g] - 1)
        bound = model.primitive('mul', model.norm(maxima)[1], upper_root(min(256, x.shape[1] - first)))
        bounds.append(bound)
        error = np.ldexp(bound, -7)
        assert exact_squared(residual[:, first:first + 256].astype(float) - decoded[:, first:first + 256]) <= fraction(error) ** 2
        rho = model.primitive('add', rho, model.primitive('mul', error, norms[g]))
    model.work.update(sub=x.size, scale=x.size + se.size + len(bounds), rne=x.size,
        residual_encoding_read_bytes=2 * x.nbytes, residual_encoding_write_bytes=x.size,
        residual_weight_norm_read_bytes=4 * len(bounds))
    return dc, decoded, np.array(bounds), rho, model.work


def receiving_bridges(x, q, se, native, old, source_work, rho_d):
    model = Replay()
    k = x.shape[1]
    sums = []
    metadata = old['receiving_bridge']['weight_norm_up']
    for width, observed in ((128, x), (256, q)):
        total = np.float32(0)
        for i, first in enumerate(range(0, k, width)):
            # Both K128 halves use the existing quantizer's K256 maximum.
            start = (first // 256) * 256
            maximum = np.max(np.abs(observed[:, start:start + 256]), axis=1)
            bound = model.primitive('mul', model.norm(maximum)[1], upper_root(min(width, k - first)))
            total = model.primitive('add', total, model.primitive('mul', bound, metadata[str(width)][i]))
            model.work['weight_norm_metadata_read_bytes'] += 4
        sums.append(total)
    model.work.update(primary_maximum_metadata_read_bytes=4 * se.size, scale=2 * se.size, rne=se.size)
    gh, gm = gamma(128), gamma(math.ceil(k / 128))
    rh = model.primitive('mul', encode(gh + gm + gh * gm), sums[0])
    rl = model.primitive('mul', encode(gamma(math.ceil(k / 256))), sums[1])
    cheap = model.primitive('add', rh, rl)
    norm = model.norm(native['low_output'])
    compare_words(np.array(norm), native['low_norm_bounds'])
    primary = Counter(abs=x.size, max=x.size - se.size, scale=x.size, rne=x.size,
        compare=2 * se.size, exponent_select=se.size, primary_quantizer_read_bytes=x.nbytes, primary_quantizer_write_bytes=x.size)
    radii, works = [], []
    for radius, work in ((cheap, model.work), (native['kernel_radius'], old['common_work'])):
        addition = Replay()
        radii.append(addition.primitive('add', radius, rho_d))
        works.append(dict(Counter(work) + addition.work + source_work + primary))
    return np.array(radii), works, cheap


def prepared_descriptors(bank, be, kind):
    model = Replay()
    selected = ((slice(0, 63), np.float32(1)), (slice(63, 126), np.float32(256 if kind == 0 else 1 / 256)))
    if kind:
        selected += ((slice(126, 127), np.ldexp(upper_root(63), -9)),)
    weighted, components = [], []
    for g, first in enumerate(range(0, bank.shape[1], 256)):
        total, row = np.float32(0), []
        for section, multiplier in selected:
            c = bank[section, first:first + 256].astype(np.int64)
            square = int(np.sum(c * c))
            assert square < 2 ** 28
            up = np.float32(square)
            model.work.update(integer_square=c.size, integer_add=c.size - 1, convert_fp32=1, descriptor_code_read_bytes=c.size)
            if square:
                up = np.nextafter(up, np.float32(math.inf))
                model.work['ulp_step'] += 1
            value = np.ldexp(model.primitive('sqrt', up), int(be[g]))
            model.work['scale'] += 1
            assert fraction(value) ** 2 >= F(square) * F(2) ** (2 * int(be[g]))
            row.append(value)
            total = model.primitive('add', total, model.primitive('mul', value, multiplier))
        weighted.append(total)
        components.append(row)
    size = 63 * bank.shape[1]
    model.work.update(integer_add=(2 if kind else 3) * size, integer_bitop=2 * size,
        coefficient_encoding_read_bytes=4 * size, encoded_padded_write_bytes=2 * math.ceil(bank.shape[1] / 256) * 256 * 128)
    if kind:
        model.work['fresh_dither_symbols'] += size
    return np.array(weighted), np.array(components), model.work


def replay_observation(dc, de, bank, be, dnorms, weighted, kind):
    tiles = [np.zeros((len(dc), 128), dtype=np.float32)]
    for g, first in enumerate(range(0, dc.shape[1], 256)):
        partial = np.einsum('mk,nk->mn', dc[:, first:first + 256].astype(np.int64), bank[:, first:first + 256].astype(np.int64))
        assert np.abs(partial).max(initial=0) <= 2 ** 21
        tiles.append(np.ldexp(partial.astype(np.float32), de[:, g, None] + be[g]))
    frame = np.add.accumulate(np.stack(tiles), axis=0, dtype=np.float32)[-1]
    if kind == 0:
        observation = np.add(frame[:, :63], np.multiply(frame[:, 63:126], np.float32(256)), dtype=np.float32)
    else:
        observation = np.subtract(np.subtract(frame[:, :63], frame[:, 63:126] / np.float32(256), dtype=np.float32),
                                  frame[:, 126:127] / np.float32(512), dtype=np.float32)
    model = Replay()
    total = np.float32(0)
    for d, w in zip(dnorms, weighted, strict=True):
        total = model.primitive('add', total, model.primitive('mul', d, w))
        model.work['prepared_weighted_norm_read_bytes'] += 4
    merge, final = gamma(len(weighted)), gamma(2 if kind else 1)
    radius = model.primitive('mul', encode(merge + final * (1 + merge)), total)
    model.work.update(scale=len(dc) * (64 if kind else 63),
        **({'sub': len(dc) * 126} if kind else {'add': len(dc) * 63}),
        frame_read_bytes=frame.nbytes, assembled_write_bytes=observation.nbytes)
    # Exact per-row dyadic oracle: avoid a huge shared exponent over all rows.
    qx, qb = de.min(axis=1), int(min(be))
    xi, bi = np.empty(dc.shape, dtype=np.int64), np.empty(bank.shape, dtype=np.int64)
    for g, first in enumerate(range(0, dc.shape[1], 256)):
        xi[:, first:first + 256] = dc[:, first:first + 256].astype(np.int64) << (de[:, g, None] - qx[:, None])
        bi[:, first:first + 256] = bank[:, first:first + 256].astype(np.int64) << (int(be[g]) - qb)
    assert int(np.abs(xi).max(initial=0)) * int(np.abs(bi).max(initial=0)) * dc.shape[1] * 515 < 2 ** 62
    truth = xi @ bi.T
    if kind:
        truth = 512 * truth[:, :63] - 2 * truth[:, 63:126] - truth[:, 126:127]
    else:
        truth = truth[:, :63] + 256 * truth[:, 63:126]
    error = sum(squared_difference(observation[row:row + 1], truth[row:row + 1], int(qx[row]) + qb - (9 if kind else 0))
                for row in range(len(dc)))
    assert error <= fraction(radius) ** 2
    return frame, observation, radius, model.work, error


def replay_gates(a, result, bank_record, observation, radius, kernels, bridge_work, kind, bank_index, budgets, observation_work):
    count = 0
    for bridge in range(2):
        for scope, table in enumerate(result['tables']):
            for budget, tolerance in enumerate(budgets):
                scalar = Replay()
                upper = scalar.norm(observation)[1]
                added = scalar.primitive('add', upper, radius)
                squared = scalar.primitive('mul', added, added)
                statistical = scalar.primitive('sqrt', scalar.primitive('div', squared, table['lower_sum']))
                lhs = scalar.primitive('add', statistical, kernels[bridge])
                eps = F(tolerance)
                rhs = scalar.primitive('mul', encode(eps / (1 + eps), False), result['low_norm_bounds'][0], up=False)
                scalar.work['compare'] += 1
                position = (kind, bridge, scope, budget, bank_index)
                assert bool(lhs <= rhs and rhs > 0) == bool(a['accepted'][position])
                compare_words(np.array([lhs, rhs]), np.array([a['gate_lhs'][position], a['gate_rhs'][position]]))
                assert dict(scalar.work) == bank_record['gate_work'][bridge][scope][budget]
                work = Counter(bridge_work[bridge]) + observation_work + scalar.work
                assert sum(work.get(key, 0) for key in OPS) == a['runtime_primitive_operations'][position]
                count += 1
    return count


def replay_resources(a, result):
    m, k, n = result['shape']
    h, j, p = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
    scope = result['full_rows'] or m
    groups, base = scope // m, m * h * p
    bh, bl, bank = 2 * h * 128 * p * 128, 2 * j * 256 * p * 128, 2 * j * 256 * 128
    assert result['baseline_issues'] == base and result['baseline_result_updates'] == base * 128
    assert result['baseline_rhs_program_bytes'] == bh / groups
    for variant, (row, pack, visits, paid) in enumerate(((True, 1, 1, False), (True, 1, 1, True),
            (False, 1, 1, True), (False, 2, 2, True), (False, 2, 1, True), (True, 2, 2, True))):
        prep = (pack * 63 * p * h if row else k * p) / (visits * scope * h * p)
        low = j / h + j / (h * p)
        on = low + prep < 1
        assert on == bool(a['enabled'][variant])
        high = np.where(a['accepted'], 0., 1.) + prep if on else np.ones(a['accepted'].shape)
        lo = np.full(a['accepted'].shape, low if on else 0.)
        np.testing.assert_array_equal(high, a['high_issue_fraction'][variant])
        np.testing.assert_array_equal(lo, a['low_issue_fraction'][variant])
        np.testing.assert_array_equal(high + lo, a['issue_cost'][variant])
        for key, width in (('lhs_bytes', 256), ('fp32_return_bytes', 512), ('fp32_result_tile_updates', 128)):
            np.testing.assert_array_equal((high + lo) * base * width, a[key][variant])
        np.testing.assert_array_equal(high * base * 128 * 128, a['high_padded_mac_slots'][variant])
        np.testing.assert_array_equal(lo * base * 256 * 128, a['low_padded_mac_slots'][variant])
        lower = (np.where(a['accepted'], bl - bh, bl) + bank) / groups
        upper = np.full(a['accepted'].shape, (bl + bank) / groups) if groups > 1 else lower
        extra = (bh if row else 2 * p * 128 ** 2) / (visits * groups) if paid else 0.
        program = np.stack((lower, upper), axis=-1) + extra if on else np.zeros(lower.shape + (2,))
        np.testing.assert_array_equal(program, a['extra_program_bytes'][variant])
        multiplier = pack / visits / groups
        ops = a['runtime_primitive_operations'] + a['prepared_primitive_operations'][:, None, None, None, :] * multiplier
        np.testing.assert_array_equal(ops if on else np.zeros(ops.shape), a['total_primitive_operations'][variant])
        np.testing.assert_array_equal(a['served_low'][variant], a['accepted'] & on)
        np.testing.assert_array_equal(a['logical_sign_bits'][variant], np.full((2, 16), 63 * n * multiplier if on else 0.))
        np.testing.assert_array_equal(a['logical_dither_bytes'][variant],
            np.array([np.zeros(16), np.full(16, 63 * k * multiplier if on else 0.)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    path = args.directory / 'report.json'
    report = json.loads(path.read_text())
    assert report['status'] == 'complete' and len(report['cases']) == 8
    im, iz = parent('2026-12-11-full-output-inputs')
    _, nz = parent('2026-12-12-native-generic-gate')
    previous = json.loads(nz.read('report.json'))
    ground = json.loads(nz.read('audit.json'))['exact_measured_cases']
    cache, measured = {}, []
    words = decisions = enclosures = frames = 0
    for spec, result, old, oracle in zip(im['cases'], report['cases'], previous['cases'], ground, strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert index == result['index'] == old['index'] == oracle['index']
        raw = np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False).astype(np.float32)
        bits = raw.view(np.uint32)
        x = (((bits + np.uint32(32767) + ((bits >> 16) & 1)) >> 16) << 16).view(np.float32)
        if wi not in cache:
            ws = im['weight_selection']['cases'][wi]
            original = load_tensor(args.transient_cache, ws, report['parameters']['cases'][wi], 'weight')
            cache[wi] = prepare(original.reshape(original.shape[0], -1))
        weight, we = cache[wi]
        m, k, n = result['shape']
        native = arrays(nz, old)
        stat = args.directory / result['statistics']
        assert sha256(stat.read_bytes()).hexdigest() == result['statistics_sha256']
        with np.load(stat, allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
        q, se = reconstruct_candidate(x)
        assert identity(q) == old['native_candidate_identity']
        dc, decoded, dnorms, rho_d, source_work = source_encoding(x, q, se, old)
        assert identity(dc) == result['residual_code_identity'] and dict(source_work) == result['source_encoding_work']
        words += compare_words(dnorms, a['residual_block_norms']) + compare_words(np.array(rho_d), a['source_radius'])
        kernels, bridge_work, cheap = receiving_bridges(x, q, se, native, old, source_work, rho_d)
        words += compare_words(kernels, a['combined_kernel_radius'])
        assert bridge_work == result['bridge_work'] and float(cheap) == result['cheap_receiving_radius']
        assert result['tables'] == old['tables']
        lookup = np.repeat(we, 256)[:k]
        wc = np.ldexp(weight.astype(float), -lookup).astype(np.int64)
        l1 = [int(np.abs(wc[:, first:first + 256]).sum(axis=0).max()) for first in range(0, k, 256)]
        shifts = [next(t for t in range(9) if value <= 126 * 2 ** t) for value in l1]
        assert l1 == result['weight_l1_bounds'] and shifts == result['fixed_shifts']
        rng = np.random.Generator(np.random.PCG64(1712000 + 100 * index))
        signs = 2 * rng.integers(0, 2, (16, 127, n), dtype=np.int8)[:, :63] - 1
        errors = []
        for bank_index, records in enumerate(result['banks']):
            c = signs[bank_index].astype(float) @ wc.astype(float)
            assert n * 127 < 2 ** 24
            np.testing.assert_array_equal(c, c.astype(np.int64))
            c = c.astype(np.int64)
            seed = [2026, 12, 12, 611, index, bank_index]
            assert seed == records['dither_seed']
            u = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed))).integers(-128, 128, (63, k), dtype=np.int16).astype(np.int32)
            assert identity(u) == records['dither_identity']
            error_row = []
            for kind, bank_record in enumerate(records['representations']):
                b = np.zeros((128, k), dtype=np.int32)
                if kind == 0:
                    low = (c & 255).astype(np.int32)
                    low = np.where(low >= 128, low - 256, low)
                    b[:63], b[63:126] = low, (c - low) // 256
                    be = np.array(we)
                else:
                    for g, first in enumerate(range(0, k, 256)):
                        b[:63, first:first + 256] = np.floor(c[:, first:first + 256].astype(float) / 2 ** shifts[g] +
                            u[:, first:first + 256].astype(float) / 256 + .5).astype(np.int32)
                    b[63:126], b[126] = u, 1
                    be = np.array(we) + shifts
                assert identity(b) == bank_record['bank_identity'] and be.tolist() == bank_record['bank_exponents']
                weighted, components, preparation = prepared_descriptors(b, be, kind)
                compare_words(weighted, np.array(bank_record['weighted_norms']))
                compare_words(components, np.array(bank_record['component_norms']))
                assert dict(preparation) == bank_record['preparation_work']
                assert sum(preparation.get(key, 0) for key in OPS) == a['prepared_primitive_operations'][kind, bank_index]
                frame, observation, radius, work, error = replay_observation(dc, se - 7, b, be, dnorms, weighted, kind)
                assert identity(frame) == bank_record['frame_identity']
                frames += frame.size
                words += compare_words(observation, a['observations'][kind, bank_index])
                words += compare_words(np.array(radius), a['observation_radius'][kind, bank_index])
                assert dict(work) == bank_record['observation_work']
                enclosures += 1
                activity = int(np.count_nonzero(dc, axis=0).astype(np.int64) @ np.count_nonzero(b, axis=0).astype(np.int64))
                assert activity == a['nonzero_observer_macs'][kind, bank_index]
                decisions += replay_gates(a, result, bank_record, observation, radius, kernels, bridge_work, kind, bank_index, report['budgets'], work)
                error_row.append([str(error.numerator), str(error.denominator)])
            errors.append(error_row)
        replay_resources(a, result)
        actual_error = F(*map(int, oracle['native_low_high_error_squared']))
        actual_reference = F(*map(int, oracle['native_high_norm_squared']))
        violations = [int(np.count_nonzero(a['served_low'][..., budget, :])) if actual_error > F(tolerance) ** 2 * actual_reference else 0
                      for budget, tolerance in enumerate(report['budgets'])]
        measured.append(dict(index=index, exact_observer_error_squared=errors, empirical_inaccurate_served_admissions=violations))
    iz.close()
    nz.close()
    audit = dict(status='passed', scalar_and_observation_words=words, hash_bound_frame_words=frames,
        exact_native_observer_enclosures=enclosures, decisions_replayed=decisions,
        prepared_runtime_and_resource_ledgers_replayed=True, measured_cases=measured,
        report_sha256=sha256(path.read_bytes()).hexdigest(), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        limitation='Declared IEEE arithmetic and saved cases only; no native RNG, whole-network quality, schedule, energy or novelty proof')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({key: value for key, value in audit.items() if key != 'measured_cases'}), flush=True)


if __name__ == '__main__':
    main()
