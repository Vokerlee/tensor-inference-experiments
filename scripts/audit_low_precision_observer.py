"""Independent integer, native-word, pathwise-radius and decision checks.

Does not import the new producer or observer. Uses the earlier independent
scalar interpreter, immutable inputs and parent receiving-error certificates.
Shared NumPy IEEE primitives remain trusted; no custom-chip proof is claimed.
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

from audit_full_operator_geometry import load_tensor, prepare
from audit_native_generic_gate import Replay, compare_words, encode, exact_squared, fraction, gamma, parent


OPS = ('add', 'mul', 'div', 'sqrt', 'ulp_step', 'compare', 'sub', 'scale', 'rne', 'abs', 'max')


def arrays(archive, record):
    raw = archive.read(record['statistics'])
    assert sha256(raw).hexdigest() == record['statistics_sha256']
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def squared_difference(native, integer_truth, exponent):
    parts = [float(v).as_integer_ratio() for v in native.flat]
    shift = max(0, -exponent, max(d.bit_length() - 1 for _, d in parts))
    total = sum(((n << (shift - (d.bit_length() - 1))) -
                 (int(t) << (shift + exponent))) ** 2
                for (n, d), t in zip(parts, integer_truth.flat, strict=True))
    return F(total, 1 << (2 * shift))


def integer_gram(values):
    nonzero = np.abs(values[values != 0])
    exponent = int(np.frexp(nonzero)[1].min()) - 8 if len(nonzero) else 0
    code = np.ldexp(values.astype(float), -exponent).astype(np.int64)
    np.testing.assert_array_equal(np.ldexp(code.astype(float), exponent), values)
    assert int(np.abs(code).max(initial=0)) ** 2 * values.shape[1] < 2 ** 62
    return code @ code.T, 2 * exponent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    report_path = args.directory / 'report.json'
    report = json.loads(report_path.read_text())
    assert report['status'] == 'complete' and len(report['cases']) == 8
    im, iz = parent('2026-12-11-full-output-inputs')
    _, nz = parent('2026-12-12-native-generic-gate')
    previous = json.loads(nz.read('report.json'))
    ground = json.loads(nz.read('audit.json'))['exact_measured_cases']
    words, bounds, decisions, gram_entries = 0, 0, 0, 0
    cache, measured = {}, []
    for spec, result, old, measured_old in zip(im['cases'], report['cases'], previous['cases'], ground, strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert index == result['index'] == old['index'] == measured_old['index']
        path = args.directory / result['statistics']
        assert sha256(path.read_bytes()).hexdigest() == result['statistics_sha256']
        with np.load(path, allow_pickle=False) as z:
            a = {key: z[key] for key in z.files}
        raw = np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False).astype(np.float32)
        bits = raw.view(np.uint32)
        x = (((bits + np.uint32(32767) + ((bits >> 16) & 1)) >> 16) << 16).view(np.float32)
        if wi not in cache:
            ws = im['weight_selection']['cases'][wi]
            original = load_tensor(args.transient_cache, ws, report['parameters']['cases'][wi], 'weight')
            cache[wi] = prepare(original.reshape(original.shape[0], -1))
        weight, we = cache[wi]
        m, k, n = result['shape']
        h, j, panels = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
        groups = (result['full_rows'] or m) // m
        native = arrays(nz, old)
        for key in ('high_output', 'low_output'):
            value = native[key]
            assert result['parent_' + key] == dict(dtype=value.dtype.str, shape=list(value.shape),
                sha256=sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
        q = np.empty_like(x)
        se = []
        for g, first in enumerate(range(0, k, 256)):
            block = x[:, first:first + 256]
            maximum = np.max(np.abs(block), axis=1)
            e = np.array([math.ceil(math.log2(float(v) / 127)) if v else 0 for v in maximum])
            q[:, first:first + 256] = np.ldexp(np.rint(np.ldexp(block, -e[:, None])), e[:, None])
            se.append(e)
        se = np.stack(se, axis=1)
        residual = q - x
        dcode = np.empty_like(x, dtype=np.int32)
        decoded = np.empty_like(x)
        for g, first in enumerate(range(0, k, 256)):
            dcode[:, first:first + 256] = np.rint(np.ldexp(residual[:, first:first + 256], 7 - se[:, g, None])).astype(np.int32)
            decoded[:, first:first + 256] = np.ldexp(dcode[:, first:first + 256].astype(np.float32), se[:, g, None] - 7)
        assert np.abs(dcode).max() <= 64
        assert exact_squared(residual) <= fraction(a['residual_bound']) ** 2
        assert exact_squared(residual.astype(float) - decoded) <= fraction(a['residual_encoding_bound']) ** 2
        assert fraction(a['residual_encoding_bound']) == fraction(a['residual_bound']) / 128
        for g, first in enumerate(range(0, k, 256)):
            assert exact_squared(decoded[:, first:first + 256]) <= fraction(a['residual_block_bounds'][g]) ** 2
        # Receiving outputs and exact kernel errors are immutable parent
        # evidence, not recomputed and mislabeled as runtime observer work.
        assert F(*map(int, measured_old['high_kernel_error_squared'])) <= fraction(result['cheap_high_radius']) ** 2
        assert F(*map(int, measured_old['low_kernel_error_squared'])) <= fraction(result['cheap_low_radius']) ** 2
        kernel = Replay().primitive('add', result['cheap_high_radius'], result['cheap_low_radius'])
        words += compare_words(np.array(kernel), a['kernel_radius'])
        zlo, zhi = Replay().norm(native['low_output'])
        words += compare_words(np.array([zlo, zhi]), a['low_norm_bounds'])
        rng = np.random.Generator(np.random.PCG64(1712000 + 100 * index))
        signs = 2 * rng.integers(0, 2, (16, 127, n), dtype=np.int8)[:, :63] - 1
        lookup = np.repeat(we, 256)[:k]
        wc = np.ldexp(weight.astype(float), -lookup).astype(np.int64)
        quant = int(np.frexp(np.abs(residual[residual != 0]))[1].min()) - 8 if np.any(residual) else 0
        di = np.ldexp(residual.astype(float), -quant).astype(np.int64)
        np.testing.assert_array_equal(np.ldexp(di.astype(float), quant), residual)
        inaccurate = []
        for bank, recorded in enumerate(result['banks']):
            coefficient = signs[bank].astype(float) @ wc.astype(float)
            assert n * 127 < 2 ** 53
            np.testing.assert_array_equal(coefficient, coefficient.astype(np.int64))
            vc = np.empty((63, k), dtype=np.int64)
            exponents = []
            for g, first in enumerate(range(0, k, 256)):
                c = coefficient[:, first:first + 256]
                maximum = np.max(np.abs(c))
                e = math.ceil(math.log2(float(maximum) / 127)) if maximum else 0
                vc[:, first:first + 256] = np.rint(np.ldexp(c, -e)).astype(np.int64)
                exponents.append(e + we[g])
            assert list(map(int, exponents)) == recorded['observer_exponents']
            assert recorded['observer_codes']['sha256'] == sha256(vc.astype(np.int32).tobytes()).hexdigest()
            assert recorded['residual_codes']['sha256'] == sha256(dcode.tobytes()).hexdigest()
            values = np.empty((63, k), dtype=np.float32)
            delta = np.empty_like(values)
            original = np.ldexp(coefficient, lookup).astype(np.float32)
            observation = np.zeros((m, 63), dtype=np.float32)
            for g, first in enumerate(range(0, k, 256)):
                values[:, first:first + 256] = np.ldexp(vc[:, first:first + 256].astype(np.float32), exponents[g])
                product = dcode[:, first:first + 256].astype(np.int64) @ vc[:, first:first + 256].T
                assert np.abs(product).max() < 2 ** 24
                observation += np.ldexp(product.astype(np.float32), se[:, g, None] - 7 + exponents[g])
                assert exact_squared(values[:, first:first + 256]) <= fraction(recorded['block_norms'][g]) ** 2
            delta[:] = original - values
            assert not np.any(values.view(np.uint32) & 65535) and not np.any(delta.view(np.uint32) & 65535)
            words += compare_words(observation, a['observations'][bank])
            # Independent exact dyadic product, including all V coefficient
            # rounding, gives a pathwise observer error on each retained bank.
            vi = np.ldexp(coefficient, lookup - min(we)).astype(np.int64)
            assert int(np.abs(di).max(initial=0)) * int(np.abs(vi).max(initial=0)) * k < 2 ** 62
            truth = di @ vi.T
            error2 = squared_difference(observation, truth, quant + min(we))
            for control in range(3):
                assert error2 <= fraction(a['observation_radius'][bank, control]) ** 2
                bounds += 1
            for position, matrix in enumerate((values, delta)):
                exact_gram, exponent = integer_gram(matrix)
                native_gram = np.zeros((63, 63), dtype=np.float32)
                for first in range(0, k, 128):
                    tile = matrix[:, first:first + 128].T
                    product = tile[:, :, None] * tile[:, None, :]
                    native_gram += np.add.accumulate(product, axis=0, dtype=np.float32)[-1]
                words += compare_words(native_gram, a['native_grams'][bank, position])
                gram_entries += native_gram.size
                gersh2 = F(int(np.max(np.abs(exact_gram).sum(axis=1)))) * F(2) ** exponent
                control = 2 if position == 0 else 1
                assert fraction(a['descriptors'][bank, control, position]) ** 2 >= gersh2
                assert fraction(a['descriptors'][bank, 0, position]) ** 2 >= exact_squared(matrix)
            observer = Replay()
            total = np.float32(0)
            for d, v in zip(a['residual_block_bounds'], recorded['block_norms'], strict=True):
                total = observer.primitive('add', total, observer.primitive('mul', d, v))
            native_radius = observer.primitive('mul', encode(gamma(j)), total)
            words += compare_words(np.array(native_radius), a['native_observation_radius'][bank])
            for control in range(4):
                scalar = Replay()
                v, d = a['descriptors'][bank, control]
                r1 = scalar.primitive('mul', a['residual_encoding_bound'], np.float32(v))
                r2 = scalar.primitive('mul', a['residual_bound'], np.float32(d))
                radius = scalar.primitive('add', scalar.primitive('add', r1, r2), native_radius)
                words += compare_words(np.array(radius), a['observation_radius'][bank, control])
                for scope, table in enumerate(result['tables']):
                    assert table == old['tables'][scope]
                    for budget, tolerance in enumerate(report['budgets']):
                        replay = Replay()
                        upper = replay.norm(observation)[1]
                        summed = replay.primitive('add', upper, radius)
                        squared = replay.primitive('mul', summed, summed)
                        statistical = replay.primitive('sqrt', replay.primitive('div', squared, table['lower_sum']))
                        lhs = replay.primitive('add', statistical, kernel)
                        eps = F(tolerance)
                        rhs = replay.primitive('mul', encode(eps / (1 + eps), False), zlo, up=False)
                        replay.work['compare'] += 1
                        assert bool(lhs <= rhs and rhs > 0) == bool(a['accepted'][control, scope, budget, bank])
                        words += compare_words(np.array([lhs, rhs]), np.array([a['gate_lhs'][control, scope, budget, bank], a['gate_rhs'][control, scope, budget, bank]]))
                        assert dict(replay.work) == recorded['gate_work'][control][scope][budget]
                        ledger = Counter(result['common_work']) + Counter(recorded['observer_work'][control]) + replay.work
                        assert sum(ledger[key] for key in OPS) == a['runtime_primitive_operations'][control, scope, budget, bank]
                        decisions += 1
                assert sum(recorded['preparation_work'][control].get(key, 0) for key in OPS) == a['prepared_primitive_operations'][control, bank]
            inaccurate.append(str(error2))
        bh, bl, qb, gb = 2 * h * panels * 128 ** 2, 2 * j * 256 * panels * 128, 2 * j * 256 * 128, 2 * h * 128 ** 2
        for variant in range(6):
            row, pack, visits, paid = ((True, 1, 1, False), (True, 1, 1, True), (False, 1, 1, True),
                (False, 2, 2, True), (False, 2, 1, True), (True, 2, 2, True))[variant]
            prep = (pack * 63 * panels * h if row else k * panels) / (visits * (result['full_rows'] or m) * h * panels)
            extra = (bh if row else 2 * panels * 128 ** 2) / (visits * groups) if paid else 0
            multiplier = pack / visits
            for control, grams in enumerate((0, 1, 2, 0)):
                base = j / h + j / (h * panels) + prep + multiplier * grams * 63 / ((result['full_rows'] or m) * panels)
                on = base < 1
                assert on == bool(a['enabled'][variant, control])
                expected = np.where(a['accepted'][control], base, 1 + base) if on else np.ones(a['accepted'][control].shape)
                np.testing.assert_array_equal(expected, a['issue_cost'][variant, control])
                lower = (np.where(a['accepted'][control], bl - bh, bl) + qb + multiplier * grams * gb) / groups
                upper = np.full(lower.shape, (bl + qb + multiplier * grams * gb) / groups) if groups > 1 else lower
                program = np.stack((lower, upper), axis=-1) + extra if on else np.zeros(lower.shape + (2,))
                np.testing.assert_array_equal(program, a['extra_program_bytes'][variant, control])
                work = a['runtime_primitive_operations'][control] + a['prepared_primitive_operations'][control] * multiplier / groups
                np.testing.assert_array_equal(work if on else np.zeros_like(work), a['total_primitive_operations'][variant, control])
                np.testing.assert_array_equal(a['served_low'][variant, control], a['accepted'][control] & on)
        native_error = F(*map(int, measured_old['native_low_high_error_squared']))
        reference_norm = F(*map(int, measured_old['native_high_norm_squared']))
        violations = [[int(np.count_nonzero(a['accepted'][:3, :, b])) if native_error > F(tol) ** 2 * reference_norm else 0]
                      for b, tol in enumerate(report['budgets'])]
        measured.append(dict(index=index, exact_observer_error_squared=inaccurate,
                             empirical_inaccurate_certificate_admissions=violations))
    iz.close()
    nz.close()
    audit = dict(status='passed', observer_and_scalar_words=words, native_gram_entries=gram_entries,
        exact_pathwise_observer_enclosures=bounds, decisions_replayed=decisions,
        complete_cost_arrays_replayed=True, scalar_scope='Gate operations replayed independently; other primitive ledgers summed, not fully independently rederived',
        measured_cases=measured, report_sha256=sha256(report_path.read_bytes()).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        limitation='No RNG implementation, custom hardware, population reliability, complete schedule, final task or physical energy proof')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({key: value for key, value in audit.items() if key != 'measured_cases'}), flush=True)


if __name__ == '__main__':
    main()
