"""Independent integer-Gram, remaining-row, gate and resource replay.

No profile/gate/price producer helper is imported. A previously independent
reader/quantizer reconstructs the fixed W8; every Gram entry is recomputed
with int64 rather than the producer's binary64 BLAS product.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from audit_full_operator_geometry import load_tensor, prepare


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    p = ROOT / 'reports/statistics' / name
    manifest = json.loads((p / 'manifest.json').read_text()); raw = (p / 'evidence.zip').read_bytes()
    assert sha256(raw).hexdigest() == manifest['capsule_sha256']
    z = zipfile.ZipFile(io.BytesIO(raw)); assert set(z.namelist()) == set(manifest['members'])
    for name, identity in manifest['members'].items():
        assert sha256(z.read(name)).hexdigest() == identity
    return manifest, z


def stats(directory, record):
    raw = (directory / record['statistics']).read_bytes()
    assert sha256(raw).hexdigest() == record['statistics_sha256']
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        return {name: a[name] for name in a.files}


def independent_prices(a, shape, full_rows):
    m, k, n = shape; p = (n + 127) // 128; kh = (k + 127) // 128; kl = (k + 255) // 256
    scope = full_rows or m; g = scope // m; h = np.arange(1, p + 1)
    high_pad, low_pad = kh * 128, kl * 256
    general = 3 * scope * k + 3 * n * k + 4 * scope * n + 8 * scope * 128 * h + 64 * scope
    argument = m * (2 * high_pad + low_pad) + 256 * low_pad
    result = 2 * scope * 128 * 4
    capacity = (general <= 64 * 1024 ** 2) & (argument <= 2 * 1024 ** 2) & (result <= 2 * 1024 ** 2)
    enabled = (kl / kh + h / p < 1) & capacity
    raw = m * (h * (kh + kl) + (p - h) * np.where(a, kl, kh)); issued = np.where(enabled, raw, m * kh * p)
    bh, bl = 2 * high_pad * 128 * p, 2 * low_pad * 128 * p
    lo = np.where(a, bl - bh + bh * h / p, bl * h / p) / g
    hi = np.full(a.shape, bl / g) if g > 1 else lo
    vlo = np.broadcast_to(2 * k * 128 * h / g, a.shape)
    vhi = np.full(a.shape, 2 * k * 128 * p / g) if g > 1 else vlo
    sl = np.broadcast_to(kl * h / g, a.shape); sh = np.full(a.shape, kl * p / g) if g > 1 else sl
    source = np.where(enabled, m * k * (3 * h + (p - h) * np.where(a, 1, 2)), 2 * m * k * p)
    padding = np.where(enabled, m * (h * (2 * (high_pad - k) + low_pad - k) + (p - h) * np.where(a, low_pad - k, 2 * (high_pad - k))), 2 * m * p * (high_pad - k))
    return dict(issue_cost=issued / (m * kh * p), raw_issue_cost=raw / (m * kh * p), served_low=a & enabled,
        enabled=enabled, extra_pe_program_bytes=np.stack((lo, hi), axis=-1) * enabled[..., None],
        valid_k_extra_pe_program_bytes=np.stack((vlo, vhi), axis=-1) * enabled[..., None],
        extra_tile_setups=np.stack((sl, sh), axis=-1) * enabled[..., None],
        lhs_issue_bytes=issued * 256, fp32_return_bytes=issued * 512,
        general_to_argument_source_bytes=source, generated_argument_padding_bytes=padding,
        source_quantization_read_bytes=2 * m * k * enabled, candidate_write_bytes=m * k * enabled,
        source_norm_elements=2 * m * k * enabled, general_reservation_bytes=general, capacity_legal=capacity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    raw = (args.directory / 'report.json').read_bytes(); report = json.loads(raw)
    assert report['status'] == 'complete' and not report['bias_included'] and not report['new_model_execution']
    assert not report['unsampled_groups_replicated'] and report['spectral_metadata_is_unpaid_numerical_control']
    for name, identity in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == identity
    names = ('2026-12-11-full-output-inputs', '2026-12-11-column-query-screen', '2026-12-11-useful-row-queries', '2026-12-11-full-output-opportunity')
    parents = [load(name) for name in names]
    for name, (m, _) in zip(names, parents, strict=True):
        assert m['capsule_sha256'] == report['parent_capsules'][name]
    inputs = parents[0][0]; _, cz, rz, gz = [z for _, z in parents]
    column, rows, prior = [json.loads(z.read('report.json')) for z in (cz, rz, gz)]
    assert report['parameters'] == prior['parameters']
    profiles = {}; gram_entries = gamma_values = decisions = counters = 0
    for wi, (spec, record) in enumerate(zip(inputs['weight_selection']['cases'], report['weights'], strict=True)):
        original = load_tensor(args.transient_cache, spec, report['parameters']['cases'][wi], 'weight')
        weight, exponents = prepare(original.reshape(original.shape[0], -1))
        assert exponents == record['exponents'] and sha256(weight.tobytes()).hexdigest() == record['fixed_weight_identity']['sha256']
        emin = min(exponents); integer = np.ldexp(weight, -emin).astype(np.int64)
        np.testing.assert_array_equal(np.ldexp(integer.astype(float), emin), weight)
        maximum = max(abs(int(integer.min())), abs(int(integer.max())))
        n, k = weight.shape; partial = k * maximum ** 2; row_bound = n * partial
        assert partial < 2 ** 53 and row_bound < 2 ** 63
        assert record['proof'] == dict(common_exponent=emin, maximum_integer_coefficient=maximum,
            binary64_partial_absolute_bound=partial, int64_row_sum_absolute_bound=row_bound,
            gram_entries=n * n, preprocessing_gram_macs=n * n * k)
        # Full independent integer product, not sampled entries.
        gram = integer @ integer.T
        assert sha256(gram.astype('<i8', copy=False).tobytes()).hexdigest() == record['integer_gram_sha256']
        a = stats(args.directory, record); panels = (n + 127) // 128
        absolute = np.abs(gram)
        for policy in range(2):
            remaining = list(range(panels))
            for prefix in range(panels + 1):
                ids = [i for i in range(n) if i // 128 in remaining]
                sums = np.zeros(n, dtype=np.int64)
                if ids:
                    sums[ids] = absolute[np.ix_(ids, ids)].sum(axis=1, dtype=np.int64)
                np.testing.assert_array_equal(sums, a['remaining_rowsums'][policy, prefix])
                value = int(sums.max()); assert value == int(a['gamma_integer'][policy, prefix])
                exact = F(value) * F(2) ** (2 * emin)
                assert F.from_float(float(a['gamma_exact'][policy, prefix])) == exact
                encoded = np.float32(float(exact)); word = int(np.asarray(encoded).view(np.uint32))
                while F.from_float(float(np.asarray(word, dtype=np.uint32).view(np.float32))) < exact:
                    word += 1
                assert word == int(a['gamma_fp32_up'][policy, prefix].view(np.uint32))
                assert word == 0 or 0 < (word >> 23) < 255
                if ids:
                    numerical = np.linalg.eigvalsh(np.ldexp(gram[np.ix_(ids, ids)].astype(float), 2 * emin))[-1]
                    assert np.isclose(numerical, a['spectral_oracle'][policy, prefix], rtol=1e-10, atol=1e-12)
                else:
                    assert a['spectral_oracle'][policy, prefix] == 0
                gamma_values += 1
                if not remaining:
                    break
                if policy == 0:
                    chosen = remaining[0]
                else:
                    candidates = []
                    for block in remaining:
                        keep = [i for i in ids if i // 128 != block]
                        gamma = int(absolute[np.ix_(keep, keep)].sum(axis=1, dtype=np.int64).max()) if keep else 0
                        candidates.append((gamma, block))
                    chosen = min(candidates)[1]
                assert chosen == int(a['order'][policy, prefix])
                remaining.remove(chosen)
        assert record['descriptor_bytes_per_order'] == 4 * (panels + 1) + 2 * panels
        profiles[wi] = a; gram_entries += gram.size
    sc = []; sp = []; ss = []; ac = []; ap = []; aset = []
    for record, old, row in zip(report['cases'], column['cases'], rows['cases'], strict=True):
        index = record['index']; assert old['index'] == row['index'] == index
        wi = record['weight_index']; profile = profiles[wi]
        a = stats(args.directory, record)
        with np.load(io.BytesIO(cz.read(old['statistics'])), allow_pickle=False) as z:
            error = z['panel_error_squared'].copy(); ref = z['panel_reference_squared'].copy()
        with np.load(io.BytesIO(rz.read(row['statistics'])), allow_pickle=False) as z:
            d2 = z['residual_norm_squared'].copy()
        modes, panels = error.shape
        for mode in range(modes):
            for order, perm in enumerate(profile['order']):
                for bound, name in enumerate(('gamma_exact', 'gamma_fp32_up', 'spectral_oracle')):
                    best = float('inf')
                    for count in range(panels + 1):
                        observed = float(error[mode, perm[:count]].sum())
                        current = observed + float(d2[mode].sum()) * float(profile[name][order, count])
                        best = min(best, current); lower = float(ref[perm[:count]].sum())
                        assert np.isclose(current, a['raw_error_upper'][mode, order, bound, count], rtol=1e-12, atol=1e-12)
                        assert np.isclose(best, a['running_error_upper'][mode, order, bound, count], rtol=1e-12, atol=1e-12)
                        assert best >= error[mode].sum() * (1 - 1e-12)
                        for b, eps in enumerate((.005, .01, .02, .05)):
                            for den in range(2):
                                yl = lower if den == 0 else float(ref.sum())
                                accepted = yl > 0 and best <= eps ** 2 * yl
                                assert accepted == bool(a['accepted_by_prefix'][mode, order, bound, b, den, count])
                                decisions += 1
        selected = a['accepted_by_prefix'][..., 1:]
        np.testing.assert_array_equal(selected, a['selected_decisions'])
        price = independent_prices(selected, record['layout']['shape'], record['layout']['full_rows'])
        for name, expected in price.items():
            np.testing.assert_array_equal(a[name], expected); counters += expected.size
        valid_counts = np.flatnonzero(price['enabled']) + 1
        adaptive_price = np.empty(a['adaptive_issue_cost'].shape)
        adaptive_program = np.empty(a['adaptive_extra_pe_program_bytes'].shape)
        adaptive_setup = np.empty_like(adaptive_program)
        for key in np.ndindex(a['adaptive_issue_cost'].shape):
            admitted = [int(h) for h in valid_counts if a['accepted_by_prefix'][key + (h,)]]
            count = admitted[0] if admitted else (int(valid_counts[-1]) if len(valid_counts) else 0)
            assert bool(a['adaptive_first_accepted'][key]) == bool(admitted)
            assert int(a['adaptive_queried_panels'][key]) == count
            slot = max(0, count - 1)
            adaptive_price[key] = price['issue_cost'][key + (slot,)] if count else 1.
            adaptive_program[key] = price['extra_pe_program_bytes'][key + (slot,)]
            adaptive_setup[key] = price['extra_tile_setups'][key + (slot,)]
        np.testing.assert_array_equal(adaptive_price, a['adaptive_issue_cost'])
        np.testing.assert_array_equal(adaptive_program, a['adaptive_extra_pe_program_bytes'])
        np.testing.assert_array_equal(adaptive_setup, a['adaptive_extra_tile_setups'])
        if record['network'] == 'sana':
            sc.append(price['issue_cost'][0, :, :, 3, 0]); sp.append(price['extra_pe_program_bytes'][0, :, :, 3, 0]); ss.append(price['extra_tile_setups'][0, :, :, 3, 0])
            ac.append(adaptive_price[0, :, :, 3, 0]); ap.append(adaptive_program[0, :, :, 3, 0]); aset.append(adaptive_setup[0, :, :, 3, 0])
    summary = report['sana_unweighted_controls']; mc = np.stack(sc).mean(axis=0); mp = np.stack(sp).mean(axis=0); ms = np.stack(ss).mean(axis=0)
    np.testing.assert_array_equal(mc, summary['fixed_issue_prices']); assert summary['primary_issue'] == float(mc[0, 1, 0])
    np.testing.assert_array_equal(np.stack(ac).mean(axis=0), summary['adaptive_issue_prices'])
    for group, c, p, s in [('paid_sensitivity', mc, mp, ms), ('adaptive_paid_sensitivity', np.stack(ac).mean(axis=0), np.stack(ap).mean(axis=0), np.stack(aset).mean(axis=0))]:
        for item in summary[group]:
            expected = c[..., None] + item['programming_price'] * p / (16 * 23 * 9 * 256) + item['setup_price'] * s / (16 * 23 * 9)
            np.testing.assert_array_equal(expected, item['mean_prices'])
    assert gram_entries == report['integer_gram_entries'] and decisions == report['prefix_decisions']
    for _, z in parents:
        z.close()
    audit = dict(status='passed', report_sha256=sha256(raw).hexdigest(), weights=4, cases=8,
        integer_gram_entries_replayed=gram_entries, gamma_prefix_values=gamma_values,
        prefix_decisions=decisions, counter_values=counters,
        scope='independent int64 Gram/full rowsums/FP32 metadata/gates/resources; spectral LAPACK control remains numerical; no device/task/energy guarantee')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
