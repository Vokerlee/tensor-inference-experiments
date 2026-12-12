"""Independent integer/Fraction audit of packet-local pair-class exclusions.

No imports from the new floor, producer or reference-envelope implementation.
All-j Gram inequalities and dyadic scalar enclosures are checked completely.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor
from full_operator_geometry import reconstruct_w8
from probe_conditional_moment_headroom import finite_counts
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
BITS = (4, 6, 8)
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-12-native-generic-gate',
           '2026-12-12-coupled-ingress-opportunity')


def dyadic_square_sum(values):
    parts = [float(v).as_integer_ratio() for v in values]
    denominator = max(d for _, d in parts)
    assert denominator & (denominator - 1) == 0
    numerator = sum(n * n * (denominator // d)**2 for n, d in parts)
    return F(numerator, denominator**2)


def check_bf16(values):
    f = values.astype(np.float32)
    assert np.isfinite(f).all() and np.array_equal(f.astype(float), values)
    assert not np.any(f.view(np.uint32) & 65535)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    report_bytes = (args.output / 'report.json').read_bytes()
    report = json.loads(report_bytes)
    assert report['status'] == 'complete' and report['bits'] == list(BITS)
    assert report['all_gram_and_receiving_products_offline_only']
    assert not report['runtime_receiving_gemm_observer'] and not report['native_task_energy_or_novel_algorithm_validated']
    assert report['experiments'] == dict(commit=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), dirty=False)
    for name, value in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == value
    assert np.finfo(np.float64).nmant == 52
    parents = [capsule(name) for name in PARENTS]
    (inputs, iz), (_, nz), (_, pz) = parents
    native, paired = [json.loads(z.read('report.json')) for z in (nz, pz)]
    assert report['parents'] == {name: m['capsule_sha256'] for name, (m, _) in zip(PARENTS, parents, strict=True)}
    assert report['parameters'] == paired['parameters'] == native['parameters']
    assert paired['bits'] == list(BITS)
    assert len(report['cases']) == len(inputs['cases']) == len(native['cases']) == len(paired['cases']) == 8
    epsilon, unit = F(1, 2**20), F(1, 2**53)
    assert report['upper_model']['epsilon'] == str(epsilon)
    assert report['upper_model']['unit_roundoff'] == str(unit)
    families, prepared = {}, {}
    cases = excluded_total = inequalities = 0
    for spec, old_native, old_pair, record in zip(inputs['cases'], native['cases'], paired['cases'], report['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert record['index'] == old_native['index'] == old_pair['index'] == index
        assert record['family'] == spec['family']
        x = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False)).astype(float)
        assert array_identity(x) == spec['baseline_source_identity']
        check_bf16(x)
        if wi not in prepared:
            ws = inputs['weight_selection']['cases'][wi]
            raw = cached_tensor(args.transient_cache, ws, report['parameters']['cases'][wi], 'weight')
            w, we = reconstruct_w8(raw.reshape(raw.shape[0], -1))
            check_bf16(w)
            grams, diagonal, identities, weight_squared = [], [], [], F()
            for group, first in enumerate(range(0, w.shape[1], 256)):
                c = np.ldexp(w[:, first:first + 256], -we[group])
                assert np.array_equal(c, np.rint(c)) and np.abs(c).max() <= 127
                # Different exact integer preparation path from the producer.
                gram = np.einsum('ni,nj->ij', c.astype(np.int64), c.astype(np.int64), optimize=False)
                grams.append(gram)
                diagonal.extend(int(v) for v in np.diag(gram))
                identities.append(array_identity(gram))
                weight_squared += sum(int(v) for v in np.diag(gram)) * F(2)**(2 * we[group])
            prepared[wi] = w, we, grams, diagonal, identities, weight_squared
        w, we, grams, diagonal, identities, weight_squared = prepared[wi]
        assert array_identity(w) == record['fixed_weight_identity'] == old_pair['fixed_weight_identity'] == old_native['fixed_weight_identity']
        assert record['shape'] == ([128, 768, 192] if index < 2 else [16, 2880, 1152])
        assert record['gram_identities'] == identities
        assert F(record['weight_squared']) == weight_squared
        assert record['logical_lengths'] == [len(g) for g in grams]
        gamma = 2 * x.shape[1] * unit / (1 - 2 * x.shape[1] * unit)
        assert F(record['gamma']) == gamma
        raw = (args.output / record['statistics']).read_bytes()
        assert sha256(raw).hexdigest() == record['statistics_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
        np.testing.assert_array_equal(a['column_code_squared'], diagonal)
        assert a['correlation_q256'].shape == a['maximizing_partner'].shape == (x.shape[1],)
        for group, gram in enumerate(grams):
            first, width = group * 256, len(gram)
            for i in range(width):
                r, witness = int(a['correlation_q256'][first + i]), int(a['maximizing_partner'][first + i])
                di = int(gram[i, i])
                assert 0 <= r <= 256
                if r:
                    assert first <= witness < first + width and witness != first + i
                    j = witness - first
                    dj, c = int(gram[j, j]), int(gram[i, j])
                    assert di * dj > 0 and (r - 1)**2 * di * dj < 256**2 * c * c
                else:
                    assert witness == -1
                for j in range(width):
                    if j == i:
                        continue
                    dj, c = int(gram[j, j]), int(gram[i, j])
                    assert r * r * di * dj >= 256**2 * c * c
                    if r:
                        h = witness - first
                        assert c * c * int(gram[h, h]) <= int(gram[i, h])**2 * dj
                    inequalities += 1
        assert record['maximum_correlation_q256'] == int(a['correlation_q256'].max())
        raw = pz.read(old_pair['statistics'])
        assert sha256(raw).hexdigest() == old_pair['statistics_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            parent_counts, parent_exponents, old_rne = archive['counts'], archive['source_exponents'], archive['rne_squared']
        sums_lower, sums_upper, exclusions = [], [], []
        for b, bits in enumerate(BITS):
            q = np.empty_like(x)
            for group, first in enumerate(range(0, x.shape[1], 256)):
                block = x[:, first:first + 256]
                maximum = np.abs(block).max(axis=1)
                exponents = np.array([0 if m == 0 else math.frexp(float(m))[1] - (bits - 1) for m in maximum])
                exponents += maximum > np.ldexp(np.full(len(x), 2**(bits - 1) - 1.), exponents)
                np.testing.assert_array_equal(exponents, parent_exponents[b, :, group])
                scale = np.exp2(exponents[:, None])
                _, count = finite_counts(block, scale)
                np.testing.assert_array_equal(count, parent_counts[b, :, first:first + 256])
                q[:, first:first + 256] = np.rint(block / scale) * scale
            q[q == 0] = 0
            check_bf16(q)
            if bits == 8:
                assert array_identity(q.astype(np.float32)) == old_native['native_candidate_identity']
            active = q != 0
            assert np.all(np.signbit(x[active]) == np.signbit(q[active]))
            assert np.all(np.abs(x[active]) <= 2 * np.abs(q[active]))
            assert np.all(np.abs(q[active]) <= 2 * np.abs(x[active]))
            delta = q - x
            check_bf16(delta)
            observed = a['ordered_rne_error_output'][b]
            assert observed.shape == (len(x), len(w)) and observed.dtype == np.dtype('<f8')
            assert np.isfinite(observed).all()
            # Bounded output chunks preserve the ordered prefix arithmetic.
            for first in range(0, len(w), 128):
                terms = delta[:, :, None] * w[None, first:first + 128, :].transpose(0, 2, 1)
                np.cumsum(terms, axis=1, out=terms)
                np.testing.assert_array_equal(terms[:, -1], observed[:, first:first + 128])
            lower_rows, upper_rows, excluded = [], [], []
            for row in range(len(x)):
                lower = F()
                for group, first in enumerate(range(0, x.shape[1], 256)):
                    total, fractional = 0, F()
                    for i in range(first, first + len(grams[group])):
                        k, r, d = int(parent_counts[b, row, i]), int(a['correlation_q256'][i]), diagonal[i]
                        term = (256 - r) * d * k * (256 - k)
                        total += term
                        fractional += F(256 - r, 256) * d * F(k * (256 - k), 256**2)
                    assert 0 <= total < 2**55 and total == int(a['source_floor_words'][b, row, group])
                    lower += fractional * F(2)**(2 * (we[group] + int(parent_exponents[b, row, group])))
                source_squared = dyadic_square_sum(delta[row])
                observed_squared = dyadic_square_sum(observed[row])
                radius_squared = gamma**2 * source_squared * weight_squared
                upper = (1 + epsilon) * observed_squared + (1 + 1 / epsilon) * radius_squared
                for key, expected in [('lower', lower), ('upper', upper), ('source_squared', source_squared),
                                      ('observed_squared', observed_squared), ('rounding_radius_squared', radius_squared)]:
                    assert F(str(a[key][b, row])) == expected
                assert bool(a['excluded'][b, row]) == (lower > upper)
                lower_rows.append(lower)
                upper_rows.append(upper)
                excluded.append(lower > upper)
            np.testing.assert_allclose([float(F(str(v))) for v in a['observed_squared'][b]], old_rne[b], rtol=2e-11, atol=0)
            sums_lower.append(sum(lower_rows, F()))
            sums_upper.append(sum(upper_rows, F()))
            exclusions.append(sum(excluded))
        assert record['excluded_rows'] == exclusions
        assert record['aggregate_lower'] == list(map(str, sums_lower))
        assert record['aggregate_upper'] == list(map(str, sums_upper))
        family = families.setdefault(spec['family'], [[F() for _ in BITS], [F() for _ in BITS]])
        for b in range(len(BITS)):
            family[0][b] += sums_lower[b]
            family[1][b] += sums_upper[b]
        cases += len(x) * len(BITS)
        excluded_total += sum(exclusions)
        print(json.dumps(dict(index=index, independently_replayed_exclusions=exclusions)), flush=True)
    for name, (lower, upper) in families.items():
        actual = report['families'][name]
        assert actual['lower'] == list(map(str, lower)) and actual['upper'] == list(map(str, upper))
        assert actual['aggregate_excluded'] == [l > u for l, u in zip(lower, upper, strict=True)]
        assert actual['lower_over_upper'] == [float(l / u) if u else None for l, u in zip(lower, upper, strict=True)]
    assert report['row_bit_cases'] == cases and report['excluded_row_bit_cases'] == excluded_total
    audit = dict(status='passed', row_bit_cases=cases, excluded_row_bit_cases=excluded_total,
        ordered_column_comparisons=inequalities, all_integer_gram_bounds_witnesses_and_rational_enclosures_checked=True,
        ordered_reference_replayed_by_chunked_prefix=True, actual_native_arithmetic_certified=False,
        report_sha256=sha256(report_bytes).hexdigest(), auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Exact scalar comparisons under the declared IEEE FP64 reference model; same finite marginals and independent packet-local pairs only')
    (args.output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
