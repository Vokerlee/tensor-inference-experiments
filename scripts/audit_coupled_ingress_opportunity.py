"""Independent four-outcome replay of paired ingress MSE diagnostics.

No imports from the new producer or moment module. The archived source/grid
and fixed W8 baseline remain immutable. Extended-precision products are
offline controls, not native certificates or runtime observers.
"""

import argparse
from fractions import Fraction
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


def close(actual, expected):
    # Numerical diagnostic agreement only, never a native safety tolerance.
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    raw_report = (args.output / 'report.json').read_bytes()
    report = json.loads(raw_report)
    assert report['status'] == 'complete' and report['bits'] == list(BITS)
    assert report['receiving_products_are_offline_only'] and not report['runtime_receiving_gemm_observer']
    assert not report['local_or_full_model_inference'] and not report['new_algorithm_or_native_task_energy_claim']
    assert report['experiments'] == dict(commit=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), dirty=False)
    for name, value in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == value
    (inputs, iz), (prior_manifest, pz) = [capsule(name) for name in (
        '2026-12-11-full-output-inputs', '2026-12-12-native-generic-gate')]
    previous = json.loads(pz.read('report.json'))
    assert report['parents'] == {'2026-12-11-full-output-inputs': inputs['capsule_sha256'],
                                '2026-12-12-native-generic-gate': prior_manifest['capsule_sha256']}
    assert report['parameters'] == previous['parameters']
    assert len(report['cases']) == len(inputs['cases']) == len(previous['cases']) == 8
    families, checked_rows = {}, 0
    for spec, old, record in zip(inputs['cases'], previous['cases'], report['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert record['index'] == old['index'] == index and record['family'] == spec['family']
        x = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False)).astype(float)
        assert array_identity(x) == spec['baseline_source_identity']
        ws = inputs['weight_selection']['cases'][wi]
        original = cached_tensor(args.transient_cache, ws, report['parameters']['cases'][wi], 'weight')
        w, we = reconstruct_w8(original.reshape(original.shape[0], -1))
        assert array_identity(w) == record['fixed_weight_identity'] == old['fixed_weight_identity']
        assert record['shape'] == [len(x), x.shape[1], len(w)]
        raw = (args.output / record['statistics']).read_bytes()
        assert sha256(raw).hexdigest() == record['statistics_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
        assert a['gram_codes'].shape == (x.shape[1] // 2, 3)
        exact_maximum, rho_upper = Fraction(), 0
        for pair in range(x.shape[1] // 2):
            first = pair * 2
            exponent = we[first // 256]
            c0 = np.ldexp(w[:, first], -exponent).astype(np.int64)
            c1 = np.ldexp(w[:, first + 1], -exponent).astype(np.int64)
            gram = (int(c0 @ c0), int(c1 @ c1), int(c0 @ c1))
            assert tuple(a['gram_codes'][pair]) == gram and a['pair_weight_exponents'][pair] == exponent
            d, e, c = gram
            if d * e:
                exact_maximum = max(exact_maximum, Fraction(c * c, d * e))
                lo, hi = 0, 256
                while lo < hi:
                    mid = (lo + hi) // 2
                    if mid * mid * d * e >= 256**2 * c * c:
                        hi = mid
                    else:
                        lo = mid + 1
                rho_upper = max(rho_upper, lo)
            else:
                assert c == 0
        assert record['correlation_upper_q256'] == rho_upper
        assert record['maximum_correlation_squared'] == str(exact_maximum)
        gram = np.ldexp(a['gram_codes'].astype(np.longdouble), 2 * a['pair_weight_exponents'][:, None])
        sums = []
        for b, bits in enumerate(BITS):
            q, bias = np.empty(x.shape, dtype=np.longdouble), np.empty(x.shape, dtype=np.longdouble)
            scales = np.empty_like(x)
            for group, first in enumerate(range(0, x.shape[1], 256)):
                block = x[:, first:first + 256]
                maximum = np.abs(block).max(axis=1)
                exponents = np.array([0 if m == 0 else math.frexp(float(m))[1] - (bits - 1) for m in maximum])
                exponents += maximum > np.ldexp(np.full(len(x), 2**(bits - 1) - 1.), exponents)
                np.testing.assert_array_equal(a['source_exponents'][b, :, group], exponents)
                scale = np.exp2(exponents[:, None])
                lower, count = finite_counts(block, scale)
                np.testing.assert_array_equal(a['counts'][b, :, first:first + 256], count)
                q[:, first:first + 256] = np.rint(block / scale) * scale
                bias[:, first:first + 256] = (lower.astype(np.longdouble) + count.astype(np.longdouble) / 256) * scale - block.astype(np.longdouble)
                scales[:, first:first + 256] = scale
            if bits == 8:
                # Integer codes have one zero code; decode it with canonical +0.
                q[q == 0] = 0
                assert array_identity(q.astype(np.float32)) == old['native_candidate_identity']
            p, r = a['counts'][b, :, ::2].astype(np.longdouble) / 256, a['counts'][b, :, 1::2].astype(np.longdouble) / 256
            joint_coupled = np.where(gram[None, :, 2] >= 0, np.maximum(0, p + r - 1), np.minimum(p, r))
            values = []
            for joint in (p * r, joint_coupled):
                moment = np.zeros(len(x), dtype=np.longdouble)
                for u, v, mass in ((0, 0, 1 - p - r + joint), (1, 0, p - joint),
                                   (0, 1, r - joint), (1, 1, joint)):
                    assert np.all(mass >= 0)
                    left = (u - p) * scales[:, ::2]
                    right = (v - r) * scales[:, 1::2]
                    cost = gram[None, :, 0] * left**2 + gram[None, :, 1] * right**2 + 2 * gram[None, :, 2] * left * right
                    moment += (mass * cost).sum(axis=1)
                values.append(moment)
            bias_squared = np.square(bias @ w.T.astype(np.longdouble)).sum(axis=1)
            rne_squared = np.square((q - x) @ w.T.astype(np.longdouble)).sum(axis=1)
            close(a['bias_squared'][b], bias_squared)
            close(a['rne_squared'][b], rne_squared)
            for field, variance in zip(('independent_mse', 'coupled_mse'), values, strict=True):
                close(a[field][b], variance + bias_squared)
            close(a['receiver_ceiling_lower'][b], values[0] * (1 - rho_upper / 256) + bias_squared)
            assert int((a['coupled_mse'][b] < a['rne_squared'][b]).sum()) == record['coupled_better_than_rne_rows'][b]
            sums.append([rne_squared.sum(), (values[0] + bias_squared).sum(), (values[1] + bias_squared).sum()])
        sums = np.array(sums, dtype=np.longdouble).T
        close(record['sums_rne_independent_coupled'], sums)
        families.setdefault(spec['family'], np.zeros_like(sums))[:] += sums
        assert record['ideal_uniform_bytes_per_row'] == dict(rne=0, independent=x.shape[1], paired=x.shape[1] // 2)
        assert record['sign_tag_bytes_per_row_if_uncached'] == x.shape[1] // 16
        checked_rows += len(x) * len(BITS)
        print(json.dumps(dict(index=index, independently_replayed_rows=len(x) * len(BITS))), flush=True)
    for name, sums in families.items():
        family = report['families'][name]
        close(family['sums_rne_independent_coupled'], sums)
        for field, ratio in [('independent_over_rne', sums[1] / sums[0]),
                             ('coupled_over_rne', sums[2] / sums[0]),
                             ('coupled_over_independent', sums[2] / sums[1])]:
            close(family[field], ratio)
    assert report['passes_prespecified_further_work_gate'] == any(np.any(sums[2] < sums[0]) for sums in families.values())
    audit = dict(status='passed', cases=8, source_row_bit_cases=checked_rows,
        pair_laws_replayed_by_four_outcome_tables=True, all_counts_grams_ceilings_controls_and_summaries_checked=True,
        extended_precision_control_bits=int(np.finfo(np.longdouble).nmant),
        report_sha256=sha256(raw_report).hexdigest(), auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Numerical conditional-MSE diagnostic, not native arithmetic, final-task accuracy, energy or novelty')
    (args.output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    iz.close()
    pz.close()


if __name__ == '__main__':
    main()
