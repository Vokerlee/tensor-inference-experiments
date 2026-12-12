"""Independent scalar Fraction replay of all retained linear action intervals.

Imports neither the new producer nor its interval implementation. All input,
fixed-weight and candidate identities are checked against immutable parents.
No receiving matrix multiplication is performed by this auditor either.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor
from full_operator_geometry import reconstruct_w8
from norm_probe_sampling import candidate
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    report_bytes = (args.output / 'report.json').read_bytes()
    report = json.loads(report_bytes)
    assert report['status'] == 'complete' and report['group_width'] == 256
    assert not report['extra_runtime_or_offline_receiving_gemm']
    assert not report['native_neural_energy_schedule_or_novelty_validated']
    assert report['experiments'] == dict(commit=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), dirty=False)
    for name, value in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == value
    parents = ('2026-12-11-full-output-inputs', '2026-12-12-native-generic-gate')
    (inputs, iz), (prior_manifest, pz) = [capsule(name) for name in parents]
    assert report['parents'] == dict(zip(parents, [inputs['capsule_sha256'], prior_manifest['capsule_sha256']], strict=True))
    previous = json.loads(pz.read('report.json'))
    assert report['parameters'] == previous['parameters']
    assert len(inputs['cases']) == len(previous['cases']) == len(report['cases']) == 8
    prepared = {}
    total_outputs = total_opportunities = 0
    for spec, old, record in zip(inputs['cases'], previous['cases'], report['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert record['index'] == old['index'] == index
        assert record['family'] == spec['family']
        x = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False))
        assert array_identity(x.astype(float)) == spec['baseline_source_identity']
        q = candidate(x.astype(float)).astype(np.float32)
        assert array_identity(q) == record['native_candidate_identity'] == old['native_candidate_identity']
        if wi not in prepared:
            ws = inputs['weight_selection']['cases'][wi]
            raw = cached_tensor(args.transient_cache, ws, report['parameters']['cases'][wi], 'weight')
            w, exponents = reconstruct_w8(raw.reshape(raw.shape[0], -1))
            coefficients, lengths = [], []
            for g, first in enumerate(range(0, w.shape[1], 256)):
                codes = np.ldexp(w[:, first:first + 256], -exponents[g]).astype(np.int32)
                n = codes.shape[1]
                pairs = []
                for row in codes:
                    s = sum(int(c) for c in row)
                    d = sum(abs(n * int(c) - s) for c in row)
                    pairs.append((s, d))
                coefficients.append(pairs)
                lengths.append(n)
            prepared[wi] = (array_identity(w), exponents, coefficients, lengths)
        identity, exponents, coefficients, lengths = prepared[wi]
        assert identity == record['fixed_weight_identity'] == old['fixed_weight_identity']
        expected_shape = [128, 768, 192] if index < 2 else [16, 2880, 1152]
        assert record['shape'] == expected_shape
        assert record['logical_group_lengths'] == lengths
        assert record['static_coefficient_values'] == 2 * expected_shape[2] * len(lengths)
        assert record['live_statistic_values_per_source_row'] == 3 * len(lengths)
        assert record['conditional_source_header_bytes_if_three_fp32_fields_per_group'] == 12 * len(lengths)
        assert record['exact_descriptor_precision_is_not_a_native_fp32_contract']
        raw = (args.output / record['statistics']).read_bytes()
        assert sha256(raw).hexdigest() == record['statistics_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        assert arrays['center_numerators'].shape == arrays['radius_numerators'].shape == (expected_shape[0], expected_shape[2])
        np.testing.assert_array_equal(arrays['logical_group_lengths'], lengths)
        np.testing.assert_array_equal(arrays['weight_exponents'], exponents)
        for g, pairs in enumerate(coefficients):
            np.testing.assert_array_equal(arrays['weight_code_sums'][:, g], [p[0] for p in pairs])
            np.testing.assert_array_equal(arrays['weight_code_deviation_numerators'][:, g], [p[1] for p in pairs])
        opportunities = zeros = 0
        best, infinite = F(), False
        for row in range(len(x)):
            centers, radii = [], []
            for g, first in enumerate(range(0, x.shape[1], 256)):
                errors = [F(float(q[row, i])) - F(float(x[row, i]))
                          for i in range(first, first + lengths[g])]
                values = (sum(errors, F()), min(errors), max(errors))
                assert [str(v) for v in values] == arrays['residual_sum_min_max'][row, g].tolist()
                scale = F(2) ** exponents[g]
                centers.append(values[0] * scale / lengths[g])
                radii.append((values[2] - values[1]) * scale / (2 * lengths[g]))
            denominator = 2 ** int(arrays['denominator_powers'][row])
            for output in range(expected_shape[2]):
                t = sum((coefficients[g][output][0] * centers[g] for g in range(len(lengths))), F())
                a = sum((coefficients[g][output][1] * radii[g] for g in range(len(lengths))), F())
                assert F(int(arrays['center_numerators'][row, output]), denominator) == t
                assert F(int(arrays['radius_numerators'][row, output]), denominator) == a
                assert a >= 0
                opportunities += abs(t) > a
                zeros += a == 0
                if a:
                    best = max(best, abs(t) / a)
                elif t:
                    infinite = True
        outputs = expected_shape[0] * expected_shape[2]
        assert record['summary'] == dict(outputs=outputs,
            nonzero_correction_opportunities=opportunities, no_action=outputs - opportunities,
            zero_radius=zeros, maximum_abs_center_over_radius='infinite' if infinite else str(best))
        total_outputs += outputs
        total_opportunities += opportunities
        print(json.dumps(dict(index=index, independently_replayed_outputs=outputs)), flush=True)
    assert report['total_outputs'] == total_outputs
    assert report['total_opportunities'] == total_opportunities
    audit = dict(status='passed', cases=8, exact_intervals=total_outputs,
        opportunities=total_opportunities, all_sources_candidates_weights_statistics_and_summaries_checked=True,
        receiving_gemm_used=False, report_sha256=sha256(report_bytes).hexdigest(),
        auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Optimistic rho=0 information ceiling; no native, task, energy, schedule or novelty proof')
    (args.output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    iz.close()
    pz.close()


if __name__ == '__main__':
    main()
