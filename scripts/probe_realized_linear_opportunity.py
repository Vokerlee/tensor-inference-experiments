"""Can the exact grouped residual interval act on eight retained real inputs?

This optimistic action ceiling uses the complete old output domains and fixed
W8 baseline. No receiving GEMM, new model, new capture or task score is needed.
Only the same four bounded weight intervals are re-fetched on the hosted runner.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor, download_cases
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from native_receiving_kernels import reconstructed_source, source_codes
from probe_norm_probe_sampling import capsule
from realized_linear_opportunity import (aligned_intervals, residual_statistics,
                                         summary, weight_metadata)


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-12-native-generic-gate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'realized_linear_opportunity.py', 'native_receiving_kernels.py',
        'native_scalar_gate.py', 'bounded_remote_parameters.py', 'full_operator_geometry.py',
        'probe_norm_probe_sampling.py', 'array_evidence_audit.py', 'experiment_evidence.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    (inputs, iz), (prior_manifest, pz) = [capsule(name) for name in PARENTS]
    previous = json.loads(pz.read('report.json'))
    assert len(inputs['cases']) == len(previous['cases']) == 8
    report = dict(status='running', scope=__doc__, **provenance,
        parents={PARENTS[0]: inputs['capsule_sha256'], PARENTS[1]: prior_manifest['capsule_sha256']},
        cases=[], group_width=256, candidate='Unchanged nearest-even per-row K256 POT A8',
        arithmetic='Exact rational residual statistics and dyadic integer T/A; zero receiving allowance',
        extra_runtime_or_offline_receiving_gemm=False, no_action_condition='abs(T) <= A',
        implication='Any sound arithmetic allowance or outward widening preserves these no-action cases',
        population='Eight saved groups: ConvNeXt 2x128 rows, SANA 6x16 rows; full N192/1152; not 20 panels or all three old families',
        native_neural_energy_schedule_or_novelty_validated=False)
    save_report(args.output / 'report.json', report)
    parameters = download_cases(inputs['weight_selection'], args.transient_cache)
    assert parameters == previous['parameters']
    report['parameters'] = parameters
    prepared = {}
    for spec, old in zip(inputs['cases'], previous['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert old['index'] == index
        x = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False))
        assert array_identity(x.astype(float)) == spec['baseline_source_identity']
        if wi not in prepared:
            ws = inputs['weight_selection']['cases'][wi]
            original = cached_tensor(args.transient_cache, ws, parameters['cases'][wi], 'weight')
            weight, we = reconstruct_w8(original.reshape(original.shape[0], -1))
            codes = np.empty(weight.shape, dtype=np.int32)
            for g, first in enumerate(range(0, weight.shape[1], 256)):
                codes[:, first:first + 256] = np.ldexp(weight[:, first:first + 256], -we[g]).astype(np.int32)
            s, d, n = weight_metadata(codes)
            prepared[wi] = (array_identity(weight), we, s, d, n)
        weight_identity, we, s, d, n = prepared[wi]
        assert weight_identity == old['fixed_weight_identity']
        qc, qe = source_codes(x)
        q = reconstructed_source(qc, qe)
        assert array_identity(q) == old['native_candidate_identity']
        stats = residual_statistics(x, q)
        centers, radii, powers = aligned_intervals(s, d, stats, we, n)
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename,
            center_numerators=centers, radius_numerators=radii, denominator_powers=powers,
            residual_sum_min_max=np.array([[[str(v) for v in group] for group in row]
                                           for row in stats], dtype='<U120'),
            weight_code_sums=s, weight_code_deviation_numerators=d,
            weight_exponents=np.array(we, dtype=np.int32), logical_group_lengths=np.array(n))
        result = summary(centers, radii)
        record = dict(index=index, family=spec['family'], shape=[len(x), x.shape[1], len(s)],
            fixed_weight_identity=weight_identity, native_candidate_identity=array_identity(q),
            logical_group_lengths=n, summary=result,
            static_coefficient_values=2 * len(s) * len(n),
            live_statistic_values_per_source_row=3 * len(n),
            conditional_source_header_bytes_if_three_fp32_fields_per_group=12 * len(n),
            exact_descriptor_precision_is_not_a_native_fp32_contract=True,
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest())
        report['cases'].append(record)
        save_report(args.output / 'report.json', report)
        print(json.dumps(dict(index=index, family=spec['family'], **result)), flush=True)
    report['total_outputs'] = sum(r['summary']['outputs'] for r in report['cases'])
    report['total_opportunities'] = sum(r['summary']['nonzero_correction_opportunities'] for r in report['cases'])
    report['status'] = 'complete'
    save_report(args.output / 'report.json', report)
    iz.close()
    pz.close()


if __name__ == '__main__':
    main()
