"""Known pair-coupled ingress versus strong RNE on eight retained full receivers.

No random trials or new neural inference. Receiving products below are offline
MSE controls; none is proposed as an extra runtime observer.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bf16_probability_counts import probability_counts
from bounded_remote_parameters import cached_tensor, download_cases
from coupled_ingress_moments import pair_metadata, variances
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from probe_norm_probe_sampling import capsule
from probe_receiver_witness_headroom import quantize


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-12-native-generic-gate')
BITS = (4, 6, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'coupled_ingress_moments.py', 'bf16_probability_counts.py',
        'bounded_remote_parameters.py', 'full_operator_geometry.py', 'probe_norm_probe_sampling.py',
        'probe_receiver_witness_headroom.py', 'array_evidence_audit.py', 'experiment_evidence.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    (inputs, iz), (prior_manifest, pz) = [capsule(name) for name in PARENTS]
    previous = json.loads(pz.read('report.json'))
    report = dict(status='running', scope=__doc__, **provenance, bits=BITS,
        parents={PARENTS[0]: inputs['capsule_sha256'], PARENTS[1]: prior_manifest['capsule_sha256']},
        cases=[], law='Known CoSR adjacent activation pairs, independent pair seeds, P256 finite marginals',
        reference='Same exact-real linear operator on the immutable fixed W8 baseline',
        arithmetic='FP64 numerical MSE diagnostics; exact integer pair Grams and Q256 correlation ceiling',
        receiving_products_are_offline_only=True, local_or_full_model_inference=False,
        runtime_receiving_gemm_observer=False, new_algorithm_or_native_task_energy_claim=False)
    save_report(args.output / 'report.json', report)
    parameters = download_cases(inputs['weight_selection'], args.transient_cache)
    assert parameters == previous['parameters']
    report['parameters'] = parameters
    prepared, aggregates = {}, {}
    for spec, old in zip(inputs['cases'], previous['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']
        x = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False)).astype(float)
        assert array_identity(x) == spec['baseline_source_identity']
        if wi not in prepared:
            ws = inputs['weight_selection']['cases'][wi]
            raw = cached_tensor(args.transient_cache, ws, parameters['cases'][wi], 'weight')
            w, we = reconstruct_w8(raw.reshape(raw.shape[0], -1))
            prepared[wi] = w, pair_metadata(w, we)
        w, meta = prepared[wi]
        assert array_identity(w) == old['fixed_weight_identity']
        words = (x.astype('<f4').view('<u4') >> 16).astype('<u2')
        all_counts, all_exponents, all_independent, all_coupled = [], [], [], []
        all_lower, all_bias, all_rne = [], [], []
        for bits in BITS:
            q, bias = np.empty_like(x), np.empty_like(x)
            counts, exponents = [], []
            for first in range(0, x.shape[1], 256):
                block = x[:, first:first + 256]
                nearest, exponent = quantize(block, bits, 1)
                lower, count = probability_counts(words[:, first:first + 256], exponent)
                q[:, first:first + 256] = nearest
                bias[:, first:first + 256] = np.ldexp(lower.astype(float) + count / 256, exponent) - block
                counts.append(count)
                exponents.append(exponent[:, 0])
            if bits == 8:
                assert array_identity(q.astype(np.float32)) == old['native_candidate_identity']
            count, exponent = np.concatenate(counts, axis=1), np.stack(exponents, axis=1)
            independent, coupled, lower = variances(count, exponent, meta)
            # OFFLINE expectation and RNE controls, never runtime observer work.
            bias_squared = np.square(bias @ w.T).sum(axis=1)
            rne_squared = np.square((q - x) @ w.T).sum(axis=1)
            all_counts.append(count)
            all_exponents.append(exponent)
            all_independent.append(independent)
            all_coupled.append(coupled)
            all_lower.append(lower)
            all_bias.append(bias_squared)
            all_rne.append(rne_squared)
        bias, rne = np.stack(all_bias), np.stack(all_rne)
        independent, coupled, lower = [np.stack(v) + bias for v in (all_independent, all_coupled, all_lower)]
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, counts=np.stack(all_counts),
            source_exponents=np.stack(all_exponents), gram_codes=meta['gram_codes'],
            pair_weight_exponents=meta['pair_exponents'], bias_squared=bias, rne_squared=rne,
            independent_mse=independent, coupled_mse=coupled, receiver_ceiling_lower=lower)
        sums = np.stack((rne.sum(axis=1), independent.sum(axis=1), coupled.sum(axis=1)))
        aggregates.setdefault(spec['family'], np.zeros_like(sums))[:] += sums
        record = dict(index=index, family=spec['family'], shape=[len(x), x.shape[1], len(w)],
            fixed_weight_identity=array_identity(w),
            maximum_correlation_squared=meta['maximum_correlation_squared'],
            correlation_upper_q256=meta['correlation_upper_q256'],
            coupled_better_than_rne_rows=(coupled < rne).sum(axis=1).tolist(),
            sums_rne_independent_coupled=sums.tolist(),
            ideal_uniform_bytes_per_row=dict(rne=0, independent=x.shape[1], paired=x.shape[1] // 2),
            sign_tag_bytes_per_row_if_uncached=x.shape[1] // 16,
            lower_bits_do_not_change_the_proposed_int8_k256_geometry=True,
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest())
        report['cases'].append(record)
        save_report(args.output / 'report.json', report)
        print(json.dumps({k: record[k] for k in ('index', 'family', 'correlation_upper_q256', 'coupled_better_than_rne_rows', 'sums_rne_independent_coupled')}), flush=True)
    report['families'] = {name: dict(sums_rne_independent_coupled=sums.tolist(),
        independent_over_rne=(sums[1] / sums[0]).tolist(), coupled_over_rne=(sums[2] / sums[0]).tolist(),
        coupled_over_independent=(sums[2] / sums[1]).tolist()) for name, sums in aggregates.items()}
    report['passes_prespecified_further_work_gate'] = any(
        any(value < 1 for value in family['coupled_over_rne']) for family in report['families'].values())
    report['status'] = 'complete'
    save_report(args.output / 'report.json', report)
    iz.close()
    pz.close()


if __name__ == '__main__':
    main()
