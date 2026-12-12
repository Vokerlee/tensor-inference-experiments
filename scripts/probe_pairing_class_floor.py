"""Can any packet-local independent-pair law beat an enclosed RNE reference?

Exact scalar comparisons on the unchanged saved inputs. All full Gram and
ordered receiving products are OFFLINE proof preparation/reference work.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor, download_cases
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from pairing_class_floor import (EPSILON, exact_floors, exact_reference_upper,
                                ordered_error_product, quantization_residual, receiver_metadata)
from probe_norm_probe_sampling import capsule
from probe_receiver_witness_headroom import quantize


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-12-native-generic-gate',
           '2026-12-12-coupled-ingress-opportunity')
BITS = (4, 6, 8)


def rational_array(rows):
    result = np.array([[str(value) for value in row] for row in rows])
    if result.dtype.itemsize > 4096:
        raise ValueError('Unexpectedly large exact scalar descriptor')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'pairing_class_floor.py', 'bounded_remote_parameters.py',
        'full_operator_geometry.py', 'probe_norm_probe_sampling.py',
        'probe_receiver_witness_headroom.py', 'array_evidence_audit.py', 'experiment_evidence.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    (inputs, iz), (_, nz), (_, pz) = parents
    native, paired = [json.loads(z.read('report.json')) for z in (nz, pz)]
    report = dict(status='running', scope=__doc__, **provenance, cases=[], bits=BITS,
        parents={name: manifest['capsule_sha256'] for name, (manifest, _) in zip(PARENTS, parents, strict=True)},
        class_contract='Any matching inside logical K256 packets, selected before independent pair coins; same finite P256 marginals; unpaired coordinates allowed',
        reference='Exact-real fixed W8 operator; exact scalar upper enclosure of ordered IEEE FP64 RNE error product',
        reference_kernel='Explicit NumPy FP64 multiply then ordered add over K; no BLAS, TF32 or reduced operand precision',
        upper_model=dict(unit_roundoff='1/9007199254740992', gamma='2K/(2^53-2K)', epsilon=str(EPSILON),
                         finite_bf16_operand_lattice='Nonzero products/sums >=2^-266; absolute sums <2^268 for K<=4096'),
        all_gram_and_receiving_products_offline_only=True, runtime_receiving_gemm_observer=False,
        native_task_energy_or_novel_algorithm_validated=False)
    save_report(args.output / 'report.json', report)
    parameters = download_cases(inputs['weight_selection'], args.transient_cache)
    assert parameters == paired['parameters'] == native['parameters']
    report['parameters'] = parameters
    prepared, families = {}, {}
    for spec, old_native, old_pair in zip(inputs['cases'], native['cases'], paired['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert old_native['index'] == old_pair['index'] == index
        x = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False)).astype(float)
        assert array_identity(x) == spec['baseline_source_identity']
        if wi not in prepared:
            ws = inputs['weight_selection']['cases'][wi]
            raw = cached_tensor(args.transient_cache, ws, parameters['cases'][wi], 'weight')
            w, we = reconstruct_w8(raw.reshape(raw.shape[0], -1))
            prepared[wi] = w, receiver_metadata(w, we)
        w, meta = prepared[wi]
        assert array_identity(w) == old_pair['fixed_weight_identity'] == old_native['fixed_weight_identity']
        parent_bytes = pz.read(old_pair['statistics'])
        assert sha256(parent_bytes).hexdigest() == old_pair['statistics_sha256']
        with np.load(io.BytesIO(parent_bytes), allow_pickle=False) as archive:
            counts, exponents, prior_rne = archive['counts'], archive['source_exponents'], archive['rne_squared']
        lower_rows, upper_rows, outputs, accumulators = [], [], [], []
        source_squares, observed_squares, radii, exclusions = [], [], [], []
        for b, bits in enumerate(BITS):
            q = np.empty_like(x)
            for group, first in enumerate(range(0, x.shape[1], 256)):
                nearest, exponent = quantize(x[:, first:first + 256], bits, 1)
                np.testing.assert_array_equal(exponent[:, 0], exponents[b, :, group])
                q[:, first:first + 256] = nearest
            if bits == 8:
                assert array_identity(q.astype(np.float32)) == old_native['native_candidate_identity']
            delta = quantization_residual(x, q)
            lower, words = exact_floors(counts[b], exponents[b], meta)
            observed = ordered_error_product(delta, w)  # OFFLINE reference only.
            upper_records, gamma = exact_reference_upper(delta, observed, meta['weight_squared'])
            upper = [r['upper'] for r in upper_records]
            np.testing.assert_allclose([float(r['observed_squared']) for r in upper_records], prior_rne[b], rtol=2e-11, atol=0)
            lower_rows.append(lower)
            upper_rows.append(upper)
            outputs.append(observed)
            accumulators.append(words)
            source_squares.append([r['source_squared'] for r in upper_records])
            observed_squares.append([r['observed_squared'] for r in upper_records])
            radii.append([r['radius_squared'] for r in upper_records])
            exclusions.append([l > u for l, u in zip(lower, upper, strict=True)])
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, column_code_squared=meta['diagonal'],
            correlation_q256=meta['correlation_q256'], maximizing_partner=meta['maximizing_partner'],
            source_floor_words=np.stack(accumulators), ordered_rne_error_output=np.stack(outputs),
            lower=rational_array(lower_rows), upper=rational_array(upper_rows),
            source_squared=rational_array(source_squares), observed_squared=rational_array(observed_squares),
            rounding_radius_squared=rational_array(radii), excluded=np.array(exclusions, dtype=bool))
        sums_lower = [sum(row, F()) for row in lower_rows]
        sums_upper = [sum(row, F()) for row in upper_rows]
        aggregate = families.setdefault(spec['family'], [[F() for _ in BITS], [F() for _ in BITS]])
        for b in range(len(BITS)):
            aggregate[0][b] += sums_lower[b]
            aggregate[1][b] += sums_upper[b]
        record = dict(index=index, family=spec['family'], shape=[len(x), x.shape[1], len(w)],
            fixed_weight_identity=array_identity(w), logical_lengths=meta['logical_lengths'],
            gram_identities=meta['gram_identities'], weight_squared=str(meta['weight_squared']), gamma=str(gamma),
            excluded_rows=np.count_nonzero(exclusions, axis=1).tolist(),
            maximum_correlation_q256=int(meta['correlation_q256'].max()),
            aggregate_lower=list(map(str, sums_lower)), aggregate_upper=list(map(str, sums_upper)),
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest())
        report['cases'].append(record)
        save_report(args.output / 'report.json', report)
        print(json.dumps({k: record[k] for k in ('index', 'family', 'excluded_rows', 'maximum_correlation_q256')}), flush=True)
    report['families'] = {name: dict(lower=list(map(str, lower)), upper=list(map(str, upper)),
        aggregate_excluded=[l > u for l, u in zip(lower, upper, strict=True)],
        lower_over_upper=[float(l / u) if u else None for l, u in zip(lower, upper, strict=True)])
        for name, (lower, upper) in families.items()}
    report['row_bit_cases'] = sum(r['shape'][0] * len(BITS) for r in report['cases'])
    report['excluded_row_bit_cases'] = sum(sum(r['excluded_rows']) for r in report['cases'])
    report['status'] = 'complete'
    save_report(args.output / 'report.json', report)
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
