"""Screen an unavailable best denominator before building a live norm observer.

All extra products and eigensolves are research references. They are forbidden
runtime decision inputs. This test measures isolated N128 panel errors, not
whole-network quality, native integer execution, cycles or hardware energy.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest, round_bf16
from experiment_evidence import source_provenance
from receiver_witness_inputs import cases


ROOT = Path(__file__).resolve().parents[1]
BITS = (4, 6, 8)
BUDGETS = (0.005, 0.01, 0.02, 0.05)


def quantize(values, bits, axis):
    maximum = np.max(np.abs(values), axis=axis, keepdims=True)
    qmax = 2 ** (bits - 1) - 1
    exponent = np.frexp(maximum)[1] - (bits - 1)
    exponent += maximum > np.ldexp(np.full_like(maximum, qmax), exponent)
    exponent = np.where(maximum == 0, 0, exponent)
    scale = np.where(maximum == 0, 1, np.ldexp(np.ones_like(maximum), exponent))
    codes = np.rint(values / scale).astype(np.int16)
    assert np.abs(codes).max(initial=0) <= qmax
    return codes * scale, exponent


def prepare(weight):
    reconstructed = np.empty_like(weight, dtype=np.float64)
    exponents = []
    for start in range(0, weight.shape[1], 256):
        block, exponent = quantize(weight[:, start:start + 256].astype(np.float64), 8, None)
        reconstructed[:, start:start + 256] = block
        exponents.append(int(exponent.item()))
    gram = reconstructed @ reconstructed.T
    assert gram.shape == (128, 128)
    eigenvalues = np.linalg.eigvalsh(gram)
    gershgorin = float(np.abs(gram).sum(axis=1).max())
    ideal = float(eigenvalues[-1])
    assert ideal <= gershgorin * (1 + 1e-12) or ideal == gershgorin == 0
    return reconstructed, gram, gershgorin, ideal, exponents


def accept(error_squared, reference_squared, epsilon):
    return error_squared <= epsilon * epsilon * reference_squared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'receiver_witness_inputs.py', 'frozen_affine9_sources.py',
        'pinned_receiver_inputs.py', 'bounded_bf16_parameters.py',
        'array_evidence_audit.py', 'experiment_evidence.py'
    ))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', **provenance, scope=__doc__,
                  activation_bits=BITS, relative_budgets=BUDGETS, cases=[],
                  limitations=[
                      'Selected N128 output panels and saved rows, not independent task benchmarks',
                      'Fixed POT W8 baseline; vision sources cast to BF16 before every comparison',
                      'Global operator-norm numerator with unavailable true output denominator is an opportunity control',
                      'FP64 eigmax/Gram calculations are numerical diagnostics, not a finite hardware certificate',
                      'No deployed lower-norm observer, ISA implementation or target energy/timing result',
                      'A4/A6 use INT8 execution geometry unless a different packing mechanism is explicitly added',
                  ])
    path = args.output / 'report.json'
    prepared_cache = {}
    for number, (tags, source, weight) in enumerate(cases()):
        x = round_bf16(source.astype(np.float32)).astype(np.float64)
        weight_hash = array_identity(weight)['sha256']
        if weight_hash not in prepared_cache:
            # Keep only one prepared panel resident; retained reports store statistics.
            prepared_cache.clear()
            prepared_cache[weight_hash] = prepare(weight)
        w, gram, gershgorin, ideal, exponents = prepared_cache[weight_hash]
        reference = x @ w.T
        reference_squared = np.square(reference).sum(axis=1)
        errors, deltas, codes, source_scales = [], [], [], []
        for bits in BITS:
            candidate = np.empty_like(x)
            scales = []
            for start in range(0, x.shape[1], 256):
                values, exponent = quantize(x[:, start:start + 256], bits, 1)
                candidate[:, start:start + 256] = values
                scales.append(exponent[:, 0])
            delta = candidate - x
            actual = delta @ w.T
            errors.append(np.square(actual).sum(axis=1))
            deltas.append(np.square(delta).sum(axis=1))
            codes.append(array_identity(candidate))
            source_scales.append(np.stack(scales, axis=1))
        error_squared, delta_squared = np.stack(errors), np.stack(deltas)
        gershgorin_squared = gershgorin * delta_squared
        ideal_squared = ideal * delta_squared
        assert np.all(error_squared <= ideal_squared * (1 + 1e-10) + np.finfo(np.float64).tiny)
        attachment = args.output / f'case{number:03d}.npz'
        np.savez_compressed(attachment, reference_squared=reference_squared,
                            source_delta_squared=delta_squared, actual_error_squared=error_squared,
                            gram=gram, source_pot_exponents=np.stack(source_scales),
                            weight_pot_exponents=np.array(exponents, np.int32))
        curves = []
        for epsilon in BUDGETS:
            actual_admissions = accept(error_squared, reference_squared[None], epsilon)
            ideal_admissions = accept(ideal_squared, reference_squared[None], epsilon)
            gershgorin_admissions = accept(gershgorin_squared, reference_squared[None], epsilon)
            assert not np.any(ideal_admissions & ~actual_admissions)
            assert not np.any(gershgorin_admissions & ~actual_admissions)
            static = next((bits for index, bits in enumerate(BITS) if actual_admissions[index].all()), 16)
            curves.append(dict(relative_budget=epsilon, actual_feasible_rows=actual_admissions.sum(axis=1).tolist(),
                               ideal_denominator_admissions=ideal_admissions.sum(axis=1).tolist(),
                               gershgorin_denominator_admissions=gershgorin_admissions.sum(axis=1).tolist(),
                               best_static_precision_for_saved_rows=static))
        record = dict(**tags, selected_matrix_shape=[len(x), x.shape[1], 128],
                      original_weight_identity=array_identity(weight), fixed_weight_identity=array_identity(w),
                      baseline_source_identity=array_identity(x), candidate_identities=codes,
                      source_changed_by_baseline_bf16_cast=int(np.count_nonzero(x != source)),
                      gershgorin_squared=gershgorin, ideal_spectral_squared=ideal,
                      exact_zero_reference_rows=int(np.count_nonzero(reference_squared == 0)),
                      statistics=attachment.name, statistics_sha256=digest(attachment), curves=curves,
                      baseline_bf16_array_vectors=len(x) * ((x.shape[1] + 127) // 128),
                      proposed_byte_array_vectors=len(x) * ((x.shape[1] + 255) // 256))
        report['cases'].append(record)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(case=number, network=tags['network'], rows=len(x), k=x.shape[1])), flush=True)
    assert len(report['cases']) == 20
    assert {row['network'] for row in report['cases']} == {'convnextv2', 'sana', 'ltx'}
    report['status'] = 'complete'
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='complete', cases=20, rows=sum(row['selected_matrix_shape'][0] for row in report['cases']))))


if __name__ == '__main__':
    main()
