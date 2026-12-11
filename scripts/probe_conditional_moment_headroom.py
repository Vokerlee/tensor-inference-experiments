"""Screen conditional finite-rounding bounds on already-owned receiver panels.

Every true denominator and bias product is an unpaid research oracle, forbidden
to the proposed runtime gate. FP64 preparation is not a hardware certificate.
No new inference, models, captures, task-quality or energy measurement.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest, round_bf16
from experiment_evidence import source_provenance
from probe_receiver_witness_headroom import prepare, quantize
from receiver_witness_inputs import cases


ROOT = Path(__file__).resolve().parents[1]
BITS = (4, 6, 8)
P = 256


def finite_counts(values, scale):
    magnitude = np.abs(values) / scale
    whole = np.floor(magnitude)
    fraction = magnitude - whole
    positive = np.floor(P * fraction).astype(np.int16)
    negative = P - np.ceil(P * fraction).astype(np.int16)
    noninteger_negative = (values < 0) & (fraction > 0)
    lower = np.where(values < 0, -whole, whole) - noninteger_negative
    counts = np.where(noninteger_negative, negative, positive)
    assert np.all((counts >= 0) & (counts < P))
    return lower, counts


def collect(values, weight, diagonal, bits):
    shape = (len(values), (values.shape[1] + 255) // 256)
    group_variance = np.zeros(shape)
    group_maximum = np.zeros(shape)
    measured_bias = np.zeros(shape)
    bias_cap = np.zeros(shape)
    exact_mean = np.zeros(shape)
    group_mean = np.zeros(shape)
    fourth_upper = np.zeros(shape)
    probabilities = np.empty(values.shape, np.int16)
    exponents = np.empty(shape, np.int32)
    bias = np.zeros_like(values)
    for group, start in enumerate(range(0, values.shape[1], 256)):
        stop = min(start + 256, values.shape[1])
        block = values[:, start:stop]
        _, exponent = quantize(block, bits, 1)
        scale = np.where(np.max(np.abs(block), axis=1, keepdims=True) == 0,
                         1, np.exp2(exponent))
        lower, counts = finite_counts(block, scale)
        probability = counts.astype(np.float64) / P
        variance = np.square(scale) * probability * (1 - probability)
        bias[:, start:stop] = scale * (lower + probability) - block
        maximum = float(np.max(diagonal[start:stop]))
        group_variance[:, group] = variance.sum(axis=1)
        group_maximum[:, group] = variance.max(axis=1)
        measured_bias[:, group] = np.square(bias[:, start:stop]).sum(axis=1)
        bias_cap[:, group] = (stop - start) * np.square(scale[:, 0] / P)
        exact_mean[:, group] = variance @ diagonal[start:stop]
        group_mean[:, group] = maximum * group_variance[:, group]
        fourth_upper[:, group] = maximum ** 2 * np.square(scale[:, 0]) * group_variance[:, group]
        probabilities[:, start:stop] = counts
        exponents[:, group] = exponent[:, 0]
    # This full bias product is a research-only expectation control.
    bias_output_squared = np.square(bias @ weight.T).sum(axis=1)
    return dict(group_variance=group_variance, group_maximum=group_maximum,
                measured_bias=measured_bias, bias_cap=bias_cap, exact_mean=exact_mean,
                group_mean=group_mean, fourth_upper=fourth_upper, exponents=exponents,
                bias_output_squared=bias_output_squared,
                probability_identity=array_identity(probabilities))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path,
                        default=ROOT / 'results/receiver-witness-headroom-20261210')
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'probe_receiver_witness_headroom.py', 'receiver_witness_inputs.py',
        'frozen_affine9_sources.py', 'pinned_receiver_inputs.py', 'bounded_bf16_parameters.py',
        'experiment_evidence.py', 'array_evidence_audit.py'
    ))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    reference = json.loads((args.reference / 'report.json').read_text())
    assert reference['status'] == 'complete'
    _, tiny = finite_counts(np.array([[-2.0 ** -100, 2.0 ** -100, -1.0, 0.0]]), 1)
    assert tiny.tolist() == [[255, 0, 0, 0]]
    report = dict(status='running', **provenance, scope=__doc__,
                  probability_denominator=P, bits=BITS, cases=[],
                  risks=[0.05, 0.01, 0.001], relative_budgets=[0.005, 0.01, 0.02, 0.05],
                  reference_report_sha256=digest(args.reference / 'report.json'))
    cache = {}
    for number, (old, (tags, source, weight)) in enumerate(zip(reference['cases'], cases(), strict=True)):
        assert all(old[key] == value for key, value in tags.items())
        x = round_bf16(source.astype(np.float32)).astype(np.float64)
        identity = array_identity(weight)['sha256']
        if identity not in cache:
            cache.clear()
            cache[identity] = prepare(weight)
        w, _, gershgorin, spectral, _ = cache[identity]
        assert array_identity(w) == old['fixed_weight_identity']
        assert array_identity(x) == old['baseline_source_identity']
        diagonal = np.square(w).sum(axis=0)
        with np.load(args.reference / old['statistics'], allow_pickle=False) as saved:
            denominator = saved['reference_squared'].copy()
            rne_error = saved['actual_error_squared'].copy()
        statistics = [collect(x, w, diagonal, bits) for bits in BITS]
        attachment = args.output / f'case{number:03d}.npz'
        arrays = {key: np.stack([record[key] for record in statistics])
                  for key in statistics[0] if key != 'probability_identity'}
        arrays.update(reference_squared=denominator, rne_error_squared=rne_error)
        np.savez_compressed(attachment, **arrays)
        mean = arrays['group_mean'].sum(axis=2)
        vmax = arrays['group_maximum'].max(axis=2)
        fourth = arrays['fourth_upper'].sum(axis=2)
        sr_expected = arrays['exact_mean'].sum(axis=2) + arrays['bias_output_squared']
        curves = []
        for gamma_name, gamma in [('gershgorin', gershgorin), ('spectral_numerical', spectral)]:
            variance_upper = 2 * gamma * vmax * mean + fourth
            for measured, bias_name in [(False, 'bias_cap'), (True, 'measured_bias')]:
                bias = gamma * arrays[bias_name].sum(axis=2)
                for alpha in report['risks']:
                    row_radius = np.sqrt(bias) + np.sqrt(mean + np.sqrt(variance_upper * (1 - alpha) / alpha))
                    cohort_radius = np.sqrt(bias.sum(axis=1)) + np.sqrt(mean.sum(axis=1) + np.sqrt(variance_upper.sum(axis=1) * (1 - alpha) / alpha))
                    for epsilon in report['relative_budgets']:
                        row_admit = np.square(row_radius) <= epsilon ** 2 * denominator[None]
                        cohort_admit = np.square(cohort_radius) <= epsilon ** 2 * denominator.sum()
                        rne_admit = rne_error.sum(axis=1) <= epsilon ** 2 * denominator.sum()
                        sr_mean_admit = sr_expected.sum(axis=1) <= epsilon ** 2 * denominator.sum()
                        curves.append(dict(gamma=gamma_name, measured_bias=measured, alpha=alpha,
                                           relative_budget=epsilon, row_admissions=row_admit.sum(axis=1).tolist(),
                                           cohort_admissions=cohort_admit.tolist(),
                                           rne_cohort_feasible=rne_admit.tolist(),
                                           sr_mean_cohort_feasible=sr_mean_admit.tolist()))
        report['cases'].append(dict(**tags, selected_matrix_shape=[len(x), x.shape[1], 128],
                                    gamma_gershgorin=gershgorin, gamma_spectral_numerical=spectral,
                                    probability_identities=[record['probability_identity'] for record in statistics],
                                    statistics=attachment.name, statistics_sha256=digest(attachment),
                                    curves=curves))
        print(json.dumps(dict(case=number, network=tags['network'], rows=len(x))), flush=True)
    assert len(report['cases']) == 20
    report['status'] = 'complete'
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='complete', cases=20)))


if __name__ == '__main__':
    main()
