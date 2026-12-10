"""Replay saved moment diagnostics with BF16 bit fields and Torch arithmetic.

No producer import or model execution. Thresholds are compared without added
slack; FP64 value comparisons are diagnostics, not a hardware proof.
"""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_receiver_witness import reconstruct
from bf16_probability_counts import probability_counts
from receiver_witness_inputs import cases


def boundary_check():
    words = np.arange(65536, dtype=np.uint16)
    values = np.left_shift(words.astype(np.uint32), 16).view(np.float32)
    count = 0
    for exponent in (-100, -3, 0, 3, 100):
        scale = Fraction(2) ** exponent
        valid = np.isfinite(values) & (np.abs(values.astype(np.float64)) <= 127 * float(scale))
        selected, data = words[valid], values[valid]
        lower, probabilities = probability_counts(selected, exponent)
        for value, actual_lower, actual_count in zip(data, lower, probabilities):
            ratio = Fraction(float(value)) / scale
            expected_lower = ratio.numerator // ratio.denominator
            expected_count = (256 * (ratio - expected_lower)).numerator // (256 * (ratio - expected_lower)).denominator
            assert actual_lower == expected_lower and actual_count == expected_count
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text())
    assert report['status'] == 'complete' and report['probability_denominator'] == 256
    checked_words = boundary_check()
    total_rows = 0
    for row, (tags, source, weight) in zip(report['cases'], cases(), strict=True):
        assert all(row[key] == value for key, value in tags.items())
        raw = args.directory / row['statistics']
        assert sha256(raw.read_bytes()).hexdigest() == row['statistics_sha256']
        with np.load(raw, allow_pickle=False) as data:
            x = torch.tensor(source, dtype=torch.float32).to(torch.bfloat16)
            words = x.view(torch.int16).numpy().astype(np.uint16)
            x = x.to(torch.float64)
            raw_weight = torch.tensor(weight, dtype=torch.float64)
            w = torch.cat([reconstruct(raw_weight[:, k:k + 256], 8, (0, 1))
                           for k in range(0, raw_weight.shape[1], 256)], dim=1)
            diagonal = w.square().sum(dim=0)
            probability_arrays = []
            means, maxima, fourths, biases, caps = [], [], [], [], []
            for bit_index, bits in enumerate((4, 6, 8)):
                per_group = {key: [] for key in ('group_variance', 'group_maximum', 'measured_bias',
                                                'bias_cap', 'exact_mean', 'group_mean', 'fourth_upper')}
                bias = torch.zeros_like(x)
                counts_all = []
                for group, start in enumerate(range(0, x.shape[1], 256)):
                    stop = min(start + 256, x.shape[1])
                    block = x[:, start:stop]
                    maximum = block.abs().amax(dim=1, keepdim=True)
                    limit = (1 << (bits - 1)) - 1
                    step = torch.exp2(torch.ceil(torch.log2(torch.where(maximum > 0, maximum / limit,
                                                                      torch.ones_like(maximum)))))
                    while torch.any(maximum > step * limit):
                        step = torch.where(maximum > step * limit, step * 2, step)
                    while torch.any((maximum > 0) & (maximum <= step * limit / 2)):
                        step = torch.where((maximum > 0) & (maximum <= step * limit / 2), step / 2, step)
                    exponent = torch.frexp(step)[1].numpy() - 1
                    lower, counts = probability_counts(words[:, start:stop], exponent)
                    counts_all.append(counts)
                    probability = torch.from_numpy(counts).to(torch.float64) / 256
                    variance = step.square() * probability * (1 - probability)
                    bias[:, start:stop] = step * (torch.from_numpy(lower) + probability) - block
                    coefficient = diagonal[start:stop].max()
                    fields = dict(group_variance=variance.sum(dim=1), group_maximum=variance.max(dim=1).values,
                                  measured_bias=bias[:, start:stop].square().sum(dim=1),
                                  bias_cap=(stop - start) * (step[:, 0] / 256).square(),
                                  exact_mean=variance @ diagonal[start:stop],
                                  group_mean=coefficient * variance.sum(dim=1),
                                  fourth_upper=coefficient.square() * step[:, 0].square() * variance.sum(dim=1))
                    for key, value in fields.items():
                        per_group[key].append(value.numpy())
                actual_counts = np.concatenate(counts_all, axis=1)
                identity = row['probability_identities'][bit_index]
                assert identity['dtype'] == actual_counts.dtype.str
                assert identity['shape'] == list(actual_counts.shape)
                assert identity['sha256'] == sha256(actual_counts.tobytes(order='C')).hexdigest()
                for key, values in per_group.items():
                    np.testing.assert_allclose(np.stack(values, axis=1), data[key][bit_index], rtol=1e-10, atol=0)
                np.testing.assert_allclose((bias @ w.T).square().sum(dim=1).numpy(),
                                           data['bias_output_squared'][bit_index], rtol=1e-10, atol=0)
            mean = data['group_mean'].sum(axis=2)
            maximum = data['group_maximum'].max(axis=2)
            fourth = data['fourth_upper'].sum(axis=2)
            norm = data['reference_squared']
            for curve in row['curves']:
                gamma = row['gamma_gershgorin'] if curve['gamma'] == 'gershgorin' else row['gamma_spectral_numerical']
                variance = 2 * gamma * maximum * mean + fourth
                bias_name = 'measured_bias' if curve['measured_bias'] else 'bias_cap'
                bias = gamma * data[bias_name].sum(axis=2)
                alpha, epsilon = curve['alpha'], curve['relative_budget']
                row_radius = np.sqrt(bias) + np.sqrt(mean + np.sqrt(variance * (1 - alpha) / alpha))
                cohort_radius = np.sqrt(bias.sum(axis=1)) + np.sqrt(mean.sum(axis=1) + np.sqrt(variance.sum(axis=1) * (1 - alpha) / alpha))
                assert (row_radius ** 2 <= epsilon ** 2 * norm[None]).sum(axis=1).tolist() == curve['row_admissions']
                assert (cohort_radius ** 2 <= epsilon ** 2 * norm.sum()).tolist() == curve['cohort_admissions']
            total_rows += len(x)
    assert len(report['cases']) == 20 and total_rows == 1888
    print(json.dumps(dict(status='complete', boundary_word_scale_pairs=checked_words,
                          independently_replayed_cases=20, rows=total_rows)))


if __name__ == '__main__':
    main()
