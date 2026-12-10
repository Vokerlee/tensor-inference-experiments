"""Independently replay saved receiver-bound opportunities using Torch FP64.

No producer import, model inference, download or new capture. The eigensolve is
a numerical diagnostic, not a certified finite-arithmetic bound. Saved-panel
quality and count statements do not imply whole-network or device-energy facts.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from receiver_witness_inputs import cases


ROOT = Path(__file__).resolve().parents[1]


def reconstruct(values, bits, dimensions):
    maximum = values.abs().amax(dim=dimensions, keepdim=True)
    limit = (1 << (bits - 1)) - 1
    step = torch.exp2(torch.ceil(torch.log2(torch.where(maximum > 0, maximum / limit,
                                                       torch.ones_like(maximum)))))
    # Exact comparisons correct the logarithm near a power-of-two boundary.
    while torch.any(maximum > limit * step):
        step = torch.where(maximum > limit * step, step * 2, step)
    while torch.any((maximum > 0) & (maximum <= limit * step / 2)):
        step = torch.where((maximum > 0) & (maximum <= limit * step / 2), step / 2, step)
    result = torch.round(values / step) * step
    assert torch.all((result / step).abs() <= limit)
    return result


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text())
    assert report['status'] == 'complete'
    for name, expected in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == expected
    totals = defaultdict(lambda: {'cases': 0, 'rows': 0, 'budgets': {
        str(epsilon): {'actual': [0, 0, 0], 'ideal': [0, 0, 0], 'gershgorin': [0, 0, 0]}
        for epsilon in report['relative_budgets']
    }})
    count = 0
    for record, (tags, source, weight) in zip(report['cases'], cases(), strict=True):
        count += 1
        assert tags['network'] == record['network']
        for key, value in tags.items():
            assert record[key] == value
        attachment = args.directory / record['statistics']
        assert sha256(attachment.read_bytes()).hexdigest() == record['statistics_sha256']
        with np.load(attachment, allow_pickle=False) as data:
            x = torch.from_numpy(source.astype(np.float32)).to(torch.bfloat16).to(torch.float64)
            raw_weight = torch.tensor(weight, dtype=torch.float64)
            w = torch.cat([reconstruct(raw_weight[:, start:start + 256], 8, (0, 1))
                           for start in range(0, raw_weight.shape[1], 256)], dim=1)
            assert [len(x), x.shape[1], len(w)] == record['selected_matrix_shape']
            gram = w @ w.T
            equal(gram.numpy(), data['gram'])
            gershgorin = gram.abs().sum(dim=1).max().item()
            ideal = torch.linalg.eigvalsh(gram)[-1].item()
            equal(ideal, record['ideal_spectral_squared'])
            equal(gershgorin, record['gershgorin_squared'])
            norm = (x @ w.T).square().sum(dim=1).numpy()
            equal(norm, data['reference_squared'])
            errors, residuals = [], []
            for index, bits in enumerate((4, 6, 8)):
                candidate = torch.cat([reconstruct(x[:, start:start + 256], bits, (1,))
                                       for start in range(0, x.shape[1], 256)], dim=1)
                delta = candidate - x
                errors.append((delta @ w.T).square().sum(dim=1).numpy())
                residuals.append(delta.square().sum(dim=1).numpy())
                equal(errors[-1], data['actual_error_squared'][index])
                equal(residuals[-1], data['source_delta_squared'][index])
            family = totals[record['network']]
            family['cases'] += 1
            family['rows'] += len(x)
            for curve in record['curves']:
                epsilon = curve['relative_budget']
                threshold = epsilon * epsilon * norm[None]
                actual = np.asarray(errors) <= threshold
                ideal_allowed = ideal * np.asarray(residuals) <= threshold
                gersh_allowed = gershgorin * np.asarray(residuals) <= threshold
                # Decisions are compared exactly; no acceptance slack is added.
                assert actual.sum(axis=1).tolist() == curve['actual_feasible_rows']
                assert ideal_allowed.sum(axis=1).tolist() == curve['ideal_denominator_admissions']
                assert gersh_allowed.sum(axis=1).tolist() == curve['gershgorin_denominator_admissions']
                assert not np.any(ideal_allowed & ~actual)
                assert not np.any(gersh_allowed & ~actual)
                static = next((bits for index, bits in enumerate((4, 6, 8))
                               if actual[index].all()), 16)
                assert static == curve['best_static_precision_for_saved_rows']
                aggregate = family['budgets'][str(epsilon)]
                for key, allowed in [('actual', actual), ('ideal', ideal_allowed),
                                     ('gershgorin', gersh_allowed)]:
                    aggregate[key] = [a + int(b) for a, b in
                                      zip(aggregate[key], allowed.sum(axis=1))]
    assert count == len(report['cases']) == 20
    print(json.dumps(dict(status='complete', independently_replayed_cases=count,
                          families=dict(totals))))


if __name__ == '__main__':
    main()
