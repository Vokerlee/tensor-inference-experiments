"""Optimistic admission ceiling for refinements of one deterministic term.

Setting a real source-error allowance to zero is generally invalid. This
offline monotone ceiling is not a deployable guard or an energy measurement.
All observation words, their radii, receiving bridges and contracts stay fixed.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiment_evidence import save_report, source_provenance
from native_scalar_gate import ScalarModel
from probe_native_generic_gate import load_arrays
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-12-observer-representations', '2026-12-12-observer-source-exactness')


def receiving_only_radius(receiving):
    # Preserve the same outward arithmetic sequence even for the oracle zero.
    return ScalarModel().operation('add', receiving, np.float32(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    provenance = source_provenance(ROOT, (Path(__file__).name, 'native_scalar_gate.py',
        'probe_native_generic_gate.py', 'probe_norm_probe_sampling.py', 'experiment_evidence.py'))
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    original, counted = [json.loads(z.read('report.json')) for _, z in parents]
    report = dict(status='running', scope=__doc__, **provenance,
        parents={name: manifest['capsule_sha256'] for name, (manifest, _) in zip(PARENTS, parents, strict=True)},
        assumptions='Nonnegative source allowance only; unchanged D8/observations/native observation radius/receiving bridge/candidate/random law/contracts',
        zero_source_is_a_valid_real_guard=False, measured_hardware_or_network_or_energy=False,
        budgets=original['budgets'], cases=[])
    for old, current in zip(original['cases'], counted['cases'], strict=True):
        previous = load_arrays(parents[0][1], old)
        actual = load_arrays(parents[1][1], current)
        possible = np.zeros(actual['accepted'].shape, dtype=bool)
        lhs, rhs = [np.zeros(possible.shape, dtype=np.float32) for _ in range(2)]
        radii = [receiving_only_radius(r) for r in (old['cheap_receiving_radius'], old['old_receiving_radius'])]
        for kind in range(2):
            for bridge in range(2):
                for scope, table in enumerate(old['tables']):
                    for budget, tolerance in enumerate(original['budgets']):
                        for bank in range(16):
                            pos = kind, bridge, scope, budget, bank
                            possible[pos], lhs[pos], rhs[pos] = ScalarModel().gate(previous['observations'][kind, bank],
                                previous['observation_radius'][kind, bank], radii[bridge], old['low_norm_bounds'][0], table, tolerance)
        assert np.all(~actual['accepted'] | possible)
        name = f"case{old['index']:02d}.npz"
        np.savez_compressed(args.output / name, optimistic_possible=possible, gate_lhs=lhs, gate_rhs=rhs,
                            zero_source_combined_radius=np.array(radii))
        record = dict(index=old['index'], family=old['family'],
            actual_primary=current['primary_admissions'], optimistic_primary=possible[:, :, 1, 3].sum(axis=-1).tolist(),
            actual_total=int(actual['accepted'].sum()), optimistic_total=int(possible.sum()),
            additional_possible=int(np.count_nonzero(possible & ~actual['accepted'])),
            statistics=name, statistics_sha256=sha256((args.output / name).read_bytes()).hexdigest())
        report['cases'].append(record)
        save_report(args.output / 'report.json', report)
        print(record, flush=True)
    report['status'] = 'complete'
    save_report(args.output / 'report.json', report)
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
