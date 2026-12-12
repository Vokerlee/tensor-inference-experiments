"""Parameterless BF16 grid-count gate on unchanged observer evidence.

No weights, model execution, new signs, ranks or fitted tolerances. The old
source encoding remains paid; proposed fused reads are a separate scenario.
"""

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from experiment_evidence import save_report, source_provenance
from native_receiving_kernels import reconstructed_source, source_codes
from native_scalar_gate import ScalarModel
from observer_representations import resource_prices
from observer_source_exactness import finite_words, off_grid, primitive_count, source_radius
from probe_bank_preparation import preparation_profiles
from probe_native_generic_gate import BUDGETS, load_arrays
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-12-native-generic-gate',
           '2026-12-12-observer-representations')


def finite_checks(output):
    words = finite_words()
    x = (words.astype(np.uint32) << 16).view(np.float32).reshape(-1, 1)
    masks = [off_grid(x, np.full(x.shape, e, dtype=np.int32))[0][:, 0] for e in (-20, 0, 20)]
    rows = []
    for sign in (-1, 1):
        for mantissa in range(128, 256):
            value = sign * F(mantissa, 128)
            for exponent in range(-6, 11):
                coarse, fine = F(2) ** exponent, F(2) ** (exponent - 7)
                q = round(value / coarse)
                dc, xc = round((q * coarse - value) / fine), round(value / fine)
                assert dc == 128 * q - xc and abs(dc) <= 64
                assert q * coarse - value - dc * fine == xc * fine - value
                rows.append((sign, mantissa, exponent, q, dc, xc))
    np.savez_compressed(output / 'finite.npz', words=words, masks=np.array(masks),
                        rounding_cases=np.array(rows, dtype=np.int64))
    return dict(words=len(words), predicate_cases=3 * len(words), rounding_cases=len(rows),
                exponents=[-20, 0, 20],
                domain='All normal BF16 words and signed zeros; normalized exact rounding cases use unbounded q, not a clipping/overflow guarantee',
                odd_translation_mutation_rejected=round(F(1, 2)) != 1 - round(F(1, 2)),
                statistics='finite.npz', statistics_sha256=sha256((output / 'finite.npz').read_bytes()).hexdigest())


def run_case(spec, old, native, source, previous, output):
    code, se = source_codes(source)
    q = reconstructed_source(code, se)
    assert array_identity(q) == native['native_candidate_identity']
    dc = np.empty(source.shape, dtype=np.int32)
    for g, first in enumerate(range(0, source.shape[1], 256)):
        dc[:, first:first + 256] = np.rint(np.ldexp((q[:, first:first + 256].astype(float) -
            source[:, first:first + 256]), 7 - se[:, g, None])).astype(np.int32)
    assert array_identity(dc) == old['residual_code_identity']
    mask, counts, counter_work = off_grid(source, se)
    rho, blocks, radius_work = source_radius(counts, se, native['receiving_bridge']['weight_norm_up']['256'])
    old_rho = previous['source_radius'].item()
    used = np.minimum(np.float32(old_rho), rho)
    work = counter_work + radius_work + Counter(compare=1)
    combined, bridges = [], []
    for bridge, receiving in enumerate((old['cheap_receiving_radius'], old['old_receiving_radius'])):
        old_add, new_add = ScalarModel(), ScalarModel()
        old_add.operation('add', receiving, old_rho)
        combined.append(new_add.operation('add', receiving, used))
        base = Counter(old['bridge_work'][bridge])
        base.subtract(old_add.work)
        assert all(v >= 0 for v in base.values())
        bridges.append(base + work + new_add.work)
    accepted = np.zeros(previous['accepted'].shape, dtype=bool)
    lhs, rhs = [np.zeros(accepted.shape, dtype=np.float32) for _ in range(2)]
    runtime = np.zeros(accepted.shape, dtype=np.int64)
    for kind in range(2):
        for bank in range(16):
            observation_work = Counter(old['banks'][bank]['representations'][kind]['observation_work'])
            for bridge in range(2):
                for scope, table in enumerate(old['tables']):
                    for budget, tolerance in enumerate(BUDGETS):
                        model = ScalarModel()
                        pos = kind, bridge, scope, budget, bank
                        accepted[pos], lhs[pos], rhs[pos] = model.gate(previous['observations'][kind, bank],
                            previous['observation_radius'][kind, bank], combined[bridge], old['low_norm_bounds'][0], table, tolerance)
                        runtime[pos] = primitive_count(bridges[bridge] + observation_work + model.work)
    assert np.all(~previous['accepted'] | accepted)
    resources = resource_prices(old['shape'], old['full_rows'], accepted)
    groups = (old['full_rows'] or old['shape'][0]) // old['shape'][0]
    totals = []
    for enabled, profile in zip(resources['enabled'], preparation_profiles(old['shape'], old['full_rows']), strict=True):
        multiplier = profile['preparation_passes'] * profile['packed_banks'] / profile['consumed_visits'] / groups
        totals.append(runtime + previous['prepared_primitive_operations'][:, None, None, None, :] * multiplier
                      if enabled else np.zeros(runtime.shape))
    resources.update(total_primitive_operations=np.stack(totals))
    name = f"case{spec['index']:02d}.npz"
    np.savez_compressed(output / name, mask=mask, counts=counts, source_step_exponents=se,
        source_block_bounds=blocks, source_radius=rho, used_source_radius=used,
        combined_kernel_radius=np.array(combined), accepted=accepted, gate_lhs=lhs, gate_rhs=rhs,
        runtime_primitive_operations=runtime,
        served_low=accepted[None] & resources['enabled'][:, None, None, None, None, None],
        prepared_primitive_operations=previous['prepared_primitive_operations'],
        logical_sign_bits=previous['logical_sign_bits'], logical_dither_bytes=previous['logical_dither_bytes'],
        **{key: value for key, value in resources.items() if isinstance(value, np.ndarray)})
    record = dict(index=spec['index'], family=spec['family'], shape=old['shape'], full_rows=old['full_rows'],
        source_values=source.size, off_grid_values=int(mask.sum()), off_grid_fraction=float(mask.mean()),
        old_source_radius=float(old_rho), count_source_radius=float(rho), used_source_radius=float(used),
        counter_work=dict(counter_work), radius_work=dict(radius_work), bridge_work=[dict(w) for w in bridges],
        source_count_work=dict(work), baseline_issues=old['baseline_issues'],
        baseline_rhs_program_bytes=old['baseline_rhs_program_bytes'], baseline_result_updates=old['baseline_result_updates'],
        tables=old['tables'], low_norm_bounds=old['low_norm_bounds'],
        primary_admissions=accepted[:, :, 1, 3].sum(axis=-1).tolist(), old_primary_admissions=old['primary_admissions'],
        changed_decisions=int(np.count_nonzero(accepted != previous['accepted'])),
        statistics=name, statistics_sha256=sha256((output / name).read_bytes()).hexdigest())
    return record, resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    provenance = source_provenance(ROOT, (Path(__file__).name, 'observer_source_exactness.py',
        'observer_representations.py', 'native_receiving_kernels.py', 'native_scalar_gate.py',
        'probe_bank_preparation.py', 'probe_native_generic_gate.py', 'probe_norm_probe_sampling.py',
        'array_evidence_audit.py', 'experiment_evidence.py'))
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    inputs = parents[0][0]
    iz, nz, rz = [z for _, z in parents]
    native, previous = [json.loads(z.read('report.json')) for z in (nz, rz)]
    report = dict(status='running', scope=__doc__, **provenance,
        parents={name: manifest['capsule_sha256'] for name, (manifest, _) in zip(PARENTS, parents, strict=True)},
        finite=finite_checks(args.output), cases=[], budgets=previous['budgets'],
        representations=previous['representations'], bridges=previous['bridges'],
        no_new_weights_models_or_random_banks=True, old_source_encoding_work_retained=True,
        metadata='Proposed ctz7 ROM128x3bits;9bit block counts stored uint16; integer logic and native positive FP32 allowance paid',
        read_scenarios={'materialized_extra_bf16_read': '2*m*K bytes', 'proposed_fused_extra_source_read': 0,
            'both': 'Identical charged logic, step/count/weight metadata and old source encoding; fused source read is an unimplemented hardware option'},
        physical_energy_schedule_native_device_or_novelty_validated=False)
    family = []
    for spec, old, n in zip(inputs['cases'], previous['cases'], native['cases'], strict=True):
        source = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False))
        record, resource = run_case(spec, old, n, source, load_arrays(rz, old), args.output)
        report['cases'].append(record)
        if spec['family'] == 'sana':
            family.append((record, resource))
        save_report(args.output / 'report.json', report)
        print(dict(index=record['index'], off_grid=record['off_grid_fraction'],
                   source_radius=[record['old_source_radius'], record['used_source_radius']],
                   admissions=record['primary_admissions']), flush=True)
    means = {key: np.stack([r[key] for _, r in family]).mean(axis=(0, -1)).tolist()
             for key in ('issue_cost', 'high_issue_fraction', 'low_issue_fraction')}
    issue = np.array(means['issue_cost'])
    work = np.stack([r['total_primitive_operations'] / c['baseline_issues'] for c, r in family]).mean(axis=(0, -1))
    means['serialized_128_lane_controller_only'] = (issue + work / 128).tolist()
    means['serialized_128_lane_all_result_updates'] = (issue + work / 256).tolist()
    means['primary_issue'] = issue[:, :, :, 1, 3].tolist()
    means['extra_program_bytes'] = np.stack([r['extra_program_bytes'] for _, r in family]).mean(axis=(0, -2)).tolist()
    report.update(status='complete', sana_controls=means)
    save_report(args.output / 'report.json', report)
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
