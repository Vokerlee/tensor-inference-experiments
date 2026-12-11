"""Independent eigenspace, fixed-count CDF and asymmetric resource replay.

No policy/producer helper is imported. Saved bases are checked against separate
covariance eigenspaces; energies are recomputed by projector/trace identities.
Ideal paid adjoint answers remain an opportunity control, not a native query.
"""

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from audit_useful_row_queries import load


ROOT = Path(__file__).resolve().parents[1]


def get_arrays(archive, record):
    raw = archive.read(record['statistics'])
    assert sha256(raw).hexdigest() == record['statistics_sha256']
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def projector(basis, eigenvectors, rank):
    p = basis[:, :rank] @ basis[:, :rank].T
    active = np.count_nonzero(np.linalg.norm(basis[:, :rank], axis=0) > .5)
    expected = eigenvectors[:, -active:] @ eigenvectors[:, -active:].T if active else np.zeros_like(p)
    np.testing.assert_allclose(p, expected, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(p @ p, p, rtol=1e-10, atol=1e-10)
    return p


def scalar_admission(energy, target, count, delta):
    if target <= 0 or energy >= count * target:
        return False
    q = np.longdouble(energy) / (3 * count * np.longdouble(target))
    divergence = (0 if q == 0 else q * np.log(3 * q))
    divergence += (1 - q) * np.log((1 - q) * np.longdouble(1.5))
    return bool(-count * divergence <= math.log(delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    raw = (args.directory / 'report.json').read_bytes()
    report = json.loads(raw)
    assert report['status'] == 'complete' and report['protected_energy_is_ideal_paid_query']
    assert not report['protected_native_adjoint_implemented']
    assert not report['native_norm_gate_served_kernels_task_or_energy_validated']
    assert not report['full_call_population_replicated']
    assert report['no_new_weights_models_captures_or_banks']
    for name, identity in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == identity
    parents = {name: load(name) for name in report['parent_capsules']}
    for name, (m, _) in parents.items():
        assert m['capsule_sha256'] == report['parent_capsules'][name]
    cz = parents['2026-12-11-norm-probe-sampling'][1]
    pz = parents['2026-12-11-paired-probe-sampling'][1]
    dz = parents['2026-12-11-exact-residual-observation'][1]
    cr, pr, dr = [json.loads(z.read('report.json')) for z in (cz, pz, dz)]
    decisions = resources = projections = 0
    sana_issues, sana_programs = [], []
    sana_prepared_issues, sana_prepared_programs = [], []
    for record, c, p, d in zip(report['cases'], cr['cases'], pr['cases'], dr['cases'], strict=True):
        assert record['index'] == c['index'] == p['index'] == d['index']
        candidate = get_arrays(cz, c)['candidate_outputs'][0]
        reference = get_arrays(pz, p)['reference_output']
        direct = get_arrays(dz, d)
        obs = direct['direct_error_observations'][0].astype(float)
        radius = direct['routed_error_radii'][0, 1, :, -1]
        data = (args.directory / record['statistics']).read_bytes()
        assert sha256(data).hexdigest() == record['statistics_sha256']
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            actual = {name: archive[name] for name in archive.files}
        error = candidate - reference
        gram = error @ error.T
        eigenvalues, error_vectors = np.linalg.eigh(gram)
        pilot_vectors = [np.linalg.eigh(bank[:, :8] @ bank[:, :8].T)[1] for bank in obs]
        singular = np.sqrt(np.maximum(0, eigenvalues[::-1]))
        np.testing.assert_allclose(singular, actual['error_singular_values'], rtol=1e-9, atol=1e-10)
        z2 = float(np.sum(candidate * candidate))
        np.testing.assert_array_equal(z2, actual['candidate_norm_squared'])
        for i, policy in enumerate(report['policies']):
            for bank in range(len(obs)):
                if policy['basis'] == 'oracle':
                    basis, vectors = actual['oracle_basis'], error_vectors
                elif policy['basis'] == 'pilot':
                    basis, vectors = actual['pilot_basis'][bank], pilot_vectors[bank]
                else:
                    basis, vectors = actual['oracle_basis'], error_vectors
                projection = projector(basis, vectors, policy['rank'])
                alpha = float(np.trace(gram @ projection))
                residual = (np.eye(len(error)) - projection) @ obs[bank, :, policy['pilot']:]
                energy = (math.sqrt(float(np.sum(residual * residual))) + float(radius[bank])) ** 2
                np.testing.assert_allclose(alpha, actual['protected_energy'][i, bank], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(energy, actual['residual_observation_upper'][i, bank], rtol=1e-10, atol=1e-10)
                for risk, delta in enumerate((.01, .01 / record['union_groups'])):
                    for b, eps in enumerate(report['budgets']):
                        target = (eps / (1 + eps)) ** 2 * z2 - alpha
                        expected = scalar_admission(energy, target, 63 - policy['pilot'], delta)
                        assert expected == bool(actual['accepted'][i, risk, b, bank])
                        decisions += 1
                projections += 1
        m, k, n = record['shape']
        high, low, panels = (k + 127) // 128, (k + 255) // 256, (n + 127) // 128
        scope = record['full_rows'] or m
        groups = scope // m
        bh, bl, bv = 2 * high * 128 * panels * 128, 2 * low * 256 * panels * 128, 2 * high * 128 * 128
        bd = 2 * ((m + 127) // 128) * 128 * high * 128
        preparation = []
        specifications = [('row', 1, 1, False), ('row', 1, 1, True),
                          ('column', 1, 1, True), ('column', 2, 2, True),
                          ('column', 2, 1, True), ('row', 2, 2, True)]
        for variant, (orientation, pack, visits, pay_program) in zip(record['preparation_profiles'], specifications, strict=True):
            passes = (visits + pack - 1) // pack
            if orientation == 'row':
                prep_issues = passes * pack * 63 * panels * high
                rhs_bytes = 2 * panels * 128 * high * 128
                reservation = 4 * pack * 63 * high * 128
            else:
                output_panels = (pack * 63 + 127) // 128
                prep_issues = passes * k * panels * output_panels
                rhs_bytes = 2 * panels * 128 * output_panels * 128
                reservation = 4 * k * output_panels * 128
            fraction = prep_issues / (visits * scope * high * panels)
            sign_program = passes * rhs_bytes / (visits * groups) if pay_program else 0.
            assert variant['orientation'] == orientation
            assert variant['preparation_issues'] == prep_issues
            assert variant['preparation_lhs_bytes'] == prep_issues * 256
            assert variant['preparation_fp32_return_bytes'] == prep_issues * 512
            assert variant['prepared_result_reservation_bytes'] == reservation
            assert variant['last_unused_banks'] == passes * pack - visits
            assert variant['preparation_fraction'] == fraction
            assert variant['additional_program_bytes_per_group'] == sign_program
            assert variant['pending_bank_bytes'] == (pack - 1) * 2 * k * 2 * 63
            preparation.append((fraction, sign_program))
        for i, policy in enumerate(report['policies']):
            rank = policy['rank']
            for mode in range(2):
                source_issues = rank * ((m + 127) // 128) * high if mode else 0
                base = low / high + 1 / panels + 63 / scope + rank / m + source_issues / (m * high * panels)
                enabled = base < 1
                a = actual['accepted'][i]
                issue = np.where(a, base, 1 + base) if enabled else np.ones(a.shape)
                if rank:
                    dynamic = bd if mode else 0
                    lower = (bl + bv + np.where(a, 0, bh)) / groups + dynamic
                    upper = np.full(a.shape, (bl + bv + bh) / groups + dynamic) if groups > 1 else lower
                else:
                    lower = (np.where(a, bl - bh, bl) + bv) / groups
                    upper = np.full(a.shape, (bl + bv) / groups) if groups > 1 else lower
                program = np.stack((lower, upper), axis=-1) if enabled else np.zeros(a.shape + (2,))
                np.testing.assert_array_equal(issue, actual['issue_cost'][i, mode])
                np.testing.assert_array_equal(program, actual['extra_program_bytes'][i, mode])
                np.testing.assert_array_equal(a & enabled, actual['served_low'][i, mode])
                assert enabled == bool(actual['enabled'][i, mode])
                resources += issue.size + program.size
                for v, (fraction, sign_program) in enumerate(preparation):
                    vbase = low / high + 1 / panels + fraction + rank / m + source_issues / (m * high * panels)
                    venabled = vbase < 1
                    vi = np.where(a, vbase, 1 + vbase) if venabled else np.ones(a.shape)
                    vp = np.stack((lower, upper), axis=-1) + sign_program if venabled else np.zeros(a.shape + (2,))
                    np.testing.assert_array_equal(vi, actual['prepared_issue_cost'][v, i, mode])
                    np.testing.assert_array_equal(vp, actual['prepared_extra_program_bytes'][v, i, mode])
                    np.testing.assert_array_equal(a & venabled, actual['prepared_served_low'][v, i, mode])
                    assert venabled == bool(actual['prepared_enabled'][v, i, mode])
                    resources += vi.size + vp.size
        if record['network'] == 'sana':
            sana_issues.append(actual['issue_cost'])
            sana_programs.append(actual['extra_program_bytes'])
            sana_prepared_issues.append(actual['prepared_issue_cost'])
            sana_prepared_programs.append(actual['prepared_extra_program_bytes'])
    mean = np.stack(sana_issues).mean(axis=(0, -1))
    program = np.stack(sana_programs).mean(axis=(0, -2))
    summary = report['sana_unweighted_controls']
    np.testing.assert_array_equal(mean, summary['issue_prices'])
    np.testing.assert_array_equal(mean[:, 1, 1, 3], summary['primary_issue'])
    for item in summary['programming_sensitivity']:
        np.testing.assert_array_equal(mean[..., None] + item['price'] * program / (16 * 23 * 9 * 256), item['mean_prices'])
    prepared_mean = np.stack(sana_prepared_issues).mean(axis=(0, -1))
    prepared_program = np.stack(sana_prepared_programs).mean(axis=(0, -2))
    summary = report['sana_preparation_controls']
    np.testing.assert_array_equal(prepared_mean, summary['issue_prices'])
    np.testing.assert_array_equal(prepared_mean[:, :, 1, 1, 3], summary['primary_issue'])
    for item in summary['programming_sensitivity']:
        np.testing.assert_array_equal(prepared_mean[..., None] + item['price'] * prepared_program / (16 * 23 * 9 * 256), item['mean_prices'])
    assert decisions == report['decision_values']
    audit = dict(status='passed', report_sha256=sha256(raw).hexdigest(),
        projector_checks=projections, decisions=decisions, resource_values=resources,
        scope='Independent covariance eigenspaces, CDF gates and asymmetric query prices; ideal protected answers, not native adjoints')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
