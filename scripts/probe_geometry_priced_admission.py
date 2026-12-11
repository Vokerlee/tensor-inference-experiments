"""Screen paid source geometry using retained direct sign observations.

No new weights, network, activation capture or random bank. Full candidate
norms are acquired after paying the candidate product. This opportunity test
does not certify native gate arithmetic, served kernels or final task quality.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from experiment_evidence import source_provenance, save_report
from geometry_priced_admission import BUDGETS, CONTROLS, log_tail, prices, source_geometry, upper32
from norm_probe_sampling import candidate
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-11-norm-probe-sampling',
           '2026-12-11-paired-probe-sampling', '2026-12-11-exact-residual-observation',
           '2026-12-11-remaining-operator-profiles')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, 'geometry_priced_admission.py',
        'norm_probe_sampling.py', 'bf16_probability_counts.py', 'probe_receiver_witness_headroom.py',
        'probe_norm_probe_sampling.py', 'array_evidence_audit.py', 'experiment_evidence.py'))
    args.output.resolve().relative_to(ROOT / 'results'); args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(n) for n in PARENTS]; inputs = parents[0][0]
    iz, cz, pz, dz, wz = [z for _, z in parents]
    cr, pr, dr, wr = [json.loads(z.read('report.json')) for z in (cz, pz, dz, wz)]
    assert cr['source_sha256']['norm_probe_sampling.py'] == provenance['source_sha256']['norm_probe_sampling.py']
    report = dict(status='running', scope=__doc__, **provenance, cases=[], controls=CONTROLS,
        budgets=BUDGETS, fixed_count=63, retained_banks=16, rne_only=True,
        source_gram_model='ordered BF16 inputs, FP32 multiply/add; gamma_2K plus outward rational diagnostic reductions',
        probe_law='conditionally iid signs in theorem; saved PCG64 trials are diagnostic, not native RNG proof',
        full_call_population_replicated=False, native_gate_or_served_kernel_or_task_or_energy_validated=False,
        no_new_weights_models_inference_or_banks=True,
        parent_capsules={n: m['capsule_sha256'] for n, (m, _) in zip(PARENTS, parents, strict=True)})
    mean_issues = []; mean_programs = []; decision_values = gram_words = 0
    for spec, c, p, direct in zip(inputs['cases'], cr['cases'], pr['cases'], dr['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']; assert c['index'] == p['index'] == direct['index'] == index
        x = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False)).astype(float)
        q = candidate(x); d = q - x; geometry = source_geometry(d)
        with np.load(io.BytesIO(cz.read(c['statistics'])), allow_pickle=False) as a:
            z = a['candidate_outputs'][0].copy()
        with np.load(io.BytesIO(pz.read(p['statistics'])), allow_pickle=False) as a:
            y = a['reference_output'].copy()
        with np.load(io.BytesIO(dz.read(direct['statistics'])), allow_pickle=False) as a:
            assert a['direct_modes'][0] == 0
            observation = a['direct_error_observations'][0].astype(float)
            radius = a['routed_error_radii'][0, 1, :, -1].copy()
        weight_record = wr['weights'][wi]
        assert weight_record['fixed_weight_identity'] == c['fixed_weight_identity']
        with np.load(io.BytesIO(wz.read(weight_record['statistics'])), allow_pickle=False) as a:
            gamma = float(a['gamma_fp32_up'][0, 0]); spectral = float(a['spectral_oracle'][0, 0])
        error = z - y; error_norm = float(np.square(error).sum()); z2 = float(np.square(z).sum())
        caps = np.array([upper32(F.from_float(gamma) * F.from_float(float(geometry['frobenius_upper']))),
            upper32(F.from_float(gamma) * F.from_float(float(geometry['gram_upper']))),
            spectral * float(geometry['gram_upper']), float(np.linalg.norm(error, 2) ** 2)], dtype=float)
        observed_upper = (np.sqrt(np.square(observation).sum(axis=(1, 2))) + radius) ** 2 / 63
        risks = [.01, .01 / p['union_groups']]
        tails = np.empty((4, 2, 4, 16)); accepted = np.empty(tails.shape, dtype=bool)
        for control in range(4):
            for risk, delta in enumerate(risks):
                for b, eps in enumerate(BUDGETS):
                    target = (eps / (1 + eps)) ** 2 * z2
                    for bank, observed in enumerate(observed_upper):
                        value = log_tail(float(observed), target, float(caps[control]), 63)
                        tails[control, risk, b, bank] = value
                        accepted[control, risk, b, bank] = target > 0 and value <= math.log(delta)
        issues = np.empty(accepted.shape); programs = np.empty(accepted.shape + (2,)); plans = []
        for control, grams in enumerate((0, math.ceil(len(x) / 128), math.ceil(len(x) / 128), 0)):
            issues[control], programs[control], plan = prices(p['matrix_shape'], p['full_invocation_rows'], accepted[control], grams)
            plans.append(plan)
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, **geometry, operator_caps=caps,
            observed_energy_upper=observed_upper, log_tail=tails, accepted=accepted,
            issue_cost=issues, extra_program_bytes=programs, candidate_norm_squared=z2,
            measured_error_squared=error_norm)
        report['cases'].append(dict(index=index, network=spec['family'], shape=p['matrix_shape'],
            full_rows=p['full_invocation_rows'], risks=risks, plans=plans,
            control_scope=['source bound', 'paid source-Gram bound', 'unpaid spectral weight control', 'unpaid actual-error control'],
            primary_admissions=accepted[:, 1, 3].sum(axis=-1).tolist(),
            primary_issue=issues[:, 1, 3].mean(axis=-1).tolist(),
            relative_error=float(math.sqrt(error_norm / float(np.square(y).sum()))),
            operator_caps=caps.tolist(), gamma_weight=gamma,
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
        if spec['family'] == 'sana':
            mean_issues.append(issues); mean_programs.append(programs)
        decision_values += accepted.size; gram_words += geometry['native_gram'].size
        print(json.dumps(report['cases'][-1]), flush=True)
    mean = np.stack(mean_issues).mean(axis=(0, -1))
    program = np.stack(mean_programs).mean(axis=(0, -2))
    report['sana_unweighted_controls'] = dict(scope='six saved groups; no population frequency claim',
        issue_prices=mean.tolist(), primary_issue=mean[:, 1, 3].tolist(),
        paid_sensitivity=[dict(programming_price=w, mean_prices=(mean[..., None] +
            w * program / (16 * 23 * 9 * 256)).tolist()) for w in (0., .1, 1.)])
    report.update(status='complete', decision_values=decision_values, native_gram_words=gram_words)
    for _, archive in parents: archive.close()
    save_report(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
