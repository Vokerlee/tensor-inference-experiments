"""Independent cumulative-sum Gram, dyadic bound, tail and price replay.

No new producer helper is imported. Source reconstruction uses an older
independent quantizer. This is not a native served-output or task audit.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from audit_norm_probe_sampling import reconstruct, source_and_words
from audit_useful_row_queries import load


ROOT = Path(__file__).resolve().parents[1]


def encoded_upper(value):
    word = int(np.asarray(float(value), dtype=np.float32).view(np.uint32))
    while F.from_float(float(np.asarray(word, dtype=np.uint32).view(np.float32))) < value:
        word += 1
    return word


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path); args = parser.parse_args()
    raw = (args.directory / 'report.json').read_bytes(); report = json.loads(raw)
    assert report['status'] == 'complete' and report['rne_only'] and report['fixed_count'] == 63
    assert report['no_new_weights_models_inference_or_banks'] and not report['full_call_population_replicated']
    assert not report['native_gate_or_served_kernel_or_task_or_energy_validated']
    for name, identity in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == identity
    parents = {name: load(name) for name in report['parent_capsules']}
    for name, (m, _) in parents.items(): assert m['capsule_sha256'] == report['parent_capsules'][name]
    inputs, iz = parents['2026-12-11-full-output-inputs']
    cz = parents['2026-12-11-norm-probe-sampling'][1]; cr = json.loads(cz.read('report.json'))
    pz = parents['2026-12-11-paired-probe-sampling'][1]; pr = json.loads(pz.read('report.json'))
    dz = parents['2026-12-11-exact-residual-observation'][1]; dr = json.loads(dz.read('report.json'))
    wz = parents['2026-12-11-remaining-operator-profiles'][1]; wr = json.loads(wz.read('report.json'))
    words = decisions = counters = 0; sana_i = []; sana_p = []
    for record, spec, c, p, direct in zip(report['cases'], inputs['cases'], cr['cases'], pr['cases'], dr['cases'], strict=True):
        index = spec['index']; assert record['index'] == c['index'] == p['index'] == direct['index'] == index
        data = (args.directory / record['statistics']).read_bytes(); assert sha256(data).hexdigest() == record['statistics_sha256']
        with np.load(io.BytesIO(data), allow_pickle=False) as archive: a = {n: archive[n] for n in archive.files}
        x = source_and_words(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False))
        d = reconstruct(x, None, source=True) - x; m, k = d.shape
        expected = np.empty((m, m), dtype=np.float32)
        for i in range(m):
            terms = d[i, :, None].astype(np.float32) * d.T.astype(np.float32)
            expected[i] = np.cumsum(terms, axis=0, dtype=np.float32)[-1]
        np.testing.assert_array_equal(expected.view(np.uint32), a['native_gram'].view(np.uint32)); words += expected.size
        quantum = int(a['common_exponent']); coefficients = [[int(math.ldexp(float(v), -quantum)) for v in row] for row in d]
        exact2 = [F(sum(v * v for v in row)) * F(2) ** (2 * quantum) for row in coefficients]
        roots = [F.from_float(float(v)) for v in a['row_norm_upper']]
        for r, square in zip(roots, exact2, strict=True): assert r >= 0 and r * r >= square
        gamma = F(2 * k, 2 ** 24 - 2 * k)
        cap = max(sum((F.from_float(abs(float(v))) for v in expected[i]), F(0)) + gamma * roots[i] * sum(roots, F(0)) for i in range(m))
        assert encoded_upper(sum(exact2, F(0))) == int(a['frobenius_upper'].view(np.uint32))
        assert encoded_upper(cap) == int(a['gram_upper'].view(np.uint32))
        with np.load(io.BytesIO(cz.read(c['statistics'])), allow_pickle=False) as z: candidate = z['candidate_outputs'][0].copy()
        with np.load(io.BytesIO(pz.read(p['statistics'])), allow_pickle=False) as z: reference = z['reference_output'].copy()
        with np.load(io.BytesIO(dz.read(direct['statistics'])), allow_pickle=False) as z:
            obs = z['direct_error_observations'][0].astype(float); radius = z['routed_error_radii'][0, 1, :, -1].copy()
        weight_record = wr['weights'][spec['weight_index']]
        with np.load(io.BytesIO(wz.read(weight_record['statistics'])), allow_pickle=False) as z:
            wg = float(z['gamma_fp32_up'][0, 0]); ws = float(z['spectral_oracle'][0, 0])
        caps = np.array([np.asarray(encoded_upper(F.from_float(wg) * F.from_float(float(a['frobenius_upper']))),dtype=np.uint32).view(np.float32),
            np.asarray(encoded_upper(F.from_float(wg) * F.from_float(float(a['gram_upper']))),dtype=np.uint32).view(np.float32),
            ws * float(a['gram_upper']), np.linalg.svd(candidate-reference, compute_uv=False)[0] ** 2], dtype=float)
        np.testing.assert_allclose(caps, a['operator_caps'], rtol=1e-12, atol=1e-12)
        z2 = float(np.sum(candidate * candidate)); np.testing.assert_array_equal(z2, a['candidate_norm_squared'])
        measured = np.array([(math.sqrt(sum(float(v * v) for v in bank.ravel())) + float(r)) ** 2 / 63 for bank, r in zip(obs, radius, strict=True)])
        np.testing.assert_allclose(measured, a['observed_energy_upper'], rtol=1e-12, atol=1e-12)
        for key in np.ndindex(a['accepted'].shape):
            control, risk, budget, bank = key; eps = report['budgets'][budget]
            target = np.longdouble(eps / (1 + eps)) ** 2 * np.longdouble(z2)
            value = np.longdouble(measured[bank]); l = np.longdouble(caps[control])
            if target == 0 or value >= target: tail = 0.
            elif l == 0: tail = -np.inf
            else:
                b = target + 2*l; pp = target/b; qq = value/b
                divergence = (0 if qq == 0 else qq*np.log(qq/pp)) + (1-qq)*np.log((1-qq)/(1-pp))
                tail = float(-63*divergence)
            assert np.isclose(tail, a['log_tail'][key], rtol=1e-10, atol=1e-10)
            assert bool(a['accepted'][key]) == (target > 0 and tail <= math.log(record['risks'][risk])); decisions += 1
        n = record['shape'][2]; ph=(k+127)//128; pl=(k+255)//256; panels=(n+127)//128
        scope=record['full_rows'] or m; groups=scope//m; bh=2*ph*128*128*panels; bl=2*pl*256*128*panels; bank=2*ph*128*128
        for control, grams in enumerate((0,(m+127)//128,(m+127)//128,0)):
            base=pl/ph+(1+grams)/panels+63/scope; enabled=base<1; selected=a['accepted'][control]
            issue=np.where(selected,base,1+base) if enabled else np.ones(selected.shape)
            lo=(np.where(selected,bl-bh,bl)+bank)/groups+bank*grams
            hi=np.full(selected.shape,(bl+bank)/groups+bank*grams) if groups>1 else lo
            program=np.stack((lo,hi),axis=-1) if enabled else np.zeros(selected.shape+(2,))
            np.testing.assert_array_equal(issue,a['issue_cost'][control]); np.testing.assert_array_equal(program,a['extra_program_bytes'][control]); counters += issue.size+program.size
        if record['network']=='sana': sana_i.append(a['issue_cost']); sana_p.append(a['extra_program_bytes'])
    mean=np.stack(sana_i).mean(axis=(0,-1)); program=np.stack(sana_p).mean(axis=(0,-2)); summary=report['sana_unweighted_controls']
    np.testing.assert_array_equal(mean,summary['issue_prices']); np.testing.assert_array_equal(mean[:,1,3],summary['primary_issue'])
    for item in summary['paid_sensitivity']: np.testing.assert_array_equal(mean[...,None]+item['programming_price']*program/(16*23*9*256),item['mean_prices'])
    assert decisions==report['decision_values'] and words==report['native_gram_words']
    audit=dict(status='passed',report_sha256=sha256(raw).hexdigest(),native_gram_words=words,decisions=decisions,resource_values=counters,scope=__doc__)
    (args.directory/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit),flush=True)


if __name__=='__main__': main()
