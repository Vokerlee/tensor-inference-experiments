"""Independent Torch format replay and exact probability-envelope audit.

No producer is imported. Raw captures must already exist; no model is loaded.
The exhaustive normalized-BF16 check validates the directed scalar step, while
integer products and exact fractions replay the whole-vector opportunity cap.
"""

import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
from math import prod
from pathlib import Path

import numpy as np
import torch


def native_levels():
    raw = torch.arange(256, dtype=torch.int16).to(torch.uint8).view(torch.float8_e4m3fn)
    values = raw.float().numpy()
    return np.asarray(sorted({float(x) for x in values if np.isfinite(x)}))


def native_brackets(scaled, levels):
    encoded = torch.from_numpy(np.ascontiguousarray(scaled)).to(torch.float8_e4m3fn)
    raw = encoded.view(torch.uint8).numpy().astype(np.int16)
    magnitude = raw & 127
    index = np.where(raw & 128, 126 - magnitude, 126 + magnitude)
    nearest = encoded.float().numpy().astype(np.float64)
    lower = index - (nearest > scaled)
    upper = index + (nearest < scaled)
    assert np.all((0 <= lower) & (upper < len(levels)))
    assert np.all(levels[lower] <= scaled) and np.all(scaled <= levels[upper])
    return lower, upper, index


def atom_ticks(scaled, lower, upper, levels):
    width = levels[upper] - levels[lower]
    down = np.divide(levels[upper] - scaled, width, out=np.ones_like(scaled), where=width > 0)
    up = np.divide(scaled - levels[lower], width, out=np.zeros_like(scaled), where=width > 0)
    tick = lambda x: np.minimum(256, np.ceil(256 * np.nextafter(x, np.inf))).astype(np.uint16)
    return tick(down), tick(up)


def exhaustive_atom_check(levels):
    # All possible normalized finite BF16 significands under a containing
    # POT scale: original exponents and scale range give exponent >= -253.
    positive = np.ldexp(np.arange(128, 256, dtype=np.float64)[None, :] / 128,
                        np.arange(-253, 9)[:, None]).ravel()
    positive = positive[positive <= 448]
    values = np.concatenate((-positive, [0.], positive))
    lower, upper, _ = native_brackets(values, levels)
    ticks = atom_ticks(values, lower, upper, levels)
    rational = list(map(lambda x: F(float(x)), levels))
    for i, value in enumerate(values):
        lo, hi = rational[lower[i]], rational[upper[i]]
        x = F(float(value))
        up = (x - lo) / (hi - lo) if hi != lo else F(0)
        assert F(int(ticks[0][i]), 256) >= 1 - up
        assert F(int(ticks[1][i]), 256) >= up
    return len(values)


def replay_source(values, shared, levels):
    values = values.reshape(2, values.shape[1], -1, 256)
    maximum = np.max(np.abs(values), axis=-1, keepdims=True)
    if shared:
        maximum = np.max(maximum, axis=0, keepdims=True)
    mantissa, exponent = np.frexp(maximum)
    scale_exp = np.where(maximum > 0, exponent - 9 + (mantissa > .875), 0)
    scaled = np.ldexp(values, -scale_exp)
    m, e = np.frexp(np.abs(scaled))
    nonzero = scaled != 0
    assert np.all((m * 256)[nonzero] == np.rint((m * 256)[nonzero]))
    assert np.all(e[nonzero] - 1 >= -253) and np.all(e[nonzero] - 1 <= 8)
    lower, upper, nearest = native_brackets(scaled, levels)
    width = levels[upper] - levels[lower]
    p = np.divide(scaled - levels[lower], width, out=np.zeros_like(scaled), where=width > 0)
    distinct = lower != upper
    p[distinct] = np.clip(p[distinct], np.nextafter(0., 1.), np.nextafter(1., 0.))
    weights = (1-p, p)
    both = np.minimum(p[0], p[1])
    joint = ((1-np.maximum(p[0],p[1]), np.maximum(p[1]-p[0],0)),
             (np.maximum(p[0]-p[1],0),both))
    zero = np.zeros_like(p[0])
    affinity, scalar, common = zero.copy(), zero.copy(), zero.copy()
    retained = [zero.copy(), zero.copy()]
    ticks = atom_ticks(scaled, lower, upper, levels)
    tick_tables = []
    for branch in (0,1):
        other = 1-branch
        allowed=[]
        for position, codes in enumerate((lower,upper)):
            active = (position==0) | distinct[branch]
            matches = ((codes[branch]==lower[other])
                       | ((codes[branch]==upper[other]) & distinct[other])) & active
            allowed.append(matches)
            retained[branch] += weights[position][branch] * matches
        all_atoms = allowed[0] & (allowed[1] | ~distinct[branch])
        table = np.where(all_atoms,256,
                         np.where(allowed[0],ticks[0][branch],
                                  np.where(allowed[1],ticks[1][branch],0)))
        tick_tables.append(table)
    for i, codes0 in enumerate((lower[0],upper[0])):
        for j,codes1 in enumerate((lower[1],upper[1])):
            a,b=weights[i][0],weights[j][1]
            match=(codes0==codes1) & (a>0) & (b>0)
            scalar += match*np.minimum(a,b)
            affinity += match*np.sqrt(a)*np.sqrt(b)
            common += match*joint[i][j]
    # Strict intersection test uses supported code identities, independently
    # of the rounded probability magnitudes.
    possible_lane = ((lower[0]==lower[1])
                     | ((lower[0]==upper[1]) & distinct[1])
                     | ((upper[0]==lower[1]) & distinct[0])
                     | ((upper[0]==upper[1]) & distinct[0] & distinct[1]))
    log = lambda a: np.sum(np.log(np.clip(a,0,1)),axis=-1)
    with np.errstate(divide='ignore'):
        fields = dict(log_support0=log(retained[0]), log_support1=log(retained[1]),
                      log_affinity=log(affinity), log_scalar_max=log(scalar),log_common=log(common))
    possible=np.all(possible_lane,axis=-1)
    exponent_tables=[]
    for table in tick_tables:
        powers=[]
        for vector in table.reshape(-1,256):
            numerator=prod(map(int,vector))
            powers.append((numerator-1).bit_length()-2048 if numerator else 0)
        exponent_tables.append(np.asarray(powers,dtype=np.int32).reshape(possible.shape))
    bound_log=np.minimum.reduce([fields[key] for key in ('log_support0','log_support1','log_affinity')])
    fields.update(rne_equal=np.all(nearest[0]==nearest[1],axis=-1),
                  disjoint_lanes=np.sum(~possible_lane,axis=-1),support_possible=possible,
                  product_law_upper=np.where(possible,np.exp(np.maximum(bound_log,np.log(np.nextafter(0.,1.)))),0),
                  scalar_max_match=np.mean(scalar,axis=-1),common_scalar_match=np.mean(common,axis=-1),
                  dyadic_exponent=np.minimum(*exponent_tables),dyadic_impossible=~possible)
    return fields


def audit(folder, root):
    report=json.loads((folder/'report.json').read_text())
    levels=native_levels()
    domain=exhaustive_atom_check(levels)
    totals={mode:dict(vectors=0,hits=0,baseline=0,possible=0,additional=0,exact=F(0))
            for mode in ('independent_scales','shared_scale')}
    for call in report['calls']:
        path=root/call['source_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==call['source_sha256']
        with np.load(path,allow_pickle=False) as data:
            bits=data['bf16_bits']
        assert hashlib.sha256(bits.tobytes()).hexdigest()==call['source_bits_sha256']
        values=(bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
        stats_path=folder/call['statistics']
        assert hashlib.sha256(stats_path.read_bytes()).hexdigest()==call['statistics_sha256']
        with np.load(stats_path,allow_pickle=False) as data:
            for mode in totals:
                fields=replay_source(values,mode=='shared_scale',levels)
                for key,actual in fields.items():
                    name=mode+'_'+key
                    if name not in data.files:
                        assert key.startswith('dyadic_')
                        continue
                    if actual.dtype.kind in 'biu':
                        assert np.array_equal(actual,data[name]),(path,mode,key)
                    else:
                        np.testing.assert_allclose(actual,data[name],rtol=1e-11,atol=1e-11)
                summary=call['summaries'][mode]
                rne,possible=fields['rne_equal'],fields['support_possible']
                actual=dict(paired_vectors=rne.size,rne_hits=int(np.sum(rne)),
                            baseline_issues=2*rne.size-int(np.sum(rne)),
                            support_possible=int(np.sum(possible)),
                            additional_support_ceiling=int(np.sum(possible & ~rne)))
                assert all(summary[key]==value for key,value in actual.items())
                t=totals[mode]
                for target,key in (('vectors','paired_vectors'),('hits','rne_hits'),('baseline','baseline_issues'),
                                   ('possible','support_possible'),('additional','additional_support_ceiling')):
                    t[target]+=actual[key]
                if 'dyadic_additional_numerator' in summary:
                    powers=Counter(map(int,fields['dyadic_exponent'][possible & ~rne]))
                    exact=sum((F(count,1 << -power) for power,count in powers.items()),F(0))
                    assert exact==F(int(summary['dyadic_additional_numerator']),int(summary['dyadic_additional_denominator']))
                    assert summary['dyadic_gate_passes_one_percent']==(100*exact>actual['baseline_issues'])
                    t['exact']+=exact
    answer={}
    for mode,t in totals.items():
        expected=report['totals'][mode]
        assert t['vectors']==expected['paired_vectors'] and t['hits']==expected['rne_hits']
        assert t['baseline']==expected['baseline_issues'] and t['additional']==expected['additional_support_ceiling']
        if 'dyadic_additional_numerator' in expected:
            assert t['exact']==F(int(expected['dyadic_additional_numerator']),int(expected['dyadic_additional_denominator']))
            assert expected['dyadic_gate_passes_one_percent']==(100*t['exact']>t['baseline'])
        answer[mode]=dict(paired_vectors=t['vectors'],baseline_issues=t['baseline'],rne_hits=t['hits'],
                          exact_bound=str(t['exact']),fraction=float(t['exact']/t['baseline']))
    return dict(status='passed',native_captures=len(report['calls']),scaling_modes=2,
                per_vector_records=sum(t['vectors'] for t in totals.values()),
                exhaustive_normalized_bf16_values=domain,totals=answer)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    answer=audit(args.folder,args.root)
    (args.folder/'audit.json').write_text(json.dumps(answer,indent=2)+'\n')
    print(json.dumps(answer))
