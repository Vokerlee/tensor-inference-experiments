"""PRIVATE falsification gate: sampled omission error, not a deployed controller."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import digest
from coherent46_receiver import _encode, prepare
from complex_winograd import scheme
from experiment_evidence import source_provenance, save_report
from frozen_spatial_inputs import operators
from numpy_archive_prefix import read_prefix

root = Path.cwd()
torch.set_num_threads(2)
parent_path = root / 'reports/statistics/2026-12-08-activation-precision-headroom/results/activation-precision-headroom-private-20261208/report.json.gz'
parent = json.loads(gzip.decompress(parent_path.read_bytes()))
selected = {(o['capture'], o['layer']) for o in parent['operators'] if o['selected_orbits']}
assert len(selected) == 3
modules = sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == root / 'scripts'})
out = root / 'results/partial-product-probe-gate-private-20261208'
out.mkdir(exist_ok=False)
report = dict(status='running', **source_provenance(root, modules), prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), parent_sha256=digest(parent_path), operators=[], limitations=[
    'PRIVATE first falsification screen on three existing packing-eligible operator captures, all16 saved source rows. No new model, data capture or output tensor archive. Not whole-model quality.',
    'Standard signed split q=16h+low4 and mean-residual scalar-vector correction are KNOWN baselines, including own I040 and Precision Gating. No novelty or energy claim.',
    'All products here are OFFLINE diagnostics. Proposed probe rows use their ordinary full A8 product and additionally expose the already computed low-bit partial sums in four fixed physical output columns. This requires a NEW decomposed integer PE plus independent accumulators/routing, NOT an extra decision GEMM, and is NOT available on the current FP8 array. No proof of circuit viability.',
    'Mean correction costs one K reduction, one scalar per source row and prepared W column-sum vector plus128-wide multiply/add per receiving component/panel. Source/W preparation/current scales unchanged. Probe rows retain exact A8 output.',
    'First-four probes are fixed physical columns. Norm-quantile and random probes require paid weight-column permutation/output unpermutation or extra accumulator routing; those costs are NOT implemented. Random seeds are diagnostic replicas, not a guaranteed unbiased deployment.',
    'Same-row sampled scores are deliberately NONCAUSAL UPPER-OPPORTUNITY diagnostics: acquiring the A8 probe for every row destroys low-bit input-bandwidth savings. Cheap causal policies below use only a previous scheduled full-A8 probe, with no current/future reference oracle.',
    'Scalar ratios compare omitted mean-centered low4 action against A8 encoded receiving outputs, not original real-valued operators, post-inverse state or task quality. A8 may itself be tiny; zero denominators are handled explicitly.',
    'Projected row packing charges1B mode and2B mean only on4bit rows,32B alignment; raw baseline is compact K bytes. Original scale metadata common to both is excluded. Decoder/mean coefficient/memory bank/metadata ports and energy remain unpriced. Fixed256B input/128FP32 output do not shrink automatically.',
])
save_report(out/'report.json', report)

def ratio(num, den):
    return float(np.sqrt(num/den)) if den > 0 else (0.0 if num == 0 else None)

def groups(w, count=4):
    n = len(w)
    norms = np.sum(w*w, axis=1)
    order = np.argsort(norms, kind='stable')
    result = {'first4': list(range(min(count,n))), 'norm-quantile4': order[np.linspace(0,n-1,min(count,n),dtype=int)].tolist(), 'topnorm4': order[-min(count,n):].tolist()}
    for seed in range(16):
        result[f'random4-seed{seed}'] = np.random.default_rng(seed).choice(n,min(count,n),replace=False).tolist()
    return result

for identity, data, weight, bias in operators(root, root/'results/spatial-winograd-digits-20261205/report.json'):
    if (identity['capture'],identity['layer']) not in selected:
        continue
    prepared = prepare(weight, bias, sign=-1, weight_guard='sum-aware', product_layout='packed-components-v1')
    assert prepared.packed_orbits
    patches,prefix = read_prefix(root/identity['source_arrays'],'patches',16)
    maps=scheme()
    source=(maps.input@torch.from_numpy(patches).to(torch.complex64)@maps.input.t()).permute(2,3,0,1).contiguous().numpy()
    item=dict(**identity,prefix=prefix,panels=[])
    for first,i,j in sorted(prepared.packed_orbits):
        values=source[i,j,:,first:first+256]
        code,step,_ = _encode(values,'sum-aware',False,sign=-1)
        q=np.concatenate(code[:2],axis=1).astype(np.int64)
        k=q.shape[1]
        high=q//16
        low=q-16*high
        assert np.all((high>=-8)&(high<=7)&(low>=0)&(low<=15))
        assert np.array_equal(q,16*high+low)
        for panel in range(0,prepared.outputs,128):
            banks,scales=prepared.banks[first,panel,i,j]
            for component,w in enumerate(banks):
                wi=w.astype(np.int64)
                original=q@wi.T
                high_result=high@wi.T
                low_result=low@wi.T
                assert np.array_equal(original,16*high_result+low_result)
                sums=wi.sum(axis=1)
                residual=low_result-low.sum(axis=1)[:,None]*sums[None,:]/k
                floating_w=wi.astype(np.float64)*scales[:,None]
                choices=groups(floating_w)
                energy=(original*scales[None,:])**2
                error=(residual*scales[None,:])**2
                rows=[]
                for r in range(len(q)):
                    den,num=float(energy[r].sum()),float(error[r].sum())
                    rows.append(dict(row=r,reference_energy=den,error_energy=num,relative_l2=ratio(num,den),sample_relative_l2={name:ratio(error[r,ix].sum(),energy[r,ix].sum()) for name,ix in choices.items()}))
                item['panels'].append(dict(channel_start=first,coordinate=[i,j],output_start=panel,component=component,k=k,n=len(wi),probe_columns=choices,rows=rows))
    report['operators'].append(item)
    save_report(out/'report.json',report)
    print('PARTIAL_PRODUCT_OPERATOR',identity['layer'],len(item['panels']),flush=True)
    del prepared,source,patches,weight,bias
assert len(report['operators'])==3

summaries=[]
for tolerance in (.01,.02,.05,.1):
    for probe in ('first4','norm-quantile4','topnorm4',*[f'random4-seed{s}' for s in range(16)]):
        for cadence in (1,4,8):
            counts=Counter()
            for operator in report['operators']:
                for panel in operator['panels']:
                    last=None
                    for row in panel['rows']:
                        score=row['sample_relative_l2'][probe]
                        true=row['relative_l2']
                        current_probe = row['row']%cadence==0
                        if cadence==1:
                            # Optimistic same-row evidence, NOT deployable bandwidth gain.
                            chosen=score is not None and score<=tolerance
                        else:
                            chosen=not current_probe and last is not None and last<=tolerance
                        if current_probe:
                            last=score
                        counts['rows']+=1
                        counts['low4_rows']+=int(chosen)
                        counts['scheduled_probe_rows']+=int(current_probe)
                        counts['false_accepts']+=int(chosen and (true is None or true>tolerance))
                        counts['missed_admissible_rows']+=int(not chosen and true is not None and true<=tolerance)
                        counts['admissible_rows']+=int(true is not None and true<=tolerance)
                        counts['raw_source_bytes']+=panel['k']
                        encoded=(panel['k']+1) if not chosen else ((panel['k']+1)//2+3)
                        counts['projected_source_bytes']+=((encoded+31)//32)*32
            summaries.append(dict(tolerance=tolerance,probe=probe,cadence=cadence,counts=dict(counts),same_row_oracle_diagnostic=cadence==1))
report.update(status='complete',summaries=summaries,summary=dict(operators=3,panels=sum(len(o['panels']) for o in report['operators']),row_panels=sum(len(p['rows']) for o in report['operators'] for p in o['panels']),known_controls_only=True))
save_report(out/'report.json',report)
for entry in summaries:
    if entry['probe']=='first4': print('PARTIAL_PRODUCT_GATE',entry,flush=True)
