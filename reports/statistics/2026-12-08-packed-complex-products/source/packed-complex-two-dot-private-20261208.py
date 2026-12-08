"""PRIVATE standard real embedding gate against fixed-minus coherent codes."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
import torch
from array_evidence_audit import digest
from coherent_pair_quantization import encode
from complex_winograd import ORBITS,scheme
from frozen_spatial_inputs import operators
from post_control_batch_dots import direct

root=Path.cwd();parent=root/'results/raw-winograd-frontends-20261206/report.json';p=json.loads(parent.read_text());work=root/p['work_report'];assert digest(work)==p['work_report_sha256']
torch.set_num_threads(2)


def check(a,w):
    lhs=np.concatenate(a[:2],axis=-1)
    realw=np.concatenate((w[0],-w[1]),axis=-1)
    imagw=np.concatenate((w[1],w[0]),axis=-1)
    r,rc=direct(lhs,realw.T);i,ic=direct(lhs,imagw.T)
    old=[direct(x,y.T) for x,y in zip(a,w,strict=True)]
    rr=old[0][0]-old[1][0];ii=old[0][0]+old[1][0]-old[2][0]
    np.testing.assert_array_equal(r,rr);np.testing.assert_array_equal(i,ii)
    assert np.max(abs(r),initial=0)<2**24 and np.max(abs(i),initial=0)<2**24
    return sum(c['issued_vectors'] for _,c in old),rc['issued_vectors']+ic['issued_vectors']


rng=np.random.default_rng(2179)
for k in (1,17,64,128):
    for n in (1,7,128):
        x=(rng.standard_normal((7,k))+1j*rng.standard_normal((7,k))).astype(np.complex64)
        y=(rng.standard_normal((n,k))+1j*rng.standard_normal((n,k))).astype(np.complex64)
        x[0]=0;x[1]=x[1].real*(1+1j)
        a=encode(x,'sum-aware',sign=-1);w=encode(y,'sum-aware',sign=-1)
        check(a.codes,w.codes)

out=root/'results/packed-complex-two-dot-private-20261208';out.mkdir(exist_ok=False)
result=dict(status='running',experiments_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(parent),operators=[],limitations=['PRIVATE standard Cartesian real embedding, not a new identity or novelty claim. Same already-quantized component codes/steps; no new range controller or extra runtime decision GEMM.', 'K<=128 candidates concatenate real/imag into oneK<=256 source vector and use TWO signed/permuted prepared W banks; compare THREE fixed-minus coherent products. LargerK groups retain the old path.', 'Native integer outputs compared exactly for every measured eligible group/output panel. No modified full decoder, revised shared-memory admission, finite bank/service schedule or physical energy/time proof.', 'Prepared useful code storage increases from3KN to4KN per complex coordinate. Both source-concatenation/routing and larger individual W contexts need physical accounting; fixed padded issue count is not total energy.', 'Same deterministic12 frozen SANA operators, no model downloads or output tensor archive.'])
seen=set()
for identity,data,weight,_ in operators(root,work):
 key=(identity['capture'],data['patches'].shape[1],len(weight))
 if key in seen:continue
 seen.add(key)
 if len(result['operators'])==12:break
 maps=scheme();a=(maps.input@torch.from_numpy(data['patches']).to(torch.complex64)@maps.input.t()).permute(2,3,0,1).contiguous().numpy();w=(maps.weight@torch.from_numpy(weight).to(torch.complex64)@maps.weight.t()).permute(2,3,1,0).contiguous().numpy()
 groups=[]
 for start in range(0,a.shape[-1],256):
  k=min(256,a.shape[-1]-start)
  for i,j,pair in ORBITS:
   real=pair==(i,j)
   if real:continue
   aa=encode(a[i,j,:,start:start+k],'sum-aware',sign=-1)
   old_vectors=new_vectors=oldW=newW=0
   for panel in range(0,len(weight),128):
    ww=encode(w[i,j,start:start+k,panel:panel+128].T,'sum-aware',sign=-1)
    before=sum(direct(x,y.T)[1]['issued_vectors'] for x,y in zip(aa.codes,ww.codes,strict=True))
    if k<=128:
     old,new=check(aa.codes,ww.codes);assert old==before
    else:new=before
    old_vectors+=before;new_vectors+=new
    oldW+=sum(q.nbytes for q in ww.codes)
    newW+=(4*k*len(ww.codes[0]) if k<=128 else sum(q.nbytes for q in ww.codes))
   groups.append(dict(channel_start=start,channels=k,orbit=[i,j],eligible=k<=128,baseline_vectors=old_vectors,packed_vectors=new_vectors,prepared_baseline_code_bytes=oldW,prepared_packed_code_bytes=newW))
 record=dict(**identity,input_channels=a.shape[-1],outputs=len(weight),groups=groups)
 result['operators'].append(record)
 (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
 print('TWO_DOT',len(result['operators']),identity['layer'],sum(g['baseline_vectors'] for g in groups),sum(g['packed_vectors'] for g in groups),flush=True)
result['status']='complete';result['summary']={key:sum(g[key] for op in result['operators'] for g in op['groups']) for key in ('baseline_vectors','packed_vectors','prepared_baseline_code_bytes','prepared_packed_code_bytes')};result['summary']['verified_native_eligible_groups']=sum(g['eligible'] for op in result['operators'] for g in op['groups'])
(out/'report.json').write_text(json.dumps(result,indent=2)+'\n');print('TWO_DOT_SUMMARY',json.dumps(result['summary']),flush=True)
