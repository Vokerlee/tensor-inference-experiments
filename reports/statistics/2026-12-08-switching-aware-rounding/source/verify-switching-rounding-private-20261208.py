"""Independent bitstring/finite-choice check, without executing the pilot module."""
import ast
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

root=Path.cwd();ops=root/'../../.research-local/autonomous-20261205'
source=ops/'switching-rounding-source-v2-private-20261208.py'
tree=ast.parse(source.read_text())
module=ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef)],type_ignores=[])
ns={'np':np,'pop':np.array([v.bit_count() for v in range(256)],dtype=np.uint8)}
exec(compile(module,str(source),'exec'),ns)
rng=np.random.default_rng(20261208)
def bits(v):return f'{int(v)&255:08b}'
def distance(a,b):return sum(x!=y for x,y in zip(''.join(map(bits,a)),''.join(map(bits,b))))
def independent_bus(q,size):
    previous=[0]*q.shape[1];flags=[0]*(q.shape[1]//size);data=tag=0
    for row in q:
        raw=[int(v)&255 for v in row]
        for g,start in enumerate(range(0,len(row),size)):
            entries=raw[start:start+size];old=previous[start:start+size]
            options=[]
            for flag in (0,1):
                sent=[v^(255*flag) for v in entries]
                options.append((distance(sent,old)+int(flag!=flags[g]),flag,sent))
            _,flag,sent=min(options,key=lambda x:(x[0],x[1]))
            data+=distance(sent,old);tag+=int(flag!=flags[g])
            assert [v^(255*flag) for v in sent]==entries
            previous[start:start+size]=sent;flags[g]=flag
    return dict(data_transitions=data,flag_transitions=tag,total_transitions=data+tag,flag_values=q.shape[0]*q.shape[1]//size)
bus_cases=0;optimal_groups=0
for size in (1,4,16):
    for _ in range(20):
        q=rng.integers(-127,128,size=(8,64),dtype=np.int16)
        assert ns['invert_encode'](q,size)==independent_bus(q,size)
        bus_cases+=1
for cap in (.625,.75,1.):
    for trial in range(20):
        normalized=rng.uniform(-126.9,126.9,size=(8,8))
        if trial==0:normalized[:2,:4]=[[-127,0,.49,127],[127,0,-.49,-127]]
        nearest=np.rint(normalized).astype(np.int16)
        actual,_=ns['select'](normalized,nearest,cap,2,True)
        assert np.array_equal(actual[0],nearest[0])
        previous=[0]*8;flags=[0]*4
        for row in range(8):
            for g,start in enumerate(range(0,8,2)):
                choices=[]
                for col in range(start,start+2):
                    fixed=int(nearest[row,col]);value=float(normalized[row,col])
                    candidates={fixed}
                    if row and fixed!=0:
                        for q in (int(np.floor(value)),int(np.ceil(value))):
                            if -127<=q<=127 and abs(q-value)<=cap:candidates.add(q)
                    choices.append(sorted(candidates))
                old=previous[start:start+2]
                costs=[]
                for pair in itertools.product(*choices):
                    for flag in (0,1):
                        sent=[(v&255)^(flag*255) for v in pair]
                        costs.append(distance(sent,old)+int(flag!=flags[g]))
                pair=actual[row,start:start+2]
                current=[]
                for flag in (0,1):
                    sent=[(int(v)&255)^(flag*255) for v in pair]
                    current.append((distance(sent,old)+int(flag!=flags[g]),flag,sent))
                cost,flag,sent=min(current,key=lambda x:(x[0],x[1]))
                assert cost==min(costs)
                previous[start:start+2]=sent;flags[g]=flag;optimal_groups+=1
        assert np.all(actual[nearest==0]==0)
        assert np.abs(actual-normalized).max()<=cap+1e-6
v1=json.loads((root/'results/switching-rounding-source-private-20261208/report.json').read_text())
v2=json.loads((root/'results/switching-rounding-source-v2-private-20261208/report.json').read_text())
assert v1['status']==v2['status']=='complete' and len(v1['families'])==len(v2['families'])==30
assert hashlib.sha256(source.read_bytes()).hexdigest()==v2['prototype_sha256']
matched=0
for a,b in zip(v1['families'],v2['families'],strict=True):
    for p,q in zip(a['policies'],b['policies'],strict=True):
        assert (p['method'],p['cap'],p['group_bits'])==(q['method'],q['cap'],q['group_bits'])
        for k in ('changed_codes','decoded_transitions','same_previous_values','rne_zero_codes','code_values','bus_invert','max_error_in_steps'):assert p['metrics'][k]==q['metrics'][k]
        matched+=1
proof=dict(status='complete',bitstring_bus_cases=bus_cases,exhaustive_two_byte_group_optima=optimal_groups,matched_v1_v2_policy_transition_records=matched,scope='Group optimum given actual preceding state and legal adjacent candidates, not a global temporal optimum or quality/energy guarantee.')
(ops/'switching-rounding-independent-proof-20261208.json').write_text(json.dumps(proof,indent=2)+'\n')
print(proof)
