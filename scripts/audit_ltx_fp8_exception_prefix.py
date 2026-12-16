"""Check exception thresholds, bounded queues and downstream choices independently."""

import argparse
from bisect import insort
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_ltx_silu_retention import source, table, search

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/ltx-fp8-exception-prefix-20261216/protocol.json'


def nearest_grid(x, exp):
    spacing = 1 << exp
    q,r = divmod(x,spacing)
    return (q+int(2*r>spacing or (2*r==spacing and q%2)))*spacing


def cuts(abs_value,grid):
    normal = max(grid-133,abs_value.bit_length()-4)
    old = abs(nearest_grid(abs_value,normal)-abs_value)
    stop = next(exp for exp in range(normal+1,max(normal+2,abs_value.bit_length()+2))
                if abs(nearest_grid(abs_value,exp)-abs_value)>old)
    return normal+10,stop+9


def audit_panels(values,protocol):
    settings = list(product(protocol['tag_modes'],protocol['capacities']))
    grid = protocol['grid_bits']
    width = protocol['panel']
    result=[]
    for offset in range(0,len(values)-width,width):
        xs=values[offset:offset+width]
        integer = table(xs,grid,False)
        fp8 = table(xs,grid,True)
        header = fp8[1].bit_length()-1+9
        groups={kind:[] for kind in protocol['tag_modes']}
        corrections = 0
        for index,x in enumerate(xs):
            if x:
                first,exact=cuts(abs(x),grid)
                for name,t in zip(protocol['tag_modes'],(first,exact),strict=True):
                    groups[name].append((t,index))
                normal=abs(nearest_grid(abs(x),first-10)-abs(x))
                actual=abs(search(fp8,abs(x))-abs(x))
                assert (actual>normal)==(exact<=header)
                corrections += int(actual>normal)
        policy_info={}
        for name,capacity in settings:
            tags = groups[name]
            ordered=[]
            changes=0
            for key in tags:
                if len(ordered)<capacity or (ordered and key<ordered[-1]):
                    changes+=1
                    insort(ordered,key)
                    if len(ordered)>capacity:
                        ordered.pop()
            active = sum(threshold<=header for threshold,_ in tags)
            assert sum(t<=header for t,_ in ordered)==min(capacity,active)
            policy_info[name,capacity] = [active,changes,active>capacity]
        assert corrections==policy_info['first_loss',0][0]
        losses = [[(search(codes,abs(x))-abs(x))**2 for x in xs] for codes in (integer,fp8)]
        result.append((xs,losses,policy_info))
    return result


def audit_allocations(rows,fixture,prev,recorded,protocol):
    width = protocol['panel']
    eps=protocol['epsilon_denominator']
    energy=protocol['channels'] << (2*protocol['grid_bits'])
    paid=[]
    for index,(xs,losses,flags) in enumerate(rows):
        energy+=eps*sum(z*z for z in xs)
        weight=[]
        for slot,x in enumerate(xs):
            gain,shift=fixture[(index*width+slot)%len(fixture)]
            slope=14 if x*gain<=0 and shift<=0 else 32
            weight.append((slope*gain)**2)
        losses = [sum(w*d for w,d in zip(weight,items,strict=True)) for items in losses]
        paid.append((energy,losses,flags))
    menu=list(product(protocol['tolerance_denominators'],protocol['tag_modes'],protocol['capacities'],protocol['policies']))
    for (target,name,capacity,policy),chosen in zip(menu,recorded,strict=True):
        assert len(chosen)==len(paid) and all(0<=mode<=2 for mode in chosen)
        cumulative=0
        for index,(choice,(available,losses,flags)) in enumerate(zip(chosen,paid,strict=True)):
            if policy=='replay':
                assert choice==prev[str(target)]['sign']['choices'][index]
            failed=flags[name,capacity][-1]
            allowed=(0,2) if failed and policy=='skip_fp8' else (0,1,2)
            assert choice in allowed
            losses=[*losses,0]
            def fits(mode):
                return (cumulative+losses[mode])*eps*target**2<=784*available
            assert fits(choice) and not any(fits(mode) for mode in allowed if mode<choice)
            cumulative+=losses[choice]
        yield target,name,capacity,policy,chosen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args()
    frozen=PROTOCOL.read_bytes()
    protocol=json.loads(frozen)
    digest=sha256(frozen).hexdigest()
    assert (args.directory/'protocol.txt').read_text().strip()==digest
    reference={}
    for parent,d in protocol['parent_evidence'].items():
        assert sha256((ROOT/parent).read_bytes()).hexdigest()==d
        if 'ltx-silu-retention' in parent:
            with zipfile.ZipFile(ROOT/parent) as old:
                for line in old.read('cases.jsonl').splitlines():
                    row=json.loads(line)
                    reference[tuple(row['labels']),row['fixture']]=row['policies']
    counters=defaultdict(Counter)
    policy_totals=defaultdict(Counter)
    active_hist=defaultdict(Counter)
    cases=0
    widths=(65,129,256)
    with (args.directory/'cases.jsonl').open(encoding='utf-8') as stream:
        for labels,values in source(protocol):
            row=json.loads(next(stream))
            assert row['labels']==labels
            verified=audit_panels(values,protocol)
            assert row['audit']==[list(panel[2].values()) for panel in verified]
            cases+=1
            for _,_,groups in verified:
                for (name,k),(active,writes,fail) in groups.items():
                    stats=counters[name,k]
                    stats['panels']+=1
                    stats['overflows']+=int(fail)
                    stats['visits']+=protocol['panel'] if fail else active
                    stats['queue_writes']+=writes
                    if k==0:
                        active_hist[name][active]+=1
            for name,fixture in protocol['fixtures'].items():
                old=reference.pop((tuple(labels),name))
                for target,tag,cap,policy,chosen in audit_allocations(verified,fixture,old,row['choices'][name],protocol):
                    stats=policy_totals[name,target,tag,cap,policy]
                    stats['rows']+=1
                    stats['bytes']+=sum(widths[i] for i in chosen)
                    stats['peak']=max(stats['peak'],sum(widths[i] for i in chosen))
        assert next(stream,None) is None and not reference
    output=dict(cases=cases,protocol_sha256=digest,active_hist=active_hist,
                capacities=[dict(tag=k[0],capacity=k[1],**v) for k,v in sorted(counters.items())],
                choices=[dict(fixture=k[0],target=k[1],tag=k[2],capacity=k[3],policy=k[4],**v)
                         for k,v in sorted(policy_totals.items())])
    (args.directory/'audit.json').write_text(json.dumps(output,indent=2)+'\n')
    print(f'Verified {cases} exception traces and bounded replay or no-replay choices',flush=True)


if __name__=='__main__':
    main()
