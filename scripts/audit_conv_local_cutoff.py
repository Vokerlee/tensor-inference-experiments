"""Replay metadata link slots, arithmetic, and optimal no-wait schedules."""

import argparse
from collections import Counter, deque
from functools import cache
import gzip
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_conv_budgeted_issues import block_inputs
from audit_conv_causal_omission import reduce_pair, round_p24
from conv_receiver_energy import PIXELS, inputs


ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/conv-local-cutoff-20261216/protocol.json"
BASE=ROOT/"data/conv-ingress-mass-20261216/protocol.json"
ARCHIVE=ROOT/"reports/statistics/2026-12-16-conv-ingress-mass/evidence.zip"


def delivered_sites(model, bits, transport):
    ready=[]
    start=-model["reducer_interval"]
    for beat in range(32):
        start=max(beat+1,start+model["reducer_interval"])
        if beat%2:
            ready.append(start+model["reducer_latency"])
    queue=deque()
    done=[]
    cursor=0
    tick=ready[0]
    while len(done)<len(ready):
        while cursor<len(ready) and ready[cursor]<=tick:
            queue.append(bits)
            cursor+=1
        budget=model["metadata_bits_per_tick"]
        while budget and queue:
            served=min(queue[0],budget)
            queue[0]-=served
            budget-=served
            if queue[0]==0:
                queue.popleft()
                done.append(tick+1)
                if transport=="record":
                    break
        tick+=1

    waiting=sorted((max(done[i] for i in PIXELS[j:j+9]),j//9) for j in range(0,len(PIXELS),9))
    output=[None]*4
    next_free=[0]*model["certifier_lanes"]
    for time,site in waiting:
        lane=next_free.index(min(next_free))
        start=max(time,next_free[lane])
        output[site]=start+model["certifier_ticks"]
        next_free[lane]=output[site]
    return output


def audited_end(order, drops, release, start, rate, step, mode):
    latency,gap=rate
    chosen=set(drops)
    assert len(chosen)==len(drops) and chosen.issubset(order)
    seen=[]
    dispatched=0
    retirement=start
    for i,packet in enumerate(order):
        skips=len(seen)
        time=start+gap*(i-skips)+step*skips
        available=packet in release and release[packet]<=(start if mode=="tile" else time)
        if packet in chosen:
            assert available
            seen.append(packet)
            finish=time+step
        else:
            assert mode=="optimal" or not available
            dispatched+=1
            finish=time+latency
        retirement=max(retirement,finish)
    assert seen==drops
    return retirement,dispatched


def independent_optimum(order, release, start, rate, step):
    latency,gap=rate
    reachable={0}
    best=None
    for count, packet in enumerate(order):
        following=set(reachable)
        for skips in reachable:
            at=start+gap*(count-skips)+step*skips
            # This packet is the last kept one; everyone in the
            # remaining suffix must have a valid local certificate.
            last=start+gap*(count-skips)+step*skips+latency
            suffix=order[count+1:]
            if all(p in release and release[p]<=at+gap+i*step for i,p in enumerate(suffix)):
                end=max(last,at+gap+len(suffix)*step) if suffix else last
                best=end if best is None else min(best,end)
            if packet in release and release[packet]<=at:
                following.add(skips+1)
        reachable=following
    if len(order) in reachable:
        end=start+len(order)*step
        best=end if best is None else min(best,end)
    assert best is not None
    return best


def control_check(control, counts):
    release={0:0,1:4}
    for mode,sample in control.items():
        end,retained=audited_end([0,1],sample["skipped"],release,0,(16,4),1,mode)
        assert [end,retained]==[sample["done"],sample["retained"]]
    assert independent_optimum([0,1],release,0,(16,4),1)==control["optimal"]["done"]==16
    assert control["local"]["done"]==17
    for values,rate in product(product((None,0,1,4,7),repeat=4),((4,4),(16,2),(64,1))):
        gates={i:r for i,r in enumerate(values) if r is not None}
        latency,gap=rate
        candidates=[]
        for mask in range(1<<4):
            t=finish=0
            valid=True
            for i in range(4):
                if mask>>i & 1:
                    if gates.get(i,t+1)>t:
                        valid=False
                        break
                    t+=1
                    finish=max(finish,t)
                else:
                    finish=max(finish,t+latency)
                    t+=gap
            if valid:
                candidates.append(finish)
        assert independent_optimum(list(range(4)),gates,0,rate,1)==min(candidates)
        counts["exhaustive_control_cases"]+=1


def actual_readout(values,sign,rounded):
    if rounded:
        return [round_p24(x) for x in reduce_pair([round_p24(z) for z in values],sign)]
    return reduce_pair(values,sign)


def audit_numerics(terms,gains,skipped,mask,region,sign,reference,cut):
    bias=[0]*len(reference) if region=="relu" else [-reference[4*(i//4)+1] for i in range(len(reference))]
    expected=[max(0,r+b) for r,b in zip(reference,bias,strict=True)]
    pending=set(skipped)
    used=[None]*len(reference)
    for packet in pending:
        for i,k in enumerate(mask):
            if gains[packet][i%4]:
                assert k is not None
                used[i]=k
        for i in range(0,len(reference),2):
            a,b=terms[packet][i:i+2]
            assert a*bool(mask[i])+sign*b*bool(mask[i+1])==0
    kept=[value for packet,value in enumerate(terms) if packet not in pending]
    partial=[b+sum(column) for b,column in zip(bias,zip(*kept,strict=True),strict=True)] if kept else bias
    actual=[]
    for i,z in enumerate(partial):
        status=used[i]
        if status is not None:
            full=reference[i]+bias[i]
            assert full>=0 if status else full<=0
        actual.append(max(0,z) if status is None else z*status)
    assert actual_readout(actual,sign,False)==actual_readout(expected,sign,False)
    if cut=="per_coordinate":
        assert actual_readout(actual,sign,True)==actual_readout(expected,sign,True)
    return sum(k is not None for k in used)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    target=parser.parse_args().directory
    cfg,base=(json.loads(p.read_bytes()) for p in (DATA,BASE))
    payload=json.loads(gzip.decompress((target/"summary.json.gz").read_bytes()))
    with ZipFile(ARCHIVE) as archive:
        source=json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]
    _, native, old, raw=inputs()
    names={(tuple(row["key"]),row["family"]):row["reference"]
           for row in old if row["path"]=="im2col" and row["bits"]==8}
    models=[item for item in base["timing_models"] if item["name"] in cfg["timing_models"]]
    counts, totals, examples=Counter(),Counter(),{}
    control_check(payload["control"],counts)
    stream=iter(payload["cases"])
    for case in source:
        head=tuple(case["key"])
        family=case["family"]
        reference=names[head,family]
        packets={mode:list(block_inputs(raw[head],native["active_outputs"],family,mode))
                 for mode in ("im2col","winograd")}
        gains={mode:[item[2] for item in data] for mode,data in packets.items()}
        terms={mode:[[2*g*sum(x*w for x,w in zip(op,row,strict=True)) for row in matrix for g in gain]
                     for op,matrix,gain in data] for mode,data in packets.items()}
        for contributions in terms.values():
            assert list(map(sum,zip(*contributions,strict=True)))==reference

        @cache
        def numerical(mode,region,sign,omitted,mask,cut):
            return audit_numerics(terms[mode],gains[mode],omitted,mask,region,sign,reference,cut)

        previous=[o for o in case["observations"] if o["policy"]=="streamed" and o["bits"] in cfg["mantissas"]]
        for observer,model,transport in product(previous,models,cfg["transport"]):
            readiness=delivered_sites(model,observer["record_bits"],transport)
            for view in observer["views"]:
                mode,join=view["mode"],view["join"]
                sign=1 if join=="sum" else -1
                start=32+base["prepare_ticks"]*(mode=="winograd")
                for order_name,cut,rate in product(("canonical","defer"),("fused","per_coordinate"),cfg["matrix_models"]):
                    record=next(stream)
                    labels=(head,family,observer["bits"],model["name"],transport,mode,join,view["region"],
                            order_name,cut,rate)
                    assert labels==(tuple(record["key"]),*(record[x] for x in
                        ("family","bits","model","transport","mode","join","region","order","cut","rate")))
                    assert record["site_ready"]==readiness and record["start"]==start
                    order=list(range(len(packets[mode])))
                    if order_name=="defer":
                        order.sort(key=lambda i: sum(abs(a+sign*b) for a,b in
                                   zip(gains[mode][i][::2],gains[mode][i][1::2],strict=True)),reverse=True)
                    release={i:max((readiness[j] for j,g in enumerate(gains[mode][i]) if g),default=0)
                             for i in view["omissions"][cut]}
                    baseline=start+(len(order)-1)*rate[1]+rate[0]
                    matrix=record["timings"]
                    assert matrix["baseline"]==baseline
                    for policy in ("tile","local","optimal"):
                        sample=matrix[policy]
                        done,retained=audited_end(order,sample["skipped"],release,start,rate,cfg["skip_ticks"],policy)
                        assert [done,retained]==[sample["done"],sample["retained"]]
                        numerical(mode,view["region"],sign,tuple(sorted(sample["skipped"])),tuple(view["sealed"]),cut)
                    best=independent_optimum(order,release,start,rate,cfg["skip_ticks"])
                    assert best==matrix["optimal"]["done"]
                    assert len(matrix["local"]["skipped"])>=len(matrix["optimal"]["skipped"])
                    counts["time_optimal_omits_less"]+=len(matrix["local"]["skipped"])>len(matrix["optimal"]["skipped"])
                    counts["audited_schedules"]+=1
                    key="/".join(map(str,labels[1:-1]))+f"/{rate[0]},{rate[1]}"
                    tile,local,optimal=(matrix[p]["done"] for p in ("tile","local","optimal"))
                    if local<tile:
                        totals[key+"/local_wins"]+=1
                        examples.setdefault("local/"+key,record)
                    if optimal<local:
                        totals[key+"/optimal_wins"]+=1
                        examples.setdefault("optimum/"+key,record)
                    totals[key+"/tile_savings"]+=baseline-tile
                    totals[key+"/local_savings"]+=baseline-local
                    totals[key+"/optimal_savings"]+=baseline-optimal
        counts["readout_reconstructions"]+=numerical.cache_info().misses
    assert next(stream,None) is None
    data=dict(counts=counts,totals=totals,samples=examples)
    (target/"audit.json").write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
    print(json.dumps(counts,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
