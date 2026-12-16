"""Consume late receiver metadata at individual packet issue cutoffs."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_budgeted_issues import blocks, weights
from conv_causal_omission import order_for
from conv_ingress_mass import ceil_div
from conv_receiver_energy import PIXELS, inputs


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/conv-local-cutoff-20261216/protocol.json"
BASE = ROOT / "data/conv-ingress-mass-20261216/protocol.json"
ARCHIVE = ROOT / "reports/statistics/2026-12-16-conv-ingress-mass/evidence.zip"


def evidence():
    with ZipFile(ARCHIVE) as archive:
        return json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]


def arrivals(model, bits, beats, transport):
    interval, latency = model["reducer_interval"],model["reducer_latency"]
    bandwidth = model["metadata_bits_per_tick"]
    reducer, wire = -interval,0
    delivered = []
    for pixel in range(16):
        for beat in range(beats):
            reducer=max(pixel*beats+beat+1,reducer+interval)
        release=reducer+latency
        if transport=="record":
            wire=max(wire,release)+ceil_div(bits,bandwidth)
            delivered.append(wire)
        else:
            wire=max(wire,release*bandwidth)+bits
            delivered.append(ceil_div(wire,bandwidth))
    requirements=[max(delivered[pixel] for pixel in PIXELS[9*site:9*(site+1)]) for site in range(4)]
    ready=[0]*4
    rails=[0]*model["certifier_lanes"]
    for earliest,site in sorted((stamp,site) for site,stamp in enumerate(requirements)):
        lane=min(range(len(rails)),key=rails.__getitem__)
        rails[lane]=max(earliest,rails[lane])+model["certifier_ticks"]
        ready[site]=rails[lane]
    return ready


def retire(opportunities,start,latency,gap,step,mode):
    t, end = start,start
    retained, skipped = [],[]
    for packet, allowed in opportunities:
        limit = start if mode=="tile" else t
        if allowed is not None and allowed<=limit:
            skipped.append(packet)
            t+=step
            end=max(end,t)
        else:
            retained.append(packet)
            end=max(end,t+latency)
            t+=gap
    return dict(done=end,skipped=skipped,retained=len(retained))


def optimum(opportunities,start,latency,gap,step):
    # At equal position and skip count the next issue time is the same.
    # Only the earliest latest-completion label survives.
    frontier={0:(start,())}
    for i,(packet,allowed) in enumerate(opportunities):
        new={}
        for count,(end,skips) in frontier.items():
            at=start+gap*(i-count)+step*count
            dispatched=(max(end,at+latency),skips)
            new[count]=min(new.get(count,dispatched),dispatched)
            if allowed is not None and allowed<=at:
                dropped=(max(end,at+step),(*skips,packet))
                new[count+1]=min(new.get(count+1,dropped),dropped)
        frontier=new
    _,(finish,skipped)=min(frontier.items(),key=lambda item:(item[1][0],-item[0],item[1][1]))
    return dict(done=finish,skipped=skipped,retained=len(opportunities)-len(skipped))


def simulate(order, gain, allowed, ready, start, rate, step):
    latency,gap=rate
    times=[(packet,max((ready[site] for site,x in enumerate(gain[packet]) if x),default=0)
            if packet in allowed else None) for packet in order]
    baseline=start+(len(order)-1)*gap+latency
    tile=retire(times,start,latency,gap,step,"tile")
    local=retire(times,start,latency,gap,step,"local")
    best=optimum(times,start,latency,gap,step)
    assert best["done"] <= min(tile["done"],local["done"])
    assert max(tile["done"],local["done"]) <= baseline
    assert len(local["skipped"])>=len(best["skipped"])
    if latency==gap:
        assert local["done"]==best["done"]
    return dict(baseline=baseline,tile=tile,local=local,optimal=best)


def produce(cfg,previous):
    _, source, _, raw=inputs()
    models=[item for item in previous["timing_models"] if item["name"] in cfg["timing_models"]]
    result=[]
    for case in evidence():
        capture=raw[tuple(case["key"])]
        filters=weights(len(capture)//8,source["active_outputs"],case["family"])
        packets={name:list(blocks(capture,filters,source["active_outputs"],name))
                 for name in ("im2col","winograd")}
        observations=[o for o in case["observations"] if o["policy"]=="streamed" and o["bits"] in cfg["mantissas"]]
        for (observation,model,transport) in product(observations,models,cfg["transport"]):
            ready=arrivals(model,observation["record_bits"],2,transport)
            for view in observation["views"]:
                mode,join=view["mode"],view["join"]
                gains=[packet[2] for packet in packets[mode]]
                start=32+(previous["prepare_ticks"] if mode=="winograd" else 0)
                for order_name,cut,rate in product(("canonical","defer"),("fused","per_coordinate"),cfg["matrix_models"]):
                    order=order_for(packets[mode],order_name,1 if join=="sum" else -1)
                    allowed=set(view["omissions"][cut])
                    timings=simulate(order,gains,allowed,ready,start,rate,cfg["skip_ticks"])
                    result.append(dict(key=case["key"],family=case["family"],bits=observation["bits"],
                                       model=model["name"],transport=transport,mode=mode,join=join,
                                       region=view["region"],order=order_name,cut=cut,rate=rate,
                                       site_ready=ready,start=start,timings=timings))
    return result


def control():
    opportunities=[(0,0),(1,4)]
    return dict(local=retire(opportunities,0,16,4,1,"local"),
                optimal=optimum(opportunities,0,16,4,1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    target=parser.parse_args().output
    cfg,previous=(json.loads(p.read_bytes()) for p in (DATA,BASE))
    result=produce(cfg,previous)
    payload=dict(cases=result,control=control())
    target.mkdir(exist_ok=False,parents=True)
    (target/"summary.json.gz").write_bytes(gzip.compress(json.dumps(payload,sort_keys=True).encode(),mtime=0))
    print(json.dumps({"cases":len(result)},sort_keys=True),flush=True)


if __name__=="__main__":
    main()
