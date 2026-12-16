"""Replay interval rebases, causal metadata service, and paired readouts."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from math import gcd
from pathlib import Path
from zipfile import ZipFile

from audit_attention_common_path_guard import common_finish
from audit_attention_packet_selection import CAPTURE, compile_choices, heads, prepare
from audit_conv_budgeted_issues import block_inputs
from audit_conv_causal_omission import model_limits, round_p24, rounding_cut, select_mask
from conv_receiver_energy import PIXELS, inputs


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/conv-ingress-mass-20261216/protocol.json"
ATTENTION = ROOT / "reports/statistics/2026-12-16-attention-common-path-guard/evidence.zip"
ATTENTION_TIMING = ROOT / "data/attention-shared-staging-20261216/protocol.json"


def audit_code(values, bits, beat, kind, reported, header, counts):
    stream = [[max(0,s*x) for x in values] for s in (1,-1)]
    exact = list(map(sum,stream))
    if kind=="fixed":
        exponent = max(max(exact).bit_length()-bits,0)
        q = 2**exponent
        pairs = [[value//q,-(-value//q)] for value in exact]
        assert all(u-l<=1 and l.bit_length()<=bits for l,u in pairs)
    else:
        exponent = 0
        pairs = [[0,0],[0,0]]
        for lo in range(0,len(values),beat):
            hi = min(lo+beat,len(values))
            reading = max(abs(x) for x in values[:hi])
            new_exponent = max(0,reading.bit_length()-bits)
            q,old = 2**new_exponent, 2**exponent
            for sign in range(2):
                previous_low,previous_high = pairs[sign]
                lower,upper = [],[]
                for x in stream[sign][lo:hi]:
                    value,loss = divmod(x,q)
                    lower.append(value)
                    upper.append(value+bool(loss))
                a,b = previous_low*old,previous_high*old
                pairs[sign] = [a//q+sum(lower),-(-b//q)+sum(upper)]
                floor,ceiling = pairs[sign]
                assert ceiling-floor <= hi
                assert floor <= hi*((1<<bits)-1)
                assert floor*q <= sum(stream[sign][:hi]) <= ceiling*q
                counts["stream_prefix_interval_checks"] += 1
            exponent = new_exponent
    assert reported==[exponent,pairs] and exponent.bit_length()<=header
    decoded = [[lo*(1<<exponent),hi*(1<<exponent)] for lo,hi in pairs]
    for x,(a,b) in zip(exact,decoded,strict=True):
        assert a<=x<=b
    return decoded


def independent_ranges(packets, source):
    size = 4*len(packets[0][1])
    lows,highs = [0]*size,[0]*size
    for i, (_, kernel,gain) in enumerate(packets):
        p,n = source[PIXELS[i]]
        for o,weights in enumerate(kernel):
            floor,ceiling = min(weights),max(weights)
            lower = min(floor*a-ceiling*b for a,b in product(p,n))
            upper = max(ceiling*a-floor*b for a,b in product(p,n))
            for j,axis in enumerate(gain):
                if axis:
                    l,h = sorted((2*axis*lower,2*axis*upper))
                    lows[4*o+j] += l
                    highs[4*o+j] += h
    return lows,highs


def event_times(model,bits,channels,cfg,mode):
    reducer, wire, certifier = 0,0,[0]*model["certifier_lanes"]
    bit_time = -(-bits//model["metadata_bits_per_tick"])
    beats = channels//cfg["beat_words"]
    arrivals = []
    for beat in range(16*beats):
        start = max(beat+1,reducer)
        reducer = start+model["reducer_interval"]
        if (beat+1)%beats==0:
            wire = max(start+model["reducer_latency"],wire)+bit_time
            arrivals.append(wire)
    ready = [max(arrivals[PIXELS[j]] for j in range(i,i+9)) for i in range(0,len(PIXELS),9)]
    for time in sorted(ready):
        first = certifier.index(min(certifier))
        certifier[first] = max(time,certifier[first])+model["certifier_ticks"]
    return max(certifier),16*beats+(cfg["prepare_ticks"] if mode=="winograd" else 0)


def readout(values,sign,rounded=False):
    if rounded:
        return [round_p24(round_p24(a)+sign*round_p24(b))
                for a,b in zip(values[::2],values[1::2],strict=True)]
    return [a+sign*b for a,b in zip(values[::2],values[1::2],strict=True)]


def audit_view(view, kernels, terms, profile, reference, bounds, counts, summaries, cfg, tag):
    mode,region,join = [view[key] for key in ("mode","region","join")]
    bias = [0]*len(reference) if region=="relu" else [-reference[4*(i//4)+1] for i in range(len(reference))]
    actual = [a+b for a,b in zip(reference,bias,strict=True)]
    lows,highs = [[v+b for v,b in zip(bound,bias,strict=True)] for bound in bounds]
    assert all(a<=v<=b for a,v,b in zip(lows,actual,highs,strict=True))
    known = [None]*len(reference)
    select_mask(lows,highs,known)
    assert known==view["sealed"]
    summaries[tag+"/coordinates_certified"] += sum(k is not None for k in known)
    sign = -1 if join=="contrast" else 1
    _,represented = rounding_cut(*profile,bias)
    for cut in ("fused","per_coordinate"):
        impl = view["omissions"][cut]
        matched = []
        for i,(_,matrix,gain) in enumerate(kernels):
            okay = True
            for j,w in enumerate(matrix):
                for site in range(0,4,2):
                    a,b = gain[site:site+2]
                    left,right = 4*j+site,4*j+site+1
                    x,y = known[left],known[right]
                    if (a and x is None) or (b and y is None):
                        okay=False
                    if cut=="per_coordinate" and ((a and x and not represented[left])
                                                   or (b and y and not represented[right])):
                        okay=False
                    if any((a*bool(x)+sign*b*bool(y))*coefficient for coefficient in w):
                        okay=False
            if okay:
                matched.append(i)
        assert matched==impl
        remaining = [term for i,term in enumerate(terms) if i not in impl]
        partial = [b+sum(row) for b,row in zip(bias,zip(*remaining,strict=True),strict=True)] if remaining else bias
        affine = [value if locked is True else 0 if locked is False else max(0,value)
                  for value,locked in zip(partial,known,strict=True)]
        assert readout(affine,sign)==readout([max(0,z) for z in actual],sign)
        if cut=="per_coordinate":
            assert readout(affine,sign,rounded=True)==readout([max(0,z) for z in actual],sign,rounded=True)
        counts["readout_checks"]+=1
        summaries[tag+f"/{cut}/omission_cases"] += bool(impl)
        summaries[tag+f"/{cut}/omitted"] += len(impl)


def audit_timing(view, models, cfg, bits, reports):
    for model, result in zip(models,view["dispatch"],strict=True):
        scheduled, base_ready = event_times(model,bits,256,cfg,view["mode"])
        assert result["model"]==model["name"]
        assert result["ready"]==[scheduled,base_ready]
        whole = 16 if view["mode"]=="winograd" else 36
        base = base_ready+cfg["matrix_latency"]+(whole-1)*cfg["matrix_gap"]
        for cut,skip in view["omissions"].items():
            candidates = whole-len(skip)
            work = cfg["matrix_latency"]+(candidates-1)*cfg["matrix_gap"] if candidates else 0
            held = max(scheduled,base_ready)+cfg["control_ticks"]+work
            timely = held if scheduled<=base_ready and skip else base
            assert result["full"][cut]==[base,timely,held]
            assert timely<=base
            reports[cut,model["name"]]=(base,timely,held)


def attention_mass(errors, bits, beat):
    support = [[max(0,s*x) for x in errors] for s in (1,-1)]
    if bits is None:
        return [(sum(seq),sum(seq)) for seq in support]
    previous=1
    bounds=[(0,0),(0,0)]
    for stop in range(beat,len(errors)+beat,beat):
        scale=2**max(0,max(map(abs,errors[:stop])).bit_length()-bits)
        ratio=scale//previous
        following=[]
        for row,(lo,hi) in zip(support,bounds,strict=True):
            batch=row[stop-beat:stop]
            floor=lo//ratio+sum(v//scale for v in batch)
            roof=-(-hi//ratio)+sum(-(-v//scale) for v in batch)
            assert roof-floor<=min(stop,len(errors))
            following.append((floor,roof))
        previous,bounds=scale,following
    return [(lo*previous,hi*previous) for lo,hi in bounds]


def audit_attention(data,cfg,counts,totals):
    with ZipFile(ATTENTION) as archive:
        saved = json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]
    timing=json.loads(ATTENTION_TIMING.read_bytes())
    numeric={}
    for head,raw_p,raw_v,ep,ev in heads(json.loads(CAPTURE.read_bytes())):
        if head[0]!=512:
            continue
        p,v=prepare(raw_p,raw_v,ep,ev)
        labels=compile_choices(p,v,64)
        columns={packet:[(min(col),max(col)) for col in zip(*v[packet[0]:packet[1]],strict=True)]
                 for packet in labels if packet[2]=="direct"}
        numeric[tuple(head)]=p,v,labels,columns
    evaluated={}
    for old,record in zip(saved,data,strict=True):
        head=tuple(record["head"])
        assert [old[x] for x in ("head","k","ticks")]==[record[x] for x in ("head","k","ticks")]
        p,v,labels,columns=numeric[head]
        acceptable_exact=None
        for b in [None,*cfg["mantissas"]]:
            key="exact" if b is None else str(b)
            accepted=[]
            for path,_ in old["paths"]:
                spans=[tuple(packet) for packet in path if packet[2]=="direct"]
                qualified=True
                for position,row in enumerate(old["pair"]):
                    low,high=[0]*len(v[0]),[0]*len(v[0])
                    for packet in spans:
                        signature=head,row,b,packet
                        if signature not in evaluated:
                            start,stop,_=packet
                            res=[q-r for q,r in zip(labels[packet][row][0],p[row][start:stop],strict=True)]
                            pos,neg=attention_mass(res,b,cfg["beat_words"])
                            evaluated[signature]=[(min(lo*a-hi*z for a,z in product(pos,neg)),
                                                   max(hi*a-lo*z for a,z in product(pos,neg)))
                                                  for lo,hi in columns[packet]]
                        for j,(a,bound) in enumerate(evaluated[signature]):
                            low[j]+=a
                            high[j]+=bound
                    actual=list(map(sum,zip(*(labels[packet][row][2] for packet in spans),strict=True))) if spans else [0]*len(low)
                    for x,a,u in zip(actual[:len(low)],low,high,strict=True):
                        assert a<=x<=u
                    qualified &= max(max(high),-min(low))<=old["limits"][position]
                    counts["attention_receiver_cases"]+=1
                if qualified:
                    accepted.append(path)
            if b is None:
                acceptable_exact={tuple(map(tuple,path)) for path in accepted}
            else:
                assert {tuple(map(tuple,path)) for path in accepted}<=acceptable_exact
            best=min(accepted,key=lambda path:(len(path),path))
            end=common_finish(len(best),record["ticks"],timing)
            result=dict(candidates=len(accepted),path=best,time=end,win=end<old["baselines"][0])
            assert result==record["policies"][key]
            totals[f"attention/{key}/admissible"]+=len(accepted)
            totals[f"attention/{key}/strict"]+=result["win"]
        counts["attention_pairs"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    target=parser.parse_args().directory
    cfg=json.loads(DATA.read_bytes())
    raw=json.loads(gzip.decompress((target/"summary.json.gz").read_bytes()))
    _, spec, earlier, captures = inputs()
    counts, summaries, samples = Counter(), Counter(), {}
    expected=[row for row in earlier if row["path"]=="im2col" and row["bits"]==8]
    for original,case in zip(expected,raw["cases"],strict=True):
        assert case["key"]==original["key"] and case["family"]==original["family"]
        family=case["family"]
        captured=captures[tuple(case["key"])]
        paths={mode:list(block_inputs(captured,spec["active_outputs"],family,mode))
               for mode in ("im2col","winograd")}
        physical={pixel:x for (x,_,_),pixel in zip(paths["im2col"],PIXELS,strict=True)}
        raw_grid=gcd(*(value for values in physical.values() for value in values))
        grid=raw_grid & -raw_grid
        peak=max(abs(value) for values in physical.values() for value in values)
        terms={mode:[[2*s*sum(a*b for a,b in zip(x,w,strict=True)) for w in filters for s in gain]
                     for x,filters,gain in packets] for mode,packets in paths.items()}
        profiles={mode:model_limits(packets,grid,peak*(4 if mode=="winograd" else 1))
                  for mode,packets in paths.items()}
        previous=original["reference"]
        assert all(list(map(sum,zip(*vectors,strict=True)))==previous for vectors in terms.values())
        last_streamed=None
        boundary={}
        for (policy,bits),model in zip(product(("fixed","streamed"),cfg["mantissas"]),case["observations"],strict=True):
            assert (model["policy"],model["bits"])==(policy,bits)
            rows={int(k):v for k,v in model["encoded"].items()}
            assert rows.keys()==physical.keys()
            decoded={pixel:audit_code(values,bits,cfg["beat_words"],policy,rows[pixel],cfg["header_bits"],counts)
                     for pixel,values in physical.items()}
            if policy=="streamed":
                if last_streamed is not None:
                    for pixel,pairs in decoded.items():
                        for (a,b),(lo,hi) in zip(last_streamed[pixel],pairs,strict=True):
                            assert a<=lo<=hi<=b
                            counts["nested_stream_interval_checks"]+=1
                last_streamed=decoded
            expected_bits=cfg["header_bits"]+2*(bits+1 if policy=="fixed" else bits+8+9)
            assert model["record_bits"]==expected_bits
            bounds=independent_ranges(paths["im2col"],decoded)
            for identity,view in zip(product(paths,("relu","threshold"),("contrast","sum")),model["views"],strict=True):
                mode,region,join=identity
                assert identity==tuple(view[k] for k in ("mode","region","join"))
                tag=f"{mode}/{family}/{region}/{join}/{policy}/{bits}"
                audit_view(view,paths[mode],terms[mode],profiles[mode],previous,bounds,counts,summaries,cfg,tag)
                timing={}
                audit_timing(view,cfg["timing_models"],cfg,expected_bits,timing)
                for (cut,machine),(base,actual,waiting) in timing.items():
                    summaries[f"{tag}/{cut}/{machine}/timely_win"]+=actual<base
                    summaries[f"{tag}/{cut}/{machine}/wait_loss"]+=waiting>base
                    if actual<base:
                        label=f"{tag}/{cut}/{machine}"
                        samples.setdefault(label,dict(key=case["key"],ready=view["dispatch"],omitted=view["omissions"][cut]))
                    if policy=="streamed" and machine=="boundary_metadata" and bits in (4,8):
                        boundary[identity,cut,bits]=(base,actual,len(view["omissions"][cut]))
        for identity,cut in product(product(paths,("relu","threshold"),("contrast","sum")),
                                    ("fused","per_coordinate")):
            base,early,coarse=boundary[identity,cut,4]
            baseline,late,fine=boundary[identity,cut,8]
            assert base==baseline
            if early<late and coarse<=fine:
                counts["wider_interval_record_loses_deadline"]+=1
                samples.setdefault("deadline_reversal",dict(key=case["key"],view=identity,cut=cut,
                                                            narrow=[early,coarse],wide=[late,fine],base=base))
        counts["cases"]+=1
    audit_attention(raw["attention"],cfg,counts,summaries)
    payload=dict(counts=counts,totals=summaries,samples=samples)
    (target/"audit.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    print(json.dumps(counts,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
