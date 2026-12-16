"""Evaluate bounded-width ingress intervals before convolution dispatch."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from attention_common_path_guard import CAPTURE, common_schedule, heads
from attention_packet_operands import e4_encode, matched
from conv_budgeted_issues import BT, biases, blocks, weights
from conv_causal_omission import (can_omit, coefficient_bounds, display, low_bit,
                                 remember, rounding_profile, total_bounds)
from conv_receiver_energy import PIXELS, dot, inputs


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/conv-ingress-mass-20261216/protocol.json"
ATTENTION = ROOT / "reports/statistics/2026-12-16-attention-common-path-guard/evidence.zip"
ATTENTION_TIMING = ROOT / "data/attention-shared-staging-20261216/protocol.json"
JOINS = ("contrast", "sum")


def ceil_div(x, y):
    return -(-x//y)


def shift_for(x, bits):
    return max(0, x.bit_length()-bits)


def fixed_metadata(values, bits):
    # A transport-only control with exact signed mass accumulation.
    sums = [sum(max(0, sign*x) for x in values) for sign in (1, -1)]
    shift = shift_for(max(sums), bits)
    quantum = 1 << shift
    return shift, [(x//quantum, ceil_div(x,quantum)) for x in sums]


def streamed_metadata(values, bits, beat):
    previous = 0
    bounds = [(0,0), (0,0)]
    for start in range(0,len(values),beat):
        block = values[start:start+beat]
        next_shift = max(previous,shift_for(max(map(abs,block)),bits))
        factor = 1 << (next_shift-previous)
        quantum = 1 << next_shift
        updated = []
        for (lower,upper),sign in zip(bounds,(1,-1),strict=True):
            magnitudes = [max(0,sign*x) for x in block]
            a = lower//factor + sum(x//quantum for x in magnitudes)
            b = ceil_div(upper,factor) + sum(ceil_div(x,quantum) for x in magnitudes)
            assert b - a <= start + len(block)
            assert a <= (start+len(block))*((1<<bits)-1)
            updated.append((a,b))
        bounds = updated
        previous = next_shift
    return previous,bounds


def reconstruct(descriptions, values):
    exponent,bounds = descriptions
    result = [(lo<<exponent,hi<<exponent) for lo,hi in bounds]
    for sign,(lo,hi) in zip((1,-1),result,strict=True):
        assert lo <= sum(max(0,sign*x) for x in values) <= hi
    return result


def interval(low, high, bounds):
    (pos_lo,pos_hi),(neg_lo,neg_hi) = bounds
    lower = low*(pos_lo if low>=0 else pos_hi) - high*(neg_hi if high>=0 else neg_lo)
    upper = high*(pos_hi if high>=0 else pos_lo) - low*(neg_lo if low>=0 else neg_hi)
    return lower,upper


def coordinate_ranges(packets, source):
    lows,highs = [],[]
    for (_,kernel,gain),pixel in zip(packets,PIXELS,strict=True):
        lower,upper = [],[]
        for row in kernel:
            a,b = interval(min(row),max(row),source[pixel])
            for s in gain:
                lo, hi = sorted((2*s*a,2*s*b))
                lower.append(lo)
                upper.append(hi)
        lows.append(lower)
        highs.append(upper)
    return list(zip(map(sum,zip(*lows,strict=True)),map(sum,zip(*highs,strict=True)),strict=True))


def record_bits(policy, bits, lanes, header):
    if policy == "fixed":
        return header + 2*(bits+1)
    lane_bits = (lanes-1).bit_length()
    return header + 2*(bits+lane_bits+lanes.bit_length())


def times(model, bits, pixels, beats, deferral):
    reduce_start, last = -model["reducer_interval"], 0
    completion = []
    for pixel in range(pixels):
        for beat in range(beats):
            arrival = pixel*beats+beat+1
            reduce_start = max(arrival,reduce_start+model["reducer_interval"])
        delivered = reduce_start+model["reducer_latency"]
        last = max(last,delivered)+ceil_div(bits,model["metadata_bits_per_tick"])
        completion.append(last)
    readiness = []
    for site in range(4):
        readiness.append(max(completion[p] for p in PIXELS[9*site:9*(site+1)]))
    clocks = [0]*model["certifier_lanes"]
    for stamp in sorted(readiness):
        lane = min(range(len(clocks)),key=clocks.__getitem__)
        clocks[lane] = max(clocks[lane],stamp)+model["certifier_ticks"]
    return max(clocks), pixels*beats+deferral


def dispatch(baseline, count, timing, cfg):
    bound, ready = timing
    base = ready+cfg["matrix_latency"]+(baseline-1)*cfg["matrix_gap"]
    finish = max(bound,ready)+cfg["control_ticks"]
    remaining = baseline-count
    if remaining:
        finish += cfg["matrix_latency"]+(remaining-1)*cfg["matrix_gap"]
    return [base, finish if bound<=ready and count else base, finish]


def replay(pairs, outputs, family, reference, cfg):
    channels = len(pairs)//8
    kernels = weights(channels,outputs,family)
    operands = {mode:list(blocks(pairs,kernels,outputs,mode)) for mode in ("im2col","winograd")}
    physical = {pixel:x for (x,_,_),pixel in zip(operands["im2col"],PIXELS,strict=True)}
    assert sorted(physical)==list(range(16))
    raw_grid = min((low_bit(value) for x in physical.values() for value in x if value),default=0)
    maximum = max(abs(value) for x in physical.values() for value in x)
    powers = max(sum(map(abs,row)) for row in BT)**2
    accum = {}
    for mode, packets in operands.items():
        factor = powers if mode=="winograd" else 1
        static = coefficient_bounds(packets,raw_grid,maximum*factor)
        values = [[2*s*dot(x,w) for w in kernel for s in gain] for x,kernel,gain in packets]
        assert list(map(sum,zip(*values,strict=True)))==reference
        accum[mode] = static,values
    observations = []
    beat = cfg["beat_words"]
    for policy,bits in product(("fixed","streamed"),cfg["mantissas"]):
        metadata = {}
        for pixel,x in physical.items():
            item = fixed_metadata(x,bits) if policy=="fixed" else streamed_metadata(x,bits,beat)
            assert item[0].bit_length()<=cfg["header_bits"]
            metadata[pixel] = item
        raw = {pixel:reconstruct(item,physical[pixel]) for pixel,item in metadata.items()}
        ranges = coordinate_ranges(operands["im2col"],raw)
        length = record_bits(policy,bits,channels,cfg["header_bits"])
        views = []
        for mode,(region,bias),join in product(operands,biases(reference).items(),JOINS):
            packets = operands[mode]
            (norms,grid), values = accum[mode]
            _,representable = rounding_profile(norms,grid,bias)
            known = [None]*len(reference)
            lower,upper = tuple(zip(*ranges,strict=True))
            remember(known,[a+b for a,b in zip(lower,bias,strict=True)],
                     [a+b for a,b in zip(upper,bias,strict=True)])
            sign = 1 if join=="sum" else -1
            z = [a+b for a,b in zip(reference,bias,strict=True)]
            expected = display(z,[None]*len(z),sign)
            expected_rounded = display(z,[None]*len(z),sign,rounded=True)
            cuts = {}
            for cut in ("fused","per_coordinate"):
                allowed = representable if cut=="per_coordinate" else [True]*len(z)
                skip = [i for i,(_,_,gain) in enumerate(packets) if can_omit(gain,known,sign,allowed)]
                keep = [value for i,value in enumerate(values) if i not in skip]
                partial = [b+sum(row) for b,row in zip(bias,zip(*keep,strict=True),strict=True)] if keep else bias
                assert display(partial,known,sign)==expected
                if cut=="per_coordinate":
                    assert display(partial,known,sign,rounded=True)==expected_rounded
                cuts[cut] = skip
            latency = []
            for model in cfg["timing_models"]:
                deferral = cfg["prepare_ticks"] if mode=="winograd" else 0
                ready = times(model,length,len(physical),channels//beat,deferral)
                outputs_model = {cut:dispatch(len(packets),len(skip),ready,cfg) for cut,skip in cuts.items()}
                latency.append(dict(model=model["name"],ready=ready,full=outputs_model))
            views.append(dict(mode=mode, region=region, join=join, sealed=known,
                              omissions=cuts, dispatch=latency))
        observations.append(dict(policy=policy,bits=bits,record_bits=length,
                                 encoded=metadata,views=views))
    return observations


def attention_replay(cfg):
    with ZipFile(ATTENTION) as archive:
        cases = json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]
    timing = json.loads(ATTENTION_TIMING.read_bytes())
    captures = {tuple(head):(raw_p,raw_v,ep,ev) for head,raw_p,raw_v,ep,ev in heads(
        json.loads(CAPTURE.read_bytes())) if head[0]==512}
    encoded,panel_stats = {},{}
    for head,(p0,v0,ep,ev) in captures.items():
        p,v = matched(p0,v0,ep,ev)
        requests = {(start,min(start+256,len(v)),"direct") for start in range(0,len(v),128)}
        panel_stats[head] = {packet:list(zip(map(min,zip(*v[packet[0]:packet[1]],strict=True)),
                                            map(max,zip(*v[packet[0]:packet[1]],strict=True)),strict=True))
                             for packet in requests}
        encoded[head] = [{packet:[q-x for q,x in zip(e4_encode(row[packet[0]:packet[1]]),
                                                     row[packet[0]:packet[1]],strict=True)]
                          for packet in requests} for row in p]
    output = []
    for case in cases:
        head = tuple(case["head"])
        rows = [encoded[head][row] for row in case["pair"]]
        policies = {}
        for bits in [None,*cfg["mantissas"]]:
            estimates = []
            for row in rows:
                profiles={}
                for packet,error in row.items():
                    if bits is None:
                        totals=[sum(max(0,s*x) for x in error) for s in (1,-1)]
                        bounds=[(x,x) for x in totals]
                    else:
                        code=streamed_metadata(error,bits,cfg["beat_words"])
                        assert code[0].bit_length()<=cfg["header_bits"]
                        bounds=reconstruct(code,error)
                    profiles[packet]=[interval(a,b,bounds) for a,b in panel_stats[head][packet]]
                estimates.append(profiles)
            accepted = []
            for path,_ in case["paths"]:
                route = [tuple(packet) for packet in path if packet[2]=="direct"]
                risks = []
                for row in estimates:
                    total = [tuple(map(sum,zip(*coordinate,strict=True)))
                             for coordinate in zip(*(row[p] for p in route),strict=True)]
                    risks.append(max((max(-lo,hi) for lo,hi in total),default=0))
                if all(error<=cap for error,cap in zip(risks,case["limits"],strict=True)):
                    accepted.append(path)
            best=min(accepted,key=lambda row:(len(row),row))
            time=common_schedule(len(best),case["ticks"],timing)
            policies["exact" if bits is None else str(bits)] = dict(
                candidates=len(accepted),path=best,time=time,win=time<case["baselines"][0])
        output.append(dict(head=head,k=case["k"],ticks=case["ticks"],policies=policies))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    target=parser.parse_args().output
    cfg=json.loads(DATA.read_bytes())
    _, source, prior, captures = inputs()
    result=[]
    for row in prior:
        if row["path"]!="im2col" or row["bits"]!=8:
            continue
        key=tuple(row["key"])
        records=replay(captures[key],source["active_outputs"],row["family"],row["reference"],cfg)
        result.append(dict(key=key,family=row["family"],observations=records))
    result=dict(cases=result,attention=attention_replay(cfg))
    target.mkdir(exist_ok=False,parents=True)
    (target/"summary.json.gz").write_bytes(gzip.compress(json.dumps(result,sort_keys=True).encode(),mtime=0))
    print(json.dumps({"cases":len(result["cases"]),"attention":len(result["attention"])},sort_keys=True),flush=True)


if __name__=="__main__":
    main()
