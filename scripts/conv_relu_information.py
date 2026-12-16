"""Measure which branch preactivation information changes a timed decision."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from conv_budgeted_issues import weights
from conv_cohort_service import EMPTY
from conv_observed_scale_service import preload
from conv_result_release_granularity import step
from conv_shared_join import box_rows, cohort_inputs, group_ranges, overlap, row_blocks, spatial_branches, spatial_rows
from conv_vector_join import readout_reference, relu_range, signed


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-relu-information-20261216/protocol.json"
UNPRICED = ("box", "sign", "margin2", "margin3", "stable", "exact", "oracle")


def fixed_messages(value, coarse, negative, positive):
    """Decode nested fixed-length messages that are independent of the chosen action."""
    lo,hi = coarse
    sign = (lo,min(hi,-1)) if value < 0 else (max(lo,0),hi)
    if value < 0:
        tail = sign[0],min(sign[1],negative)
        inner = max(sign[0],negative+1),sign[1]
        midpoint = (negative-1)//2
        outer = value <= negative
    else:
        tail = max(sign[0],positive),sign[1]
        inner = sign[0],min(sign[1],positive-1)
        midpoint = (positive-1)//2
        outer = value >= positive
    margin = tail if outer else inner
    detail = margin
    if not outer:
        if value <= midpoint:
            detail = margin[0],min(margin[1],midpoint)
        else:
            detail = max(margin[0],midpoint+1),margin[1]
    assert sign[0] <= margin[0] <= detail[0] <= value <= detail[1] <= margin[1] <= sign[1]
    return sign,margin,detail


def refine(base, reference, error):
    return overlap(base,relu_range(reference,error))


def stability(base, x, bounds):
    a,b = bounds
    if x >= max(0,-a):
        return overlap(base,bounds)
    if x <= min(0,-b):
        return overlap(base,(0,0))
    return base


def options(menu, capture, original, traces, filters, kernels, config):
    lanes = config["range_lanes"]
    ranges = group_ranges(kernels,lanes)
    coarse, branches = spatial_branches(menu,capture,original,traces,filters,kernels,ranges,lanes)
    raw = row_blocks(capture,filters,len(kernels),"im2col")
    source = spatial_rows("im2col",raw,range(36),36)
    tighter = [box_rows(source,group_ranges(kernels,g),g) for g in config["source_lanes"]]
    errors = [box_rows(action.rows,ranges,lanes) for action in branches]
    messages = [fixed_messages(z,b,min(0,-max(hi for _,hi in choices)),max(0,-min(lo for lo,_ in choices)))
                for z,b,choices in zip(original["reference"],coarse,zip(*errors,strict=True),strict=True)]
    data = []
    for action,error in zip(branches,errors,strict=True):
        records = []
        for j,(base,d,z) in enumerate(zip(action.enclosed,error,original["reference"],strict=True)):
            bits = [refine(base,hull,d) for hull in messages[j]]
            known = stability(base,z,d)
            assert all(lo <= action.exact[j] <= hi for lo,hi in (*bits,known,action.informed[j]))
            sources = [refine(base,overlap(coarse[j],view[j]),d) for view in tighter]
            assert all(lo <= action.exact[j] <= hi for lo,hi in sources)
            records.append((base,*bits,known,action.informed[j],(action.exact[j],)*2,*sources))
        data.append(tuple(records))
    return coarse,data


def price_choices(config):
    choices = [(name,0) for name in UNPRICED]
    choices += [(f"G{lanes}",slots) for lanes in config["source_lanes"] for slots in config["serial_slots"]]
    return choices


def join_pair(a,b,sa,sb):
    return tuple(tuple((x[0]+y[0],x[1]+y[1])
                       for x,y in zip((signed(box,sa) for box in row_a),
                                      (signed(box,sb) for box in row_b),strict=True))
                 for row_a,row_b in zip(a,b,strict=True))


def terminal_scores(a,b,ref,exact):
    bound = [0]*len(a[0])
    oracle = UNPRICED.index("oracle")
    for left,right,hull,point in zip(a,b,ref,exact,strict=True):
        for k,((lo,hi),(a0,b0)) in enumerate(zip(left,right,strict=True)):
            dest = (point,point) if k == oracle else hull
            sa,sb = relu_range(dest,(lo+a0,hi+b0))
            bound[k] = max(bound[k],-sa,sb)
    return bound


def charged_timing(menu, sequence, limits, rate, slots):
    state = EMPTY
    for row,j in zip(menu,sequence,strict=True):
        before,raw = preload(state,limits,rate,0,slots)
        after,_ = step(before,row[j]["plan"],limits,rate)
        state = (raw,*after[1:])
    return state[6]


def solve(menu, prepared, refs, rates, limits, config):
    names = (*UNPRICED,*(f"G{g}" for g in config["source_lanes"]))
    policies = price_choices(config)
    best = [{name:{key:None for key in policies} for name in refs} for _ in rates]
    counts = {name:dict.fromkeys(names,0) for name in refs}
    for sequence in product(*(range(len(row)) for row in menu)):
        admitted = []
        for name,(left,right) in prepared.items():
            ref,value,scale = refs[name]
            scores = terminal_scores(left[sequence[:2]],right[sequence[2:]],ref,value)
            for observer,bound in zip(names,scores,strict=True):
                if bound*config["denominator"] <= scale:
                    counts[name][observer] += 1
                    admitted.append((name,observer))
        if not admitted:
            continue
        prices = {p for _,mode in admitted for candidate,p in policies if candidate == mode}
        for rate,record in zip(rates,best,strict=True):
            ends = {p:charged_timing(menu,sequence,limits,rate,p) for p in prices}
            for name,mode in admitted:
                for candidate,price in policies:
                    if candidate == mode:
                        old = record[name][mode,price]
                        if old is None or ends[price] < old["last"]:
                            record[name][mode,price] = dict(last=ends[price],selection=sequence)
    for record in best:
        for name,row in record.items():
            record[name] = {f"{mode}/{slots}":value for (mode,slots),value in row.items()}
    return counts,best


def input_records(spec):
    verified = archive_json(checked(spec,"shared_evidence"),"summary.json.gz")
    assert verified["protocol_sha256"] == sha256(checked(spec,"shared_protocol").read_bytes()).hexdigest()
    for data,prior in zip(cohort_inputs(spec),verified["cohorts"],strict=True):
        assert data[2]["keys"] == prior["keys"] and data[2]["family"] == prior["family"]
        yield data,prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    config = json.loads(protocol)
    results = []
    for data,old in input_records(config):
        parent,numeric,cohort,vector,traces,captures,exact = data
        channels,outputs = numeric["channels_per_band"],numeric["active_outputs"]
        filters = weights(channels,outputs,cohort["family"])
        kernels = tuple(tuple(filters[o*channels+c][tap] for tap in range(9) for c in range(channels))
                        for o in range(outputs))
        menu = cohort["menu"]
        hulls,records = zip(*(options(m,c,x,t,filters,kernels,config)
                              for m,c,x,t in zip(menu,captures,exact,traces,strict=True)),strict=True)
        tables = {}
        refs = {}
        for name,signs in config["readouts"].items():
            box,values = readout_reference(hulls,[x["reference"] for x in exact],signs)
            refs[name] = box,values,vector["scales"][name]["exact"]
            tables[name] = tuple({(u,v):join_pair(a,b,signs[i],signs[i+1])
                                  for u,a in enumerate(records[i]) for v,b in enumerate(records[i+1])}
                                 for i in (0,2))
        limits = parent["input_slots"],parent["result_budget_bytes"],config["layout"]
        counts,best = solve(menu,tables,refs,vector["rates"],limits,config)
        for name in config["readouts"]:
            assert counts[name]["box"] == old["counts"][name]["box"]
            assert counts[name]["exact"] == old["counts"][name]["hint"]
            assert counts[name]["oracle"] == old["counts"][name]["oracle"]
        results.append(dict(keys=cohort["keys"],family=cohort["family"],counts=counts,best=best))
    args.output.mkdir(exist_ok=False,parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),cohorts=results)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed information and charged service controls for",len(results),"cohorts",flush=True)


if __name__ == "__main__":
    main()
