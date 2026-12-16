"""Preserve shared filter coefficients across certified active convolution branches."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from conv_budgeted_issues import blocks, round_group, weights
from conv_shared_spatial_residual import P, SITES
from conv_vector_join import action_envelopes, readout_reference, relu_range, signed, sources, timings


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-shared-join-20261216/protocol.json"
METHODS = ("baseline", "box", "shared", "hint", "shared_hint", "oracle")
PAIRS = ((0, 1), (2, 3))


@dataclass(frozen=True)
class Branch:
    rows: tuple
    baseline: tuple
    enclosed: tuple
    informed: tuple
    active: tuple
    active_hint: tuple
    exact: tuple


def row_blocks(capture, kernels, outputs, path):
    return [row for row, _, _ in blocks(capture,kernels,outputs,path)]


def spatial_rows(path, residuals, order, count):
    selected = set(order[:count])
    zero = (0,)*len(residuals[0])
    active = [values if k in selected else zero for k,values in enumerate(residuals)]
    if path == "im2col":
        return tuple(tuple(4*x for values in active[9*site:9*site+9] for x in values)
                     for site in range(4))

    def reconstruct(y, x):
        terms = [(P[y][a]*P[x][b],active[4*a+b])
                 for a,b in product(range(4),repeat=2) if P[y][a] and P[x][b]]
        return tuple(sum(gain*v for (gain,_),v in zip(terms,lane,strict=True))
                     for lane in zip(*(values for _,values in terms),strict=True))

    image = [reconstruct(y,x) for y,x in product(range(4),repeat=2)]
    return tuple(tuple(word for pixel in site for word in image[pixel]) for site in SITES)


def group_ranges(kernels, lanes):
    return tuple(tuple((min(row[i:i+lanes]),max(row[i:i+lanes]))
                       for i in range(0,len(row),lanes)) for row in kernels)


def box_rows(rows, ranges, lanes):
    result = [[] for _ in ranges]
    for values in rows:
        masses = [(sum(row),sum(map(abs,row)))
                  for i in range(0,len(values),lanes) for row in (values[i:i+lanes],)]
        for dest, bounds in zip(result,ranges,strict=True):
            lower = upper = 0
            for (sx,ax),(a,b) in zip(masses,bounds,strict=True):
                middle = (a+b)*sx
                radius = (b-a)*ax
                lower += middle-radius
                upper += middle+radius
            dest.append((lower,upper))
    return tuple(item for row in result for item in row)


def overlap(a,b):
    box = max(a[0],b[0]),min(a[1],b[1])
    assert box[0] <= box[1]
    return box


def add(a,b):
    return a[0]+b[0],a[1]+b[1]


def flags(x, changed):
    return x[0] >= 0 and changed[0] >= 0, x[1] <= 0 and changed[1] <= 0


def spatial_branches(menu, capture, original, traces, filters, kernels, ranges, lanes):
    outputs = len(kernels)
    direct = row_blocks(capture,filters,outputs,"im2col")
    source = spatial_rows("im2col",direct,range(36),36)
    reference = box_rows(source,ranges,lanes)
    assert all(lo <= x <= hi for (lo,hi),x in zip(reference,original["reference"],strict=True))
    parents = action_envelopes(menu, original, reference, traces)
    packets = {mode: [round_group(row,8)[1] for row in row_blocks(capture,filters,outputs,mode)]
               for mode in traces}
    branches = []
    for option, (_, baseline, actual) in zip(menu,parents,strict=True):
        trace = traces[option["path"]]
        residuals = spatial_rows(option["path"],packets[option["path"]],trace["order"],option["prefix"])
        residual_box = box_rows(residuals,ranges,lanes)
        changed = box_rows(tuple(tuple(a+b for a,b in zip(u,v,strict=True))
                                 for u,v in zip(source,residuals,strict=True)),ranges,lanes)
        enclosed,informed,active,active_hint = [],[],[],[]
        for z,pre,err,new,old,exact in zip(original["reference"],reference,residual_box,changed,
                                          baseline,actual,strict=True):
            on,off = flags(pre,new)
            known_on,known_off = flags((z,z),add((z,z),err))
            on2,off2 = on or known_on,off or known_off
            branch = overlap(old, err if on else ((0,0) if off else relu_range(pre,err)))
            hint = overlap(branch, err if on2 else ((0,0) if off2 else relu_range((z,z),err)))
            assert hint[0] <= exact <= hint[1]
            enclosed.append(branch)
            informed.append(hint)
            active.append(on and not off)
            active_hint.append((on or known_on) and not off2)
        branches.append(Branch(residuals,tuple(baseline),tuple(enclosed),tuple(informed),
                               tuple(active),tuple(active_hint),tuple(actual)))
    return reference,branches


def pair_bounds(left,right,signs,ranges,lanes):
    s,t = signs
    common = box_rows(tuple(tuple(s*a+t*b for a,b in zip(x,y,strict=True))
                            for x,y in zip(left.rows,right.rows,strict=True)),ranges,lanes)
    rows = []
    for j,hull in enumerate(common):
        old = add(signed(left.baseline[j],s),signed(right.baseline[j],t))
        box = add(signed(left.enclosed[j],s),signed(right.enclosed[j],t))
        hint = add(signed(left.informed[j],s),signed(right.informed[j],t))
        shared = overlap(box,hull) if left.active[j] and right.active[j] else box
        informed = overlap(hint,shared)
        shared_hint = overlap(informed,hull) if left.active_hint[j] and right.active_hint[j] else informed
        actual = s*left.exact[j]+t*right.exact[j]
        assert shared_hint[0] <= actual <= shared_hint[1]
        rows.append((old,box,shared,hint,shared_hint,(actual,actual)))
    return tuple(rows)


def scores(left,right,reference,actual):
    worst = [0]*len(METHODS)
    for row_a,row_b,z,ref in zip(left,right,reference,actual,strict=True):
        for i,(a,b) in enumerate(zip(row_a,row_b,strict=True)):
            interval = (ref,ref) if i == len(METHODS)-1 else z
            lo,hi = relu_range(interval,add(a,b))
            worst[i] = max(worst[i],-lo,hi)
    return worst


def solve(menu, tables, references, rates, limits, denominator):
    recipes = tuple(tables)
    best = [{name:dict.fromkeys(METHODS) for name in recipes} for _ in rates]
    counts = {name:dict.fromkeys(METHODS,0) for name in recipes}
    choices = tuple(range(len(row)) for row in menu)
    for order in product(*choices):
        accepted = []
        for name,(left,right) in tables.items():
            ref,exact,scale = references[name]
            values = scores(left[order[:2]],right[order[2:]],ref,exact)
            for method,bound in zip(METHODS,values,strict=True):
                if bound*denominator <= scale:
                    accepted.append((name,method))
                    counts[name][method] += 1
        if accepted:
            for rate,record in zip(rates,best,strict=True):
                end = timings(menu,order,limits,rate)
                for name,method in accepted:
                    former = record[name][method]
                    if former is None or end < former["last"]:
                        record[name][method] = dict(last=end,selection=order)
    return counts,best


def cohort_inputs(spec):
    parent, content, numeric, raw, original, traces = sources(spec)
    old = archive_json(checked(spec,"vector_evidence"),"summary.json.gz")
    assert old["protocol_sha256"] == sha256(checked(spec,"vector_protocol").read_bytes()).hexdigest()
    for cohort, comparison in zip(content["cohorts"],old["cohorts"],strict=True):
        keys = [tuple(row) for row in cohort["keys"]]
        family = cohort["family"]
        assert cohort["keys"] == comparison["keys"] and family == comparison["family"]
        saved = [{path:traces[key,family,path] for path in ("im2col","winograd")} for key in keys]
        captures = [raw[key] for key in keys]
        exact = [original[key,family] for key in keys]
        yield parent,numeric,cohort,comparison,saved,captures,exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    results = []
    for parent,numeric,cohort,previous,traces,captures,exact in cohort_inputs(spec):
        channels,outputs = numeric["channels_per_band"],numeric["active_outputs"]
        filters = weights(channels,outputs,cohort["family"])
        kernels = tuple(tuple(filters[o*channels+c][tap] for tap in range(9) for c in range(channels))
                        for o in range(outputs))
        lanes = spec["range_lanes"]
        ranges = group_ranges(kernels,lanes)
        menu = cohort["menu"]
        prepared = [spatial_branches(m,c,x,t,filters,kernels,ranges,lanes)
                    for m,c,x,t in zip(menu,captures,exact,traces,strict=True)]
        hulls,options = zip(*prepared,strict=True)
        tables = {}
        references = {}
        for name,signs in spec["readouts"].items():
            pre,value = readout_reference(hulls,[x["reference"] for x in exact],signs)
            scale = previous["scales"][name]["exact"]
            assert scale == max(1<<153,max(value))
            references[name] = pre,value,scale
            tables[name] = tuple({(u,v):pair_bounds(options[i][u],options[j][v],(signs[i],signs[j]),ranges,lanes)
                                  for u,v in product(range(len(options[i])),range(len(options[j])))}
                                 for i,j in PAIRS)
        limits = parent["input_slots"],parent["result_budget_bytes"],spec["layout"]
        rates = previous["rates"]
        counts,best = solve(menu,tables,references,rates,limits,spec["denominator"])
        results.append(dict(keys=cohort["keys"],family=cohort["family"],counts=counts,best=best,
                            active={name:sum(sum(getattr(branch,name)) for tile in options for branch in tile)
                                    for name in ("active","active_hint")}))
    args.output.mkdir(exist_ok=False,parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),cohorts=results)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed shared-weight bounds over",len(results),"cohorts",flush=True)


if __name__ == "__main__":
    main()
