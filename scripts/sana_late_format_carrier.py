"""Evaluate exact mixed-format carriers and receiving tolerances on frozen SANA cuts."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from fractions import Fraction as Q
import hashlib
from itertools import product
import json
from pathlib import Path

from sana_cell_refinement import load_cases
from sana_preparation_cut import ROOT, inputs, lineages, load_protocol as load_parent, norm2, operators, spatial_kernel


PROTOCOL = ROOT / "data/sana-late-format-carrier-20261216/protocol.json"
DIGEST = "dd2138ca5205c66daaa10391e3b02015c5b585502e182f64ed8c080f13add8f8"


def load_protocol():
    data = PROTOCOL.read_bytes()
    assert hashlib.sha256(data).hexdigest() == DIGEST
    return json.loads(data)


def positive_bf16():
    for word in range(0x7f80):
        fraction, exponent = word & 127, word >> 7
        value = Q(fraction + 128*bool(exponent))*Q(2)**((exponent or 1)-134)
        if value > 6:
            break
        yield value


def grid(levels, exponent):
    values = tuple(Q(t)*2**exponent for t in levels)
    return values,tuple((a+b)/2 for a,b in zip(values[:-1],values[1:],strict=True))


def query(t, menu):
    values,threshold = menu
    k = bisect_left(threshold,abs(t))
    if k < len(threshold) and abs(t) == threshold[k] and k%2:
        k += 1
    return values[k] if t >= 0 else -values[k]


def signatures(values, menus):
    e = [grid(menus["e2m1"],p) for p in menus["e2m1_exponents"]]
    coarse = [grid(menus["int4"],p) for p in menus["int4_exact_exponents"]]
    late = grid(menus["int4"],menus["int4_late_exponent"])
    partition = defaultdict(set)
    all_e = set()
    for t in values:
        nominal = tuple(query(t,m) for m in e)
        all_e.add(nominal)
        key = nominal+tuple(query(t,m) for m in coarse)
        partition[key].add(query(t,late))
    return all_e,partition


def scalar_table(spec):
    menu = spec["menus"]
    positives = list(positive_bf16())
    finite = [-x for x in positives[1:]][::-1]+positives
    e,base = signatures(finite,menu)
    thresholds = {Q(-6),Q(6)}
    for key,exponents in (("e2m1",menu["e2m1_exponents"]),("int4",[menu["int4_late_exponent"],*menu["int4_exact_exponents"]])):
        for p in exponents:
            for v in grid(menu[key],p)[1]:
                if v <= 6:
                    thresholds.update({v,-v})
    cuts = sorted(thresholds)
    samples = cuts + [(a+b)/2 for a,b in zip(cuts[:-1],cuts[1:],strict=True)]
    assert signatures(samples,menu) == (e,base)
    nontrivial = sorted(sorted(v) for v in base.values() if len(v)>1)
    prediction = spec["predictions"]
    assert len(e) == prediction["exact_e2m1_signatures"]
    assert len(base) == prediction["exact_e2m1_and_coarser_int4_signatures"]
    assert sum(map(len,base.values())) == prediction["all_exact_signatures"]
    assert nontrivial == prediction["extra_adjacent_pairs"]
    return {"bf16_values":len(finite),"continuous_samples":len(samples),"e2m1":len(e),"exact_base":len(base),
            "total_mixed":sum(map(len,base.values())),"pairs":[list(map(int,p)) for p in nontrivial],
            "classes":[[list(map(str,k)),list(map(str,sorted(v)))] for k,v in sorted(base.items())]}


def scalar_site(column, scale, fixed, pairs, thresholds):
    influence = [scale*w for w in column]
    linear = max(map(abs,influence))
    relu = []
    for lo,hi in pairs:
        changes = [max(0,b+hi*v)-max(0,b+lo*v) for b,v in zip(fixed,influence,strict=True)]
        relu.append(max(map(abs,changes)))
    linear_states = [29 + 4*(linear**2>limit) for limit in thresholds]
    relu_states = [29 + sum(r**2>limit for r in relu) for limit in thresholds]
    return {"linear_jump":str(linear),"relu_jumps":list(map(str,relu)),"linear_states":linear_states,"relu_states":relu_states}


def update(mass, disagreement):
    return max(a+abs(d) for a,d in zip(mass,disagreement,strict=True))/2


def prefix_design(columns):
    order = sorted(range(len(columns)),key=lambda i:(max(map(abs,columns[i])),i))
    mass,disagreement = [Q(0)]*4,[Q(0)]*4
    signs,bounds = [],[Q(0)]
    for i in order:
        col = columns[i]
        mass = [a+abs(v) for a,v in zip(mass,col,strict=True)]
        choice,s = min((update(mass,[t+s*v for t,v in zip(disagreement,col,strict=True)]),s) for s in (-1,1))
        disagreement = [t+s*v for t,v in zip(disagreement,col,strict=True)]
        signs.append(s)
        bounds.append(choice)
    return order,signs,bounds


def optimum(columns):
    unit = max(v.denominator for col in columns for v in col)
    rows = [[int(v*unit) for v in col] for col in columns]
    assert all(value.denominator == 1 for col in columns for value in (v*unit for v in col))
    mass = [sum(map(abs,col)) for col in zip(*rows,strict=True)]
    score = [-sum(col) for col in zip(*rows,strict=True)]
    best = (max(a+abs(d) for a,d in zip(mass,score,strict=True)),0)
    for i in range(1,1<<(len(rows)-1)):
        j = i & -i
        mask = i ^ (i>>1)
        multiplier = 2 if mask & j else -2
        a,b,c,d = rows[j.bit_length()-1]
        score[0] += multiplier*a
        score[1] += multiplier*b
        score[2] += multiplier*c
        score[3] += multiplier*d
        key = (max(mass[0]+abs(score[0]),mass[1]+abs(score[1]),mass[2]+abs(score[2]),mass[3]+abs(score[3])),mask)
        if key < best:
            best = key
    return Q(best[0],2*unit),best[1]


def block_design(columns, thresholds):
    order,signs,bounds = prefix_design(columns)
    exact,mask = optimum(columns)
    upper_mass = []
    for col in zip(*columns,strict=True):
        totals = [Q(0)]
        for value in sorted(map(abs,col)):
            totals.append(totals[-1]+value)
        upper_mass.append(totals)
    lower = max(sum(map(abs,col))/2 for col in zip(*columns,strict=True))
    uniform = update([sum(map(abs,col)) for col in zip(*columns,strict=True)],[-sum(col) for col in zip(*columns,strict=True)])
    return {"all_lower":str(uniform),"exact":str(exact),"mask":mask,"floor":str(lower),"order":order,"signs":signs,
            "prefix_bounds":list(map(str,bounds)),"affordable":[max(i for i,v in enumerate(bounds) if v**2<=limit) for limit in thresholds],
            "cardinality_upper":[min(max(i for i,m in enumerate(col) if m*m<=4*limit) for col in upper_mass) for limit in thresholds]}


def read_sources(spec):
    from sana_cell_refinement import load_cases
    recorded = load_cases(spec)
    parent = load_parent()
    lineages(parent)
    for item in parent["archives"]:
        operator = item["operator"]
        channels,outputs,weights,steps,shape,archive,refshape,reference = inputs(item)
        for patch,slot in product(parent["patches"],parent["filters"]):
            case = recorded[operator,patch,slot,"e2m1"]
            prior = next(row for row in case["data"] if row["path"]=="shared-source")
            kernel,u4 = spatial_kernel(weights,slot)
            y,_,_ = operators(kernel,u4)
            base = (patch*shape[1]+channels[slot])*36
            source = [Q(archive[base+6*i+j]) for i,j in product(range(4),repeat=2)]
            base = 16*(patch*refshape[1]+outputs[slot])
            step = 4*Q(steps[slot])
            ref = [Q(reference[base+k])/step for k in (0,1,4,5)]
            norm = norm2(source)*norm2(kernel)
            assert norm == Q(prior["budget_unit"])
            yield (operator,patch,slot),y,source,ref,list(map(Q,prior["scale"])),norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    spec = load_protocol()
    args.output.mkdir(parents=True,exist_ok=True)
    scalar = scalar_table(spec)
    (args.output/"scalar.json").write_text(json.dumps(scalar,separators=(",",":"))+"\n")
    with (args.output/"sites.jsonl").open("w") as stream:
        for (op,patch,slot),y,source,ref,scale,norm in read_sources(spec):
            thresholds = [Q(t)**2*norm for t in spec["tolerances"]]
            columns = list(zip(*y,strict=True))
            sites = []
            for col,x,s in zip(columns,source,scale,strict=True):
                assert abs(x) <= 6*s
                fixed = [v-w*x for v,w in zip(ref,col,strict=True)]
                sites.append(scalar_site(col,s,fixed,scalar["pairs"],thresholds))
            block = block_design([[s*w for w in col] for col,s in zip(columns,scale,strict=True)],thresholds)
            stream.write(json.dumps({"operator":op,"patch":patch,"slot":slot,"norm":str(norm),"sites":sites,"block":block},separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
