"""Independently verify code-cell bounds and the coordinate refinement search."""

import argparse
import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

from sana_cell_refinement import DIGEST, load_cases, load_protocol
from sana_preparation_cut import W, inputs, lineages, load_protocol as load_parent, operators, spatial_kernel


def response(row, x):
    return sum(a*b for a,b in zip(row,x,strict=True))


def cells_by_position(slots, values, steps, menu):
    signed = sorted({sign*v for v in menu for sign in (-1,1)})
    images = [[] for _ in range(16)]
    for i,slot in enumerate(slots):
        reconstruction = [steps[i]*v for v in signed]
        k = reconstruction.index(values[i])
        lower = (values[i]+reconstruction[max(k-1,0)])/2
        upper = (values[i]+reconstruction[min(k+1,len(signed)-1)])/2
        images[slot].append((steps[i],i,lower,upper))
    before,after,header,groups = [],[],[],[]
    for copies in images:
        best = min(copies)
        lo,hi = max(item[2] for item in copies), min(item[3] for item in copies)
        assert lo <= hi
        before.append((best[2],best[3]))
        after.append((lo,hi))
        header.append(best[0])
        groups.append([len(copies),len({item[0] for item in copies}),str((hi-lo)/(best[3]-best[2]))])
    return before,after,header,groups


def output_ranges(matrix, intervals):
    center = [(l+u)/2 for l,u in intervals]
    radii = [(u-l)/2 for l,u in intervals]
    ranges = []
    for row in matrix:
        value = response(row,center)
        radius = response(list(map(abs,row)),radii)
        ranges.append((value-radius,value+radius))
    return ranges


def best_by_size(matrix):
    sums = [sum(row) for row in matrix]
    rows = tuple(zip(*matrix,strict=True))
    retained = [(0,0,0,0)]
    best = [(max(sums),0)]+[None]*16
    for mask in range(1, 1<<16):
        bit = mask & -mask
        a,b,c,d = rows[bit.bit_length()-1]
        p,q,r,s = retained[mask-bit]
        values = (a+p,b+q,c+r,d+s)
        retained.append(values)
        objective = (max(sums[0]-values[0],sums[1]-values[1],sums[2]-values[2],sums[3]-values[3]),mask)
        k = mask.bit_count()
        if best[k] is None or objective < best[k]:
            best[k] = objective
    return best


def check_bounds(data, rows, y, kernel, values, cells, first, q0, ref, step, incl, repeats, unit, targets):
    ranges = output_ranges(rows,cells)
    assert [tuple(map(Q,r)) for r in data["ranges"]] == ranges
    if data["path"] == "window-local":
        raw = [response(kernel,values[9*k:9*k+9]) for k in range(4)]
    else:
        raw = [response(row,values) for row in rows]
    assert list(map(Q,data["raw"])) == raw
    shift = [r/step-v for r,v in zip(ref,q0,strict=True)]
    relu = [(max(0,l+b),max(0,u+b)) for (l,u),b in zip(ranges,shift,strict=True)]
    assert [tuple(map(Q,r)) for r in data["relu"]] == relu
    relu_raw = [max(0,b+v) for b,v in zip(shift,raw,strict=True)]
    edges = [max(abs(v-l),abs(v-u)) for (l,u),v in zip(ranges,raw,strict=True)]
    delta = [max(max(abs(values[j]-l),abs(values[j]-u)) for j,i in enumerate(incl) if i == k) for k,(l,u) in enumerate(cells)]
    outer = max(delta)*max(sum(map(abs,row)) for row in rows)
    quad = max(sum(max(delta[k] for k in range(16) if (k//8, (k%4)//2)==(a,b)) * sum(abs(row[k]) for k in range(16) if (k//8,(k%4)//2)==(a,b))
                   for a,b in product(range(2),repeat=2)) for row in rows)
    radii = [(u-l)/2 for l,u in ranges]
    bounds = {"linear-center":max(radii)**2, "single-copy-center":max((u-l)**2/4 for l,u in output_ranges(rows,first)),
              "linear-raw":max(edges)**2,"relu-center":max((u-l)**2/4 for l,u in relu),
              "relu-raw":max(max(abs(v-l),abs(v-u))**2 for (l,u),v in zip(relu,relu_raw,strict=True)),
              "raw-pool-one":outer**2,"raw-pool-four":quad**2,"linear-center-l2-safe":sum(r*r for r in radii)}
    assert {name:Q(v) for name,v in data["bounds2"].items()} == bounds
    assert data["passed"] == {name:[v <= Q(b)**2*unit for b in targets] for name,v in bounds.items()}
    assert outer >= quad >= max(edges) and data["copies"] == repeats


def check_curves(data, rows, cells, header, gap, unit, targets, full):
    contributions = [[abs(v)*(r-l)/2 for v,(l,r) in zip(row,cells,strict=True)] for row in rows]
    largest = [max(abs(v) for v in col) for col in zip(*rows,strict=True)]
    scores = {"weight-only":largest,"header-only":[w*s*gap for w,s in zip(largest,header,strict=True)],
              "late-width":[w*(u-l)/2 for w,(l,u) in zip(largest,cells,strict=True)]}
    optimum = data["curves"]["late-optimum"]
    masks = optimum["masks"]
    radii = list(map(Q,optimum["radius"]))
    assert len(masks)==len(radii)==17
    for count,(mask,radius) in enumerate(zip(masks,radii,strict=True)):
        assert 0 <= mask < 1<<16 and mask.bit_count()==count
        assert max(sum(v for i,v in enumerate(row) if not (mask>>i)&1) for row in contributions) == radius
    assert all(a>=b for a,b in zip(radii[:-1],radii[1:],strict=True))
    if full:
        scale = max(v.denominator for row in contributions for v in row)
        integral = [[int(v*scale) for v in row] for row in contributions]
        assert [(Q(radius,scale),mask) for radius,mask in best_by_size(integral)] == list(zip(radii,masks,strict=True))
    for name,value in scores.items():
        info = data["curves"][name]
        order = sorted(range(16),key=lambda i:(-value[i],i))
        assert info["order"] == order
        r = [max(sum(row[i] for i in order[k:]) for row in contributions) for k in range(17)]
        assert r == list(map(Q,info["radius"])) and all(a>=b for a,b in zip(r,radii,strict=True))
    for info in data["curves"].values():
        squared = [Q(v)**2 for v in info["radius"]]
        assert info["needs"] == [next(i for i,v in enumerate(squared) if v <= Q(t)**2*unit) for t in targets]


def verify_path(data, previous, configuration, source, kernel, weights_four, ref, step, spec, full=False):
    y,tiles,decoder = operators(kernel,weights_four)
    path = data["path"]
    assert path == previous["path"] and Q(data["unit"]) == Q(previous["budget_unit"])
    rows = decoder if path == "winograd-post" else y
    basis = [response(row,source) for row in W] if path == "winograd-post" else source
    slots = [j for tile in tiles for j in tile] if path == "window-local" else list(range(16))
    values,steps = list(map(Q,previous["observed"])),list(map(Q,previous["scale"]))
    first,cells,header,repeats = cells_by_position(slots,values,steps,list(map(Q,configuration["positive_levels"])))
    assert all(l<=v<=u for (l,u),v in zip(cells,basis,strict=True))
    assert [tuple(map(Q,r)) for r in data["cells"]] == cells
    q0 = [response(row,source) for row in y]
    unit = Q(data["unit"])
    check_bounds(data,rows,y,kernel,values,cells,first,q0,ref,step,slots,repeats,unit,spec["targets"])
    check_curves(data,rows,cells,header,Q(configuration["half_max_gap"]),unit,spec["targets"],full)


def rejected(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("corrupted record accepted")


def check_kinds(got, expected):
    assert [p["path"] for p in got] == [p["path"] for p in expected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    spec,parent = load_protocol(),load_parent()
    lineages(parent)
    original = load_cases(spec)
    cases = {}
    with (args.directory/"records.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            key = tuple(record[k] for k in ("operator","patch","slot","format"))
            assert key not in cases
            cases[key] = record["paths"]
    assert cases.keys() == original.keys()
    controls = True
    counts = Counter()
    optima = 0
    for item in parent["archives"]:
        n = item["operator"]
        channels,outputs,weights,steps,shape,archive,refshape,reference = inputs(item)
        for patch,slot,fmt in product(parent["patches"],parent["filters"],parent["formats"]):
            key = n,patch,slot,fmt
            control = parent["formats"][fmt]
            base = 36*(patch*shape[1]+channels[slot])
            source = [Q(archive[base+6*i+j]) for i,j in product(range(4),repeat=2)]
            kernel,u4 = spatial_kernel(weights,slot)
            base = 16*(patch*refshape[1]+outputs[slot])
            ref = [Q(reference[base+k]) for k in (0,1,4,5)]
            previous = original[key]["data"]
            check_kinds(cases[key],previous)
            if controls:
                rejected(lambda: check_kinds(cases[key][:-1],previous))
            full = patch == parent["patches"][0] and slot == parent["filters"][0]
            for current,prior in zip(cases[key],previous,strict=True):
                values = (prior,control,source,kernel,u4,ref,Q(steps[slot])*4,spec)
                verify_path(current,*values,full=full)
                optima += int(full)
                counts[fmt+"/"+current["path"]] += 1
                if controls:
                    rejected(lambda: verify_path(dict(current,cells=[["-1","-2"],*current["cells"][1:]]),*values))
                    rejected(lambda: verify_path(dict(current,relu=[["-1","-2"],*current["relu"][1:]]),*values))
                    damaged = dict(current["curves"]["late-optimum"],radius=["999999",*current["curves"]["late-optimum"]["radius"][1:]])
                    rejected(lambda: verify_path(dict(current,curves=dict(current["curves"],**{"late-optimum":damaged})),*values))
                    controls = False
    audit = {"status":"complete","protocol_sha256":DIGEST,"cases":len(cases),"paths":dict(counts),"independent_exhaustive_searches":optima,"controls":spec["controls"]}
    (args.directory/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
