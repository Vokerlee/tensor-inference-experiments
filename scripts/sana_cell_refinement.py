"""Bound receiving errors from decoded cells and evaluate exact coordinate repair."""

import argparse
import hashlib
import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import zipfile

from sana_preparation_cut import GROUPS, ROOT, W, dot, inputs, lineages, load_protocol as load_parent, mv, norm2, operators, spatial_kernel, tile_units


PROTOCOL = ROOT / "data/sana-cell-refinement-20261216/protocol.json"
DIGEST = "b6c80c7074226b426a634696006f11537cab5783470f4dba4983aa57625a9989"


def load_protocol():
    data = PROTOCOL.read_bytes()
    assert hashlib.sha256(data).hexdigest() == DIGEST
    return json.loads(data)


def load_cases(spec):
    path = ROOT / spec["parent_archive"]
    assert path.stat().st_size < 8*1024**2
    assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["parent_sha256"]
    with zipfile.ZipFile(path) as archive:
        assert archive.getinfo("cases.jsonl").file_size < 8*1024**2
        records = [json.loads(row) for row in archive.read("cases.jsonl").splitlines()]
    result = {(row["operator"],row["patch"],row["slot"],row["format"]):row for row in records}
    assert len(result) == len(records)
    return result


def code_cell(value, scale, menu):
    signed = [-v for v in reversed(menu[1:])] + list(menu)
    k = signed.index(value/scale)
    lower = (signed[k-1]+signed[k])/2 if k else signed[k]
    upper = (signed[k]+signed[k+1])/2 if k+1 < len(signed) else signed[k]
    return scale*lower,scale*upper


def collect_cells(slots, values, steps, menu, source):
    groups = [[] for _ in range(16)]
    for i,(slot,value,step) in enumerate(zip(slots,values,steps,strict=True)):
        cell = code_cell(value,step,menu)
        assert cell[0] <= source[slot] <= cell[1]
        groups[slot].append((step,i,cell))
    first, intersections, header, repeat, deviation = [],[],[],[],[]
    for group in groups:
        assert group
        step,_,finest = min(group)
        lower = max(item[2][0] for item in group)
        upper = min(item[2][1] for item in group)
        assert lower <= upper
        first.append(finest)
        intersections.append((lower,upper))
        header.append(step)
        repeat.append([len(group),len({item[0] for item in group}),str((upper-lower)/(finest[1]-finest[0]))])
        deviation.append(max(max(abs(lower-values[i]),abs(upper-values[i])) for _,i,_ in group))
    return first,intersections,header,repeat,deviation


def range_row(coefficients, cells):
    lower = sum(min(a*l,a*u) for a,(l,u) in zip(coefficients,cells,strict=True))
    upper = sum(max(a*l,a*u) for a,(l,u) in zip(coefficients,cells,strict=True))
    return lower,upper


def pool_gain(rows, deviations, groups):
    return [sum(sum(abs(row[i]) for i in g)*max(deviations[i] for i in g) for g in groups) for row in rows]


def integer_rows(rows, radius):
    matrix = [[abs(a)*r for a,r in zip(row,radius,strict=True)] for row in rows]
    divider = max(value.denominator for row in matrix for value in row)
    assert all(divider % value.denominator == 0 for row in matrix for value in row)
    return [[int(value*divider) for value in row] for row in matrix],divider


def exact_curve(rows):
    totals = [sum(row) for row in rows]
    best = [(max(totals),0)]+[None]*16
    columns = tuple(zip(*rows,strict=True))
    size = 0
    for order in range(1,1<<16):
        bit = order & -order
        mask = order ^ (order>>1)
        sign = -1 if mask & bit else 1
        size -= sign
        a,b,c,d = columns[bit.bit_length()-1]
        totals[0] += sign*a
        totals[1] += sign*b
        totals[2] += sign*c
        totals[3] += sign*d
        key = (max(totals),mask)
        if best[size] is None or key < best[size]:
            best[size] = key
    return best


def ordered_curve(rows, order):
    remaining = [sum(row) for row in rows]
    values = [max(remaining)]
    for i in order:
        remaining = [old-row[i] for old,row in zip(remaining,rows,strict=True)]
        values.append(max(remaining))
    return values


def minimum(radius, budgets2):
    return [next(i for i,value in enumerate(radius) if value**2 <= budget2) for budget2 in budgets2]


def refinement(rows, cells, header, half_gap, budgets):
    radius = [(u-l)/2 for l,u in cells]
    integer,divider = integer_rows(rows,radius)
    maximums = [max(abs(v) for v in col) for col in zip(*rows,strict=True)]
    scores = {
        "weight-only":maximums,
        "header-only":[w*s*half_gap for w,s in zip(maximums,header,strict=True)],
        "late-width":[w*r for w,r in zip(maximums,radius,strict=True)],
    }
    curves = {}
    for name,value in scores.items():
        order = sorted(range(16),key=lambda i:(-value[i],i))
        r = [Q(v,divider) for v in ordered_curve(integer,order)]
        curves[name] = {"order":order,"radius":list(map(str,r)),"needs":minimum(r,budgets)}
    optimum = exact_curve(integer)
    r = [Q(v,divider) for v,_ in optimum]
    curves["late-optimum"] = {"masks":[mask for _,mask in optimum],"radius":list(map(str,r)),"needs":minimum(r,budgets)}
    return curves


def evaluate(record, source, kernel, y, tiles, decoder, fmt, spec, ref, weight_step):
    path = record["path"]
    values,steps = list(map(Q,record["observed"])),list(map(Q,record["scale"]))
    menu = list(map(Q,fmt["positive_levels"]))
    basis = mv(W,source) if path == "winograd-post" else source
    receive = decoder if path == "winograd-post" else y
    slots = [slot for tile in tiles for slot in tile] if path == "window-local" else list(range(16))
    first,cells,header,repeat,deviations = collect_cells(slots,values,steps,menu,basis)
    expected = mv(y,source)
    assert mv(receive,basis) == expected and list(map(Q,record["exact"])) == expected
    if path == "window-local":
        raw = [dot(kernel,values[9*k:9*k+9]) for k in range(4)]
    else:
        raw = mv(receive,values)
    ranges = [range_row(row,cells) for row in receive]
    halfwidth = [(u-l)/2 for l,u in ranges]
    first_ranges = [range_row(row,first) for row in receive]
    ref0 = [v/weight_step for v in ref]
    offset = [v-x for v,x in zip(ref0,expected,strict=True)]
    relu = [(max(0,l+b),max(0,u+b)) for (l,u),b in zip(ranges,offset,strict=True)]
    relu_raw = [max(0,v+b) for v,b in zip(raw,offset,strict=True)]
    unit = Q(record["budget_unit"])
    budgets = [Q(beta)**2*unit for beta in spec["targets"]]
    groups_one,groups_four = GROUPS["tile-sum"],GROUPS["four-square-sums"]
    weak = {
        "linear-center":max(halfwidth),
        "single-copy-center":max((u-l)/2 for l,u in first_ranges),
        "linear-raw":max(max(abs(l-v),abs(u-v)) for (l,u),v in zip(ranges,raw,strict=True)),
        "relu-center":max((u-l)/2 for l,u in relu),
        "relu-raw":max(max(abs(l-v),abs(u-v)) for (l,u),v in zip(relu,relu_raw,strict=True)),
        "raw-pool-one":max(pool_gain(receive,deviations,groups_one)),
        "raw-pool-four":max(pool_gain(receive,deviations,groups_four)),
    }
    bounds2 = {key:value**2 for key,value in weak.items()}
    bounds2["linear-center-l2-safe"] = norm2(halfwidth)
    return {"path":path,"copies":repeat,"cells":[list(map(str,row)) for row in cells],"ranges":[list(map(str,row)) for row in ranges],
            "relu":[list(map(str,row)) for row in relu],"raw":list(map(str,raw)),"unit":str(unit),
            "bounds2":{key:str(value) for key,value in bounds2.items()},
            "passed":{key:[value<=tau for tau in budgets] for key,value in bounds2.items()},
            "curves":refinement(receive,cells,header,Q(fmt["half_max_gap"]),budgets)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    spec,parent = load_protocol(),load_parent()
    lineages(parent)
    records = load_cases(spec)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"records.jsonl").open("w") as stream:
        for item in parent["archives"]:
            op = item["operator"]
            channels,outputs,weights,steps,shape,archive,refshape,reference = inputs(item)
            for patch in parent["patches"]:
                raw,divisor = tile_units(archive,shape,patch)
                for slot,fmt in product(parent["filters"],parent["formats"]):
                    case = records[op,patch,slot,fmt]
                    source = [Q(v,divisor) for v in raw[channels[slot]]]
                    kernel,u4 = spatial_kernel(weights,slot)
                    y,tiles,decoder = operators(kernel,u4)
                    p = 16*(patch*refshape[1]+outputs[slot])
                    ref = [Q(reference[p+i]) for i in (0,1,4,5)]
                    paths = [evaluate(row,source,kernel,y,tiles,decoder,parent["formats"][fmt],spec,ref,4*Q(steps[slot])) for row in case["data"]]
                    stream.write(json.dumps({"operator":op,"patch":patch,"slot":slot,"format":fmt,"paths":paths},separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
