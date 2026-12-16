"""Audit the matched SANA cut geometries and projected estimates independently."""

import argparse
import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

from sana_preparation_cut import DIGEST, inputs, inverse, lineages, load_protocol


def transpose(value):
    return list(zip(*value, strict=True))


def inner(a, b):
    return sum(a[i]*b[i] for i in range(len(a)))


def matrix(a, b):
    return [[inner(x, col) for col in transpose(b)] for x in a]


def subtract(a, b):
    return [x-y for x, y in zip(a,b,strict=True)]


def power(x):
    return inner(x,x)


def axes(v):
    a,b,c,d = v
    return a-c,b+c,c-b,b-d


def forward(tile):
    rows = [axes(tile[i:i+4]) for i in range(0,16,4)]
    return tuple(value for row in transpose([axes(col) for col in transpose(rows)]) for value in row)


IDENTITY = [[int(i == j) for j in range(16)] for i in range(16)]
TRANSFORM = transpose([forward(source) for source in IDENTITY])
WIN_DEC = ((1,1,1,0),(0,1,-1,-1))


def unfilter(values):
    x = [[values[4*i+j] for j in range(4)] for i in range(4)]
    outer = (0,3)
    arr = [[x[0][j],x[1][j]-x[2][j],x[3][j]] for j in range(4)]
    rows = transpose(arr)
    q = tuple(v for a in rows for v in (a[outer[0]],a[1]-a[2],a[outer[1]]))
    assert all(value%4 == 0 for value in q)
    return [value//4 for value in q]


def configured_scale(peak, available):
    if peak == 0:
        return Q(1)
    size = Q(1)
    while peak > size*available:
        size *= 2
    while peak <= size*available/2:
        size /= 2
    return size


def grab(stuff, shape, index):
    _,c,_,_ = shape
    start = index*c*36
    return [[Q(stuff[start+36*k+6*i+j]) for i,j in product(range(4),repeat=2)] for k in range(c)]


def observation_groups(full, c, mode):
    n = len(full)
    group = range((c//256)*256,min((c//256+1)*256,n))
    if mode == "shared-source" or mode == "winograd-post":
        data = full if mode == "shared-source" else [forward(values) for values in full]
        rows = IDENTITY if mode == "shared-source" else TRANSFORM
        return rows, data[c], [max(abs(data[j][i]) for j in group) for i in range(16)]
    matrices, coordinates, maxima = [], [], []
    for row,col in product(range(2),repeat=2):
        patch = [4*(row+i)+col+j for i,j in product(range(3),repeat=2)]
        flat = [abs(values[i]) for i in patch for values in full]
        for p,i in enumerate(patch):
            offset = p*n+c
            start = offset//256*256
            matrices.append(IDENTITY[i])
            coordinates.append(full[c][i])
            maxima.append(max(flat[start:start+256]))
    return matrices,coordinates,maxima


def check_codes(record, source, peaks, levels, gap):
    steps = [configured_scale(p,levels[-1]) for p in peaks]
    assert steps == list(map(Q,record["scale"]))
    actual = list(map(Q,record["observed"]))
    for v,z,s in zip(source,actual,steps,strict=True):
        index = levels.index(abs(z)/s)
        assert not z or (v > 0) == (z > 0)
        errors = [abs(abs(v)/s-w) for w in levels]
        assert (errors[index],index%2) == min((err,i%2) for i,err in enumerate(errors))
        assert abs(v-z) <= gap*s
    return actual,[gap*s for s in steps]


def positive_count(gram, tau, mask):
    active = [i for i, yes in enumerate(mask) if yes]
    h = [[gram[i][j]-(tau if i == j else 0) for j in active] for i in active]
    n = len(active)
    aux = [[int(i == j) for j in range(n)] for i in range(n)]
    signs = [1]
    zero = 0
    trailing = []
    for k in range(1,n+1):
        aux = matrix(h,aux)
        coef = -sum(aux[i][i] for i in range(n))/Q(k)
        for i in range(n):
            aux[i][i] += coef
        if coef:
            trailing.append(1 if coef>0 else -1)
            zero = 0
        else:
            zero += 1
    signs.extend(trailing)
    return sum(a != b for a,b in zip(signs[:-1],signs[1:],strict=True)),zero


def acquisition(mode):
    rows = []
    for i,j in product(range(4),repeat=2):
        if mode == "tile-sum":
            selector = [(k,l) for k,l in product(range(4),repeat=2)]
        elif mode == "four-square-sums":
            selector = [(k,l) for k,l in product(range(4),repeat=2) if k//2==i//2 and l//2==j//2]
        elif mode == "eight-horizontal-pairs":
            selector = [(i,l) for l in range(4) if l//2 == j//2]
        elif mode == "all-source":
            selector = [(i,j)]
        else:
            continue
        row = tuple(int((k,l) in selector) for k,l in product(range(4),repeat=2))
        if row not in rows:
            rows.append(row)
    return rows


def matrix_record(record):
    return [list(map(Q,row)) for row in record]


def check_mode(record, planned, full, channel, kernel, u4, ref, step, spec, controls=False):
    rows,values,peaks = observation_groups(full,channel,record["path"])
    actual,delta = check_codes(record,values,peaks,planned[0],planned[1])
    if controls:
        reject(lambda: check_codes(dict(record,scale=[str(Q(record["scale"][0])*2),*record["scale"][1:]]),values,peaks,planned[0],planned[1]))
    source = full[channel]
    y = []
    for i,j in product(range(2),repeat=2):
        line = [0]*16
        for k,l in product(range(3),repeat=2):
            line[4*(i+k)+j+l] = kernel[k*3+l]
        y.append(line)
    known = [inner(row,source) for row in y]
    mask = [v > 0 for v in ref]
    budget = power(source)*power(kernel)
    assert list(map(Q,record["exact"])) == known and record["mask"] == mask and Q(record["budget_unit"]) == budget
    if controls:
        reject(lambda: check_exact([known[0]+1,*known[1:]],known))
    if record["path"] == "window-local":
        naive = [inner(kernel,actual[i:i+9]) for i in range(0,36,9)]
    elif record["path"] == "winograd-post":
        naive = [sum(Q(WIN_DEC[i][p]*WIN_DEC[j][q]*u4[4*p+q],4)*actual[4*p+q]
                     for p,q in product(range(4),repeat=2)) for i,j in product(range(2),repeat=2)]
    else:
        naive = [inner(row,actual) for row in y]
    assert Q(record["raw_sse"]) == power(subtract(naive,known))

    precision = [1/(len(rows)*d*d) for d in delta]
    t = [[a*v for a in row] for row,v in zip(rows,precision,strict=True)]
    cov = inverse(matrix(transpose(rows),t))
    yc = matrix(y,cov)
    gram0 = matrix(yc,transpose(y))
    fit = matrix(cov,transpose(t))
    estimate = [inner(row,actual) for row in fit]
    for i,(entry,mode) in enumerate(zip(record["menus"],spec["candidate_sums"],strict=True)):
        state = acquisition(mode)
        assert entry["mode"] == mode and entry["state"] == len(state)
        assert entry["adds"] == sum(sum(row)-1 for row in state)
        gain = matrix_record(entry["gain"])
        gram = matrix_record(entry["gram"])
        if state:
            cross = matrix(yc,transpose(state))
            schur = matrix(matrix(state,cov),transpose(state))
            assert matrix(gain,schur) == cross
            expected = [subtract(a,b) for a,b in zip(gram0,matrix(gain,transpose(cross)),strict=True)]
            correction = [inner(row,subtract(source,estimate)) for row in state]
            prediction = [inner(row,estimate)+inner(gain[k],correction) for k,row in enumerate(y)]
        else:
            assert gain == []
            expected = gram0
            prediction = [inner(row,estimate) for row in y]
        assert gram == expected and list(map(Q,entry["prediction"])) == prediction
        error = subtract(prediction,known)
        assert Q(entry["sse"]) == power(error)
        assert Q(entry["relu_sse"]) == power([max(0,r+step*e)-max(0,r) for r,e in zip(ref,error,strict=True)])
        rank = [[positive_count(gram,Q(t)**2*budget,[True]*4)[0],positive_count(gram,Q(t)**2*budget,mask)[0]] for t in spec["targets"]]
        assert entry["rank"] == rank
        if controls and i == 0:
            reject(lambda: check_exact([[9,9],*rank[1:]],rank))
        assert entry["stable_relu"] == (positive_count(gram,(min(map(abs,ref))/step)**2,[True]*4) == (0,0))
        if entry["stable_relu"]:
            assert all((v+step*e > 0) == active for v,e,active in zip(ref,error,mask,strict=True))


def check_exact(got, expected):
    assert got == expected


def reject(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("corrupted evidence was accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    spec = load_protocol()
    names = lineages(spec)
    records = {}
    with (args.directory/"cases.jsonl").open() as stream:
        for line in stream:
            case = json.loads(line)
            key = tuple(case[n] for n in ("operator","patch","slot","format"))
            assert key not in records
            records[key] = case
    expected = set(product(names,spec["patches"],spec["filters"],spec["formats"]))
    assert records.keys() == expected
    reject(lambda: check_exact(set(list(records)[1:]),expected))
    counts = Counter()
    controls = True
    for item in spec["archives"]:
        operator = item["operator"]
        channels,outputs,w,steps,shape,archive,refshape,reference = inputs(item)
        for patch in spec["patches"]:
            full = grab(archive,shape,patch)
            for slot,fmt in product(spec["filters"],spec["formats"]):
                case = records[operator,patch,slot,fmt]
                assert case["channel"] == channels[slot] and case["output"] == outputs[slot] and case["layer"] == names[operator]
                u = w[slot*16:slot*16+16]
                kernel = unfilter(u)
                base = 16*(patch*refshape[1]+outputs[slot])
                ref = [Q(reference[base+i]) for i in (0,1,4,5)]
                fmt_spec = spec["formats"][fmt]
                planned = (list(map(Q,fmt_spec["positive_levels"])),Q(fmt_spec["half_max_gap"]))
                assert [p["path"] for p in case["data"]] == spec["paths"]
                for record in case["data"]:
                    check_mode(record,planned,full,channels[slot],kernel,u,ref,4*Q(steps[slot]),spec,controls)
                    controls = False
                    counts[fmt+"/"+record["path"]] += 1
    audit = {"status":"complete","protocol_sha256":DIGEST,"cases":len(records),"records":dict(counts),"controls":spec["controls"]}
    (args.directory/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
