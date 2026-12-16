"""Audit the full BF16 menu, receiver merges, and simultaneous linear budgets."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import struct

from sana_late_format_carrier import DIGEST, load_protocol, read_sources


def native_source(word):
    return struct.unpack(">f", struct.pack(">I", word<<16))[0]


def nearest(value, positive):
    magnitude = abs(value)
    j = bisect_left(positive,magnitude)
    if j >= len(positive):
        pick = len(positive)-1
    elif j == 0:
        pick = 0
    else:
        pick = min((j-1,j),key=lambda p:(abs(positive[p]-magnitude),p%2))
    return positive[pick] if value >= 0 else -positive[pick]


def partition(spec):
    m = spec["menus"]
    e = [tuple(Q(v)*2**h for v in m["e2m1"]) for h in m["e2m1_exponents"]]
    i = [tuple(Q(v)*2**h for v in m["int4"]) for h in m["int4_exact_exponents"]]
    late = tuple(Q(v)*2**m["int4_late_exponent"] for v in m["int4"])
    positives = []
    for word in range(0x7f80):
        value = native_source(word)
        if value > 6:
            break
        positives.append(Q(value))
    native = positives + [-x for x in positives[1:]]
    groups = defaultdict(set)
    matched = set()
    for x in native:
        fixed_e = tuple(nearest(x,levels) for levels in e)
        state = fixed_e + tuple(nearest(x,levels) for levels in i)
        matched.add(fixed_e)
        groups[state].add(nearest(x,late))
    return len(native),len(matched),groups


def check_scalar(row, expected):
    n,e,groups = expected
    assert row["bf16_values"]==n and row["e2m1"]==e
    supplied = {tuple(map(Q,k)):set(map(Q,v)) for k,v in row["classes"]}
    assert supplied==groups and len(row["classes"])==row["exact_base"]==len(groups)
    assert row["total_mixed"]==sum(map(len,groups.values()))
    assert row["pairs"]==[list(map(int,p)) for p in sorted(sorted(v) for v in groups.values() if len(v)>1)]


def net_error(a,b):
    return max(abs(v-w) for v,w in zip(a,b,strict=True))


def audit_site(row, col, x, scale, ref, pairs, thresholds):
    base = [v-w*x for v,w in zip(ref,col,strict=True)]
    alternatives = list(range(-7,8))
    linear = {j:[j*scale*w+b for w,b in zip(col,base,strict=True)] for j in alternatives}
    relu = {j:[max(0,t) for t in values] for j,values in linear.items()}

    def endpoints(table):
        return [min(max(net_error(table[low],v),net_error(table[high],v)) for v in table.values())
                for low,high in pairs]

    linear_threshold = endpoints(linear)
    relu_threshold = endpoints(relu)
    assert linear_threshold == [Q(row["linear_jump"])]*4 and relu_threshold == list(map(Q,row["relu_jumps"]))
    assert row["linear_states"] == [29+sum(v*v>bound for v in linear_threshold) for bound in thresholds]
    assert row["relu_states"] == [29+sum(v*v>bound for v in relu_threshold) for bound in thresholds]


def interval_error(columns,signs):
    pairs = tuple(zip(columns,signs,strict=True))
    upper = [sum(max(0,sign*col[j]) for col,sign in pairs) for j in range(4)]
    lower = [sum(max(0,-sign*col[j]) for col,sign in pairs) for j in range(4)]
    return max(*upper,*lower)


def sum_vectors(columns):
    return [tuple(sum(col[j]*s for col,s in zip(columns,signs,strict=True)) for j in range(4))
            for signs in product((-1,1),repeat=len(columns))]


def check_optimum(columns, expected):
    unit = max(v.denominator for col in columns for v in col)
    values = [[int(v*unit) for v in col] for col in columns]
    first = sum_vectors(values[:8]); second = sum_vectors(values[8:])
    a,b,c,d = [sum(map(abs,row)) for row in zip(*values,strict=True)]
    best = min(max(a+abs(p+x),b+abs(q+y),c+abs(r+z),d+abs(s+w)) for p,q,r,s in first for x,y,z,w in second)
    assert Q(best,2*unit) == expected


def check_block(block, columns, thresholds, exact):
    n = len(columns)
    order = sorted(range(n),key=lambda i:(max(map(abs,columns[i])),i))
    assert block["order"] == order
    values = [columns[i] for i in order]
    signs = []
    bounds = [Q(0)]
    for i in range(n):
        score,sign = min((interval_error(values[:i+1],signs+[choice]),choice) for choice in (-1,1))
        signs.append(sign)
        bounds.append(score)
    assert signs==block["signs"] and bounds==list(map(Q,block["prefix_bounds"]))
    mask = block["mask"]
    assert 0<=mask<1<<(n-1)
    assert interval_error(columns,[1 if mask>>i & 1 else -1 for i in range(n)])==Q(block["exact"])
    assert interval_error(columns,[-1]*n)==Q(block["all_lower"])
    assert max(sum(map(abs,row))/2 for row in zip(*columns,strict=True))==Q(block["floor"])
    if exact:
        check_optimum(columns,Q(block["exact"]))
    assert block["affordable"]==[max(i for i,v in enumerate(bounds) if v*v<=tau) for tau in thresholds]
    upper=[]
    for tau in thresholds:
        for k in range(n,-1,-1):
            if all(sum(sorted(map(abs,row))[:k])**2<=4*tau for row in zip(*columns,strict=True)):
                upper.append(k)
                break
    assert block["cardinality_upper"]==upper


def reject(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("corrupted evidence was accepted")


def check_population(records,n):
    assert len(records)==n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    spec=load_protocol()
    scalar=json.loads((args.directory/"scalar.json").read_text())
    exact=partition(spec)
    check_scalar(scalar,exact)
    bad=[scalar["classes"][0][0],["99"]]
    reject(lambda: check_scalar(dict(scalar,classes=[bad,*scalar["classes"][1:]]),exact))
    rows=[json.loads(line) for line in (args.directory/"sites.jsonl").read_text().splitlines()]
    cases={tuple(row[k] for k in ("operator","patch","slot")):row for row in rows}
    assert len(rows)==len(cases)==48
    reject(lambda: check_population(rows[0]["sites"][:-1],16))
    verified = optima = 0
    for key,y,source,ref,scale,norm in read_sources(spec):
        row=cases[key]
        assert Q(row["norm"])==norm
        limits=[Q(v)**2*norm for v in spec["tolerances"]]
        cols=list(zip(*y,strict=True))
        for data,col,x,s in zip(row["sites"],cols,source,scale,strict=True):
            audit_site(data,col,x,s,ref,scalar["pairs"],limits)
            if verified==0:
                reject(lambda: audit_site(dict(data,relu_jumps=["9999",*data["relu_jumps"][1:]]),col,x,s,ref,scalar["pairs"],limits))
            verified+=1
        columns=[[s*w for w in col] for col,s in zip(cols,scale,strict=True)]
        full=key[1] == key[2] == 0
        check_block(row["block"],columns,limits,full)
        if verified==16:
            reject(lambda: check_block(dict(row["block"],exact="999999"),columns,limits,False))
        optima += int(full)
    assert verified==768 and optima==6
    audit={"status":"complete","protocol_sha256":DIGEST,"bf16_values":exact[0],"scalar_full_signatures":scalar["total_mixed"],
           "site_records":verified,"block_records":len(rows),"independent_exhaustive_blocks":optima,"controls":spec["controls"]}
    (args.directory/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
