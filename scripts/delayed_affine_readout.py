"""Audit moving delayed normalization statistics across a dense matrix readout."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
import gzip
from hashlib import sha256
from heapq import heappop, heappush
import io
from itertools import product
import json
from math import isqrt, sqrt
from pathlib import Path
import struct
from typing import NamedTuple
from zipfile import ZipFile

from learned_column_observer_inputs import bf16, checked
from whole_receiver_bounds import fixed
from whole_receiver_data import load, npy


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/delayed-affine-readout-20261216/protocol.json"


class Format(NamedTuple):
    precision: int
    floor: int


BF16, FP32 = Format(8, -133), Format(24, -149)


def shifted(n, d, shift):
    return (n << shift, d) if shift >= 0 else (n, d << -shift)


def radical(n, denominator, unit, form):
    """Round n*2**unit/sqrt(denominator) to a declared finite binary format."""
    if n == 0:
        return 0, 0
    numerator = n*n
    power = numerator.bit_length() - denominator.bit_length()
    u, v = shifted(numerator, denominator, -power)
    power -= u < v
    lsb = max(form.floor, power//2 + unit - form.precision + 1)
    a, b = shifted(numerator, denominator, 2*(unit-lsb))
    base = isqrt(a//b)
    middle = (2*base+1)**2*b
    rounded = base + (4*a > middle or (4*a == middle and base % 2 == 1))
    assert rounded.bit_length() + lsb <= 128
    return (-rounded if n < 0 else rounded), lsb


def same_lattice(values):
    places = [exp for v, exp in values if v]
    unit = min(places, default=0)
    return [v << (exp-unit) if v else 0 for v, exp in values], unit


def round_int(value, unit, form):
    step = 1 << max(0, abs(value).bit_length()-form.precision, form.floor-unit)
    q, remainder = divmod(abs(value), step)
    q += 2*remainder > step or (2*remainder == step and q % 2 == 1)
    return q*step if value >= 0 else -q*step


def dot(x, y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def tiled_dot(x, w, unit, tile):
    total = 0
    for start in range(0,len(x),tile):
        total = round_int(total + dot(x[start:start+tile], w[start:start+tile]), unit, FP32)
    return total


def encode_int8(values):
    maximum = max(map(abs, values))
    step = 1 << max(0, (max(1,(maximum+126)//127)-1).bit_length())
    result = []
    for value in values:
        q, r = divmod(abs(value),step)
        q += 2*r > step or (2*r == step and q % 2 == 1)
        assert q <= 127
        result.append(step*q if value >= 0 else -step*q)
    return result


def sum_words(words):
    values, unit = same_lattice(words)
    total = 0
    for value in values:
        total = round_int(total + value, unit, FP32)
    return total, unit


def real(word):
    return word[0]*2.0**word[1]


def norm_parameters(x, ex):
    n = len(x)
    total = sum(x)
    eps = 1 << (-16-2*ex)
    denom = n*dot(x,x)-total*total+n*n*eps
    assert denom > 0
    return total, denom


def group_readout(x, weight_rows, ex, ew, panel):
    if ex > -8:
        x = [v << (ex+8) for v in x]
        ex = -8
    n = len(x)
    total, denom = norm_parameters(x,ex)
    rounded = [radical(n*z-total,denom,0,BF16) for z in x]
    anchor = x[0]
    anchored = [round_int(z-anchor,ex,BF16) for z in x]
    packet_slices = [x[i:i+panel] for i in range(0,n,panel)]
    packed = [q for values in packet_slices for q in encode_int8(values)]
    mids = [(max(values)+min(values))//2 for values in packet_slices]
    local = [q for block,mid in zip(packet_slices,mids,strict=True) for q in encode_int8([z-mid for z in block])]
    modes = defaultdict(list)
    for w in weight_rows:
        row_sum = sum(w)
        direct = dot([n*z-total for z in x],w)
        exact = n*dot(x,w)-total*row_sum
        assert direct == exact
        modes["reference"].append(radical(exact,denom,ew,Format(52,-1022)))
        descriptor = round_int(row_sum,ew,FP32)
        for name, vec, offset in (("early_bf16",x,0),("early_anchor",anchored,anchor),("early_int8",packed,0)):
            y = tiled_dot(vec,w,ex+ew,panel)
            result = n*y-(total-n*offset)*descriptor
            modes[name].append(radical(result,denom,ew,FP32))
        sums = [sum(w[i:i+panel]) for i in range(0,n,panel)]
        coefficient = [n*mid-total for mid in mids]
        exact_local = n*dot([z-mids[i//panel] for i,z in enumerate(x)],w)+dot(coefficient,sums)
        assert exact_local == exact
        correction = dot(coefficient,[round_int(s,ew,FP32) for s in sums])
        result = n*tiled_dot(local,w,ex+ew,panel)+correction
        modes["early_local_int8"].append(radical(result,denom,ew,FP32))
    return modes, rounded


def numerical(matrix, rows, ew, ex, groups, panel, denominators):
    answers = []
    n = len(matrix[0])
    group_width = n//groups
    for x in rows:
        results = defaultdict(list)
        normalized = []
        for begin in range(0,n,group_width):
            end = begin+group_width
            part, words = group_readout(x[begin:end],[w[begin:end] for w in matrix],ex,ew,panel)
            normalized.extend(words)
            for k, v in part.items():
                results[k].append(v)
        out = {k:[real(sum_words(list(parts))) if k != "reference" else sum(map(real,parts))
                  for parts in zip(*v,strict=True)] for k,v in results.items()}
        norm, stored = same_lattice(normalized)
        starts = [(i, min(i+panel, begin+group_width)) for begin in range(0,n,group_width)
                  for i in range(begin,begin+group_width,panel)]
        coded = [v for i,j in starts for v in encode_int8(norm[i:j])]
        for mode, source in (("wait_bf16", norm), ("wait_int8", coded)):
            y = []
            for w in matrix:
                total = 0
                for i,j in starts:
                    total = round_int(total+dot(source[i:j],w[i:j]),stored+ew,FP32)
                y.append(real((total,stored+ew)))
            out[mode] = y
        ref = out.pop("reference")
        amplitude = max(max(map(abs,ref)),1.0)
        answers.append({mode:dict(error=max(abs(a-b) for a,b in zip(values,ref,strict=True))/amplitude,
                                  displacement=max(abs(a-b) for a,b in zip(values,out["wait_bf16"],strict=True))/amplitude,
                                  meets=[k for k in denominators if max(abs(a-b) for a,b in zip(values,ref,strict=True))*k<=amplitude])
                        for mode,values in out.items()})
    return answers


def rank_mod(rows, prime):
    basis = {}
    width = len(rows[0])
    for row in rows:
        v = [x % prime for x in row]
        for j in range(width):
            scale = v[j]
            if not scale:
                continue
            if j in basis:
                reduced = basis[j]
                for k in range(j+1,width):
                    v[k] = (v[k]-scale*reduced[k]) % prime
            else:
                inv = pow(scale,-1,prime)
                basis[j] = [0]*j + [value*inv % prime for value in v[j:]]
                break
        if len(basis) == width:
            break
    return len(basis)


def rank_group(matrix, groups, center):
    k = len(matrix[0])//groups
    ranks = []
    for start in range(0,len(matrix[0]),k):
        panel = [row[start:start+k] for row in matrix]
        if center:
            panel = [[k*v-total for v in row] for row,total in ((r,sum(r)) for r in panel)]
        upper = min(len(panel),k-int(center))
        lower = rank_mod(panel,65521)
        assert lower <= upper
        ranks.append((lower,upper))
    return ranks


def banks(spec):
    cfg = json.loads((ROOT / spec["capture_protocol"]).read_bytes())
    with ZipFile(io.BytesIO(checked(cfg["native_archive"],cfg["native_archive_sha256"]))) as z:
        w_header, w = npy(z.read("weight_kn.npy"))
        x_header, x = npy(z.read("source.npy"))
    k,n = w_header["shape"]
    assert (k,n) == (768,128) and x_header["shape"][1] == k
    assert w_header["descr"] == x_header["descr"] == "<f4"
    source_count = x_header["shape"][0]
    count = spec["source_rows"]
    indices = [i*(source_count-1)//(count-1) for i in range(count)]
    rows = [[bf16(v) for v in struct.unpack_from(f"<{k}f",x,index*k*4)] for index in indices]
    weights = list(zip(*struct.iter_unpack(f"<{n}f",w),strict=True))
    weight, ew = fixed(weights)
    act, ex = fixed(rows)
    yield "convnext-fc2",weight,act,ew,ex,(1,3,6)
    expansion,_ = load(ROOT)
    weight,ew = fixed(expansion)
    # Diagnostic input pairing: first 192 lanes of the frozen contraction inputs.
    act,ex = fixed([row[:192] for row in rows])
    yield "convnext-fc1-sliced-control",weight,act,ew,ex,(1,3)


class Task(NamedTuple):
    resource: str
    ticks: int
    ready: int
    parents: tuple
    order: int


def run_calendar(tasks):
    remaining = [len(t.parents) for t in tasks]
    followers = [[] for _ in tasks]
    ports = defaultdict(int)
    settled = [None] * len(tasks)
    queue = []
    for i, t in enumerate(tasks):
        for parent in t.parents:
            assert parent < i
            followers[parent].append(i)
        if not remaining[i]:
            heappush(queue,(t.ready,t.order,i))
    while queue:
        ready, order, index = heappop(queue)
        t = tasks[index]
        start = max(ready,ports[t.resource])
        if start > ready:
            heappush(queue,(start,order,index))
            continue
        end = start+t.ticks
        settled[index] = (start,end)
        ports[t.resource] = end
        for child in followers[index]:
            remaining[child] -= 1
            if not remaining[child]:
                c = tasks[child]
                stamp = max(c.ready,ports[c.resource],*(settled[p][1] for p in c.parents))
                heappush(queue,(stamp,c.order,child))
    assert all(x is not None for x in settled)
    occupied = defaultdict(list)
    for index,(task,(start,end)) in enumerate(zip(tasks,settled,strict=True)):
        assert start >= task.ready and end-start == task.ticks
        assert all(settled[parent][1] <= start for parent in task.parents)
        occupied[task.resource].append((start,end,index))
    for slots in occupied.values():
        ordered = sorted(slots)
        assert all(a[1] <= b[0] for a,b in zip(ordered,ordered[1:]))
    return settled


def high_water(epochs):
    changes = defaultdict(int)
    for start, end, size in epochs:
        assert start <= end
        changes[start] += size
        changes[end] -= size
    value = result = 0
    for t in sorted(changes):
        value += changes[t]
        assert value >= 0
        result = max(result,value)
    assert not value
    return result


def calendar_graph(k,n,groups,rows,gap,moment,epilogue,early,scope,spec,descriptor="resident"):
    kk, nn = spec["input_lanes"],spec["output_lanes"]
    tiles = (n+nn-1)//nn
    packets = (k//groups+kk-1)//kk
    in_bytes, out_bytes = 2*kk,4*nn
    tasks, raw, normalized, retained, result_tasks = [],[],[],[],[]
    counters = Counter()

    def enqueue(port,tick=1,ready=0,parents=(),priority=0):
        tasks.append(Task(port,tick,ready,tuple(p for p in parents if p is not None),priority))
        counters[port] += tick
        return len(tasks)-1

    for row in range(rows):
        late_previous, running = [None]*tiles,[None]*tiles
        late_first = [None]*tiles
        first_source = row*groups*packets*gap
        row_end = first_source+(groups*packets-1)*gap+moment
        for g in range(groups):
            source = [first_source+(g*packets+i)*gap for i in range(packets)]
            stats = source[-1]+moment if scope == "group" else row_end
            consuming = [[] for _ in source]
            late_consuming = [[] for _ in source]
            norms = []
            if early < tiles:
                for i in range(packets):
                    job = enqueue("vector",ready=stats,priority=1)
                    norms.append(job)
                    consuming[i].append(job)
            for tile in range(tiles):
                first, previous = None,late_previous[tile]
                for i,published in enumerate(source):
                    if tile < early:
                        issue = enqueue("matrix",ready=published,parents=(previous,),priority=0)
                        consuming[i].append(issue)
                    else:
                        issue = enqueue("matrix",parents=(previous,norms[i]),priority=1)
                        late_consuming[i].append(issue)
                    if first is None:
                        first = issue
                    previous = issue
                if tile < early:
                    hold = enqueue("return",parents=(previous,))
                    counters["output_returns"] += 1
                    descriptor_ready = None
                    if descriptor == "shared_return":
                        descriptor_ready = enqueue("return",ready=stats,parents=(hold,))
                    finish = enqueue("vector",tick=epilogue,ready=stats,parents=(hold,descriptor_ready,running[tile]))
                    retained.append((first,finish,out_bytes))
                    if running[tile] is not None:
                        retained.append((running[tile],finish,out_bytes))
                    running[tile] = finish
                    if g == groups-1:
                        result_tasks.append(finish)
                    counters["row_sum_bytes"] += out_bytes
                else:
                    if late_first[tile] is None:
                        late_first[tile] = first
                    late_previous[tile] = previous
                    if g == groups-1:
                        finish = enqueue("return",parents=(previous,))
                        counters["output_returns"] += 1
                        retained.append((late_first[tile],finish,out_bytes))
                        result_tasks.append(finish)
            raw.extend(zip(source,consuming,strict=True))
            normalized.extend(zip(norms,late_consuming,strict=True) if norms else [])
    objects = [("time", ready, tuple(jobs), in_bytes) for ready,jobs in raw]
    objects.extend(("end", nid, tuple(jobs), in_bytes) for nid,jobs in normalized)
    objects.extend(("end" if tasks[start].resource == "vector" else "start", start, (end,), size)
                   for start,end,size in retained)
    assert counters["matrix"] == rows*groups*packets*tiles
    assert len(result_tasks) == rows*tiles
    return tasks, objects, result_tasks, counters


def calendar(k,n,groups,rows,gap,moment,epilogue,early,scope,spec,descriptor="resident"):
    tasks,objects,result_tasks,counters = calendar_graph(k,n,groups,rows,gap,moment,epilogue,early,scope,spec,descriptor)
    stamps = run_calendar(tasks)
    inputs, accum = [], []
    activation_count = len([obj for obj in objects if obj[0] == "time"])
    if early < (n+spec["output_lanes"]-1)//spec["output_lanes"]:
        activation_count *= 2
    for index,(condition,anchor,readers,size) in enumerate(objects):
        start = anchor if condition == "time" else stamps[anchor][int(condition == "end")]
        end = max(stamps[reader][1] for reader in readers)
        (inputs if index < activation_count else accum).append((start,end,size))
    return dict(finish=max(stamps[j][1] for j in result_tasks),first=min(stamps[j][1] for j in result_tasks),
                peak=high_water(inputs+accum), activation_peak=high_water(inputs), accumulator_peak=high_water(accum),
                matrix_issues=counters["matrix"], vector_ticks=counters["vector"],
                activation_bytes=counters["matrix"]*2*spec["input_lanes"],
                return_bytes=counters["output_returns"]*4*spec["output_lanes"],
                row_sum_bytes=counters["row_sum_bytes"],return_service_ticks=counters["return"])


def schedules(k,n,groups,spec):
    tiles = (n+spec["output_lanes"]-1)//spec["output_lanes"]
    rows = []
    for cohort,gap,lag,epilogue,scope,descriptor in product(
            spec["cohorts"],spec["source_gaps"],spec["moment_lags"],spec["epilogue_ticks"],
            ("group","whole") if groups > 1 else ("whole",),spec["descriptor_services"]):
        paths = [calendar(k,n,groups,cohort,gap,lag,epilogue,i,scope,spec,descriptor) for i in range(tiles+1)]
        rows.append(dict(cohort=cohort,gap=gap,lag=lag,epilogue=epilogue,scope=scope,descriptor=descriptor,paths=paths))
    return rows


def controls():
    # Correctly handle half-way ties and a centered rank drop.
    assert radical(257,1,-8,BF16) == (128,-7)
    assert radical(259,1,-8,BF16) == (130,-7)
    assert rank_group([[1,0],[0,1]],1,False) == [(2,2)]
    assert rank_group([[1,0],[0,1]],1,True) == [(1,1)]
    # A large exactly represented common shift can be removed before the
    # matrix work without giving the frontend the future normalization mean.
    mat = [[1001,-997,1009,-1005],[19,31,43,59]]
    raw = [0,2,4,8]
    base, shifted_modes = [group_readout([x+offset for x in raw],mat,0,0,2)[0] for offset in (0,256)]
    for mode in ("reference","early_anchor","early_local_int8"):
        assert base[mode] == shifted_modes[mode], mode
    assert base["early_int8"] != shifted_modes["early_int8"]
    with localcontext() as ctx:
        ctx.prec = 70
        scaled = [Decimal(x) * Decimal(2)**-9 for x in raw]
        mean = sum(scaled)/len(scaled)
        sd = (sum((x-mean)**2 for x in scaled)/len(scaled)+Decimal(2)**-16).sqrt()
        original = [sum(Decimal(w)*(x-mean)/sd for w,x in zip(row,scaled,strict=True))*Decimal(2)**-8 for row in mat]
        numerics,_ = group_readout(raw,mat,-9,-8,2)
        for ref,early,value in zip(numerics["reference"],numerics["early_bf16"],original,strict=True):
            assert abs(Decimal(real(ref))-value) <= Decimal("1e-14")*max(1,abs(value))
            assert abs(Decimal(real(early))-value) <= Decimal("1e-6")*max(1,abs(value))
    spec = {"input_lanes":128,"output_lanes":128}
    wait = calendar(384,96,1,1,4,4,1,0,"whole",spec)
    early = calendar(384,96,1,1,4,4,1,1,"whole",spec)
    assert (wait["finish"],early["finish"]) == (17,13)
    assert early["peak"] < wait["peak"]
    charged = calendar(384,96,1,1,4,4,1,1,"whole",spec,"shared_return")
    assert charged["finish"] == 14 and charged["return_service_ticks"] == 2
    return [dict(name="dc_shift", low=base, high=shifted_modes),
            dict(name="single_output_tile", wait=wait, early=early, shared_return=charged)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),controls=controls(),banks=[])
    for name,w,x,ew,ex,groups in banks(spec):
        n,k = len(w),len(w[0])
        entries = []
        for group in groups:
            entries.append(dict(groups=group,rank=rank_group(w,group,False),centered_rank=rank_group(w,group,True),
                numeric=numerical(w,x,ew,ex,group,spec["input_lanes"],spec["tolerance_denominators"]),
                schedules=schedules(k,n,group,spec)))
        report["banks"].append(dict(name=name,k=k,n=n,entries=entries))
        print(name,k,n,[(r["groups"],r["rank"],r["centered_rank"],len(r["schedules"])) for r in entries],flush=True)
    output.mkdir(parents=True,exist_ok=False)
    (output/"cases.json.gz").write_bytes(gzip.compress(json.dumps(report,separators=(",",":")).encode(),mtime=0))


if __name__ == "__main__":
    main()
