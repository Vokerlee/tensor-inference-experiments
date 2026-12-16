"""Compare fixed-header numerical cuts on archived SANA convolution fragments."""

import argparse
import ast
import hashlib
import gzip
import json
from fractions import Fraction as Q
from itertools import product
import math
from pathlib import Path
import struct
import zipfile

from stable_cut_state import inertia


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/sana-preparation-cut-20261216/protocol.json"
DIGEST = "bd9d6fed1e6e3bc140c6eb7a525f136cb5eb3e26c4825042ce496783a4888405"
PARENTS = {
    "weights": "5a1ccca19c72be608ad8fe01ee04903ef411cd4c733d87bf7e34cca26be047d2",
    "capture": "ef8bd03058b53afcde091591f46b8594f8fd7aa9af4229db0bc6cf5036eeb416",
}
B = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
BI = tuple(tuple(Q(x, 2) for x in row) for row in ((2, 1, 1, 0), (0, 1, -1, 0), (0, 1, 1, 0), (0, 1, -1, -2)))
L = ((1, 0, 0, 0), (0, 1, -1, 0), (0, 0, 0, 1))
A = ((1, 1, 1, 0), (0, 1, -1, -1))
I = tuple(tuple(int(i == j) for j in range(16)) for i in range(16))
W = tuple(tuple(B[p][i]*B[q][j] for i, j in product(range(4), repeat=2)) for p, q in product(range(4), repeat=2))
WI = tuple(tuple(BI[i][p]*BI[j][q] for p, q in product(range(4), repeat=2)) for i, j in product(range(4), repeat=2))
GROUPS = {
    "none": (),
    "tile-sum": (tuple(range(16)),),
    "four-square-sums": tuple(tuple(4*(y+i)+x+j for i,j in product(range(2),repeat=2)) for y,x in product((0,2),repeat=2)),
    "eight-horizontal-pairs": tuple((i,i+1) for i in range(0,16,2)),
    "all-source": tuple((i,) for i in range(16)),
}


def load_protocol():
    data = PROTOCOL.read_bytes()
    assert hashlib.sha256(data).hexdigest() == DIGEST
    return json.loads(data)


def archive_path(record):
    path = ROOT / record["path"]
    assert path.stat().st_size == record["bytes"] and record["bytes"] < 32*1024**2
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    return path


def lineages(spec):
    first = spec["archives"][0]
    reports = {}
    for key, digest in PARENTS.items():
        path = (ROOT / first[key]["path"]).with_name("report.json.gz")
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        reports[key] = json.loads(gzip.decompress(raw))["operators"]
    names = {}
    for item in spec["archives"]:
        i = item["operator"]
        w, c = reports["weights"][i], reports["capture"][i]
        assert w["layer"] == c["layer"] and w["weight_fp32_sha256"] == c["weight_fp32_sha256"]
        assert w["arrays_sha256"] == item["weights"]["sha256"] and c["arrays_sha256"] == item["capture"]["sha256"]
        names[i] = w["layer"]
    return names


def read_array(archive, name, dtype):
    info = archive.getinfo(name + ".npy")
    assert info.file_size < 24*1024**2
    with archive.open(info) as stream:
        assert stream.read(8) == b"\x93NUMPY\x01\x00"
        n = int.from_bytes(stream.read(2), "little")
        assert 0 < n < 4096
        header = ast.literal_eval(stream.read(n).decode("ascii"))
        assert header["descr"] == dtype and header["fortran_order"] is False
        data = stream.read()
    code = {"<i8":"q", "<i2":"h", "<f4":"f", "<f8":"d"}[dtype]
    assert len(data) == math.prod(header["shape"])*struct.calcsize(code)
    return header["shape"], tuple(item[0] for item in struct.iter_unpack("<" + code,data))


def mul(rows, matrix):
    columns = tuple(zip(*matrix, strict=True))
    return [[dot(row,col) for col in columns] for row in rows]


def dot(x, y):
    return sum(a*b for a,b in zip(x,y,strict=True) if a and b)


def norm2(x):
    return sum(a*a for a in x)


def mv(rows, x):
    return [dot(row,x) for row in rows]


def fractions(seq):
    return tuple(map(Q,seq))


def inverse(rows):
    size = len(rows)
    aug = [list(map(Q,row)) + [Q(int(i == j)) for j in range(size)] for i,row in enumerate(rows)]
    for i in range(size):
        k = next(k for k in range(i,size) if aug[k][i])
        aug[i],aug[k] = aug[k],aug[i]
        aug[i] = [v/aug[i][i] for v in aug[i]]
        for k in range(size):
            if k != i and aug[k][i]:
                aug[k] = [a-aug[k][i]*b for a,b in zip(aug[k],aug[i],strict=True)]
    return [row[size:] for row in aug]


def spatial_kernel(weights, slot):
    u = tuple(weights[16*slot+4*i:16*slot+4*i+4] for i in range(4))
    recovered = mul(mul(L,u),tuple(zip(*L,strict=True)))
    assert all(value%4 == 0 for row in recovered for value in row)
    return tuple(value//4 for row in recovered for value in row), u


def operators(kernel, transformed_x4):
    direct, tiles = [], []
    for y,x in product(range(2),repeat=2):
        slots = tuple(4*(y+i)+x+j for i,j in product(range(3),repeat=2))
        tiles.append(slots)
        direct.append([kernel[slots.index(i)] if i in slots else 0 for i in range(16)])
    decoder = [[Q(A[y][p]*A[x][q]*transformed_x4[p][q],4) for p,q in product(range(4),repeat=2)] for y,x in product(range(2),repeat=2)]
    assert direct == mul(decoder,W)
    return direct,tiles,decoder


def tile_units(data, shape, index):
    _,channels,h,w = shape
    assert (h,w) == (6,6)
    base = index*channels*h*w
    values = fractions(data[base+c*h*w+i*w+j] for c in range(channels) for i,j in product(range(4),repeat=2))
    divisor = max(v.denominator for v in values)
    integers = [v.numerator*(divisor//v.denominator) for v in values]
    return tuple(tuple(integers[i:i+16]) for i in range(0,len(integers),16)), divisor


def block_step(maximum, divisor, cap):
    if maximum == 0:
        return Q(1)
    lower = Q(maximum, divisor)/cap
    power = lower.numerator.bit_length()-lower.denominator.bit_length()
    ratio = Q(2)**power
    return 2*ratio if ratio < lower else ratio


def all_ranges(raw, tiles):
    n = len(raw)
    transformed = [mv(W,row) for row in raw]
    shared = {(group,s):max(abs(row[s]) for row in raw[group:group+256])
              for group,s in product(range(0,n,256),range(16))}
    planes = {(group,s):max(abs(row[s]) for row in transformed[group:group+256])
              for group,s in product(range(0,n,256),range(16))}
    window = []
    for slots in tiles:
        flat = [abs(row[s]) for s in slots for row in raw]
        window.append([max(flat[i:i+256]) for i in range(0,len(flat),256)])
    return shared,window,planes


def round_code(value, scale, menu):
    normalized = abs(value)/scale
    code = min(range(len(menu)),key=lambda i:(abs(menu[i]-normalized),i%2,i))
    return (-1 if value < 0 else 1)*menu[code]


def path_observations(path, source, tiles, ranges, divisor, channel, channels, menu, half_gap):
    shared,window,planes = ranges
    base = channel//256*256
    if path == "shared-source":
        slots,values,maximums = tuple(range(16)),source,[shared[base,s] for s in range(16)]
    elif path == "winograd-post":
        slots,values,maximums = tuple(range(16)),mv(W,source),[planes[base,s] for s in range(16)]
    else:
        slots = tuple(s for row in tiles for s in row)
        values = [source[s] for s in slots]
        maximums = [window[i][(j*channels+channel)//256] for i,j in product(range(4),range(9))]
    scales = [block_step(n,divisor,menu[-1]) for n in maximums]
    q = [step*round_code(v,step,menu) for v,step in zip(values,scales,strict=True)]
    assert all(abs(v-a) <= step*half_gap for v,a,step in zip(values,q,scales,strict=True))
    return slots,scales,q,[step*half_gap for step in scales]


def posterior(path, slots, q, delta):
    m = len(slots)
    if path == "winograd-post":
        dw = [[m*d*d*a for d,a in zip(delta,row,strict=True)] for row in WI]
        return mv(WI,q),mul(dw,tuple(zip(*WI,strict=True)))
    precision, sums = [Q(0)]*16,[Q(0)]*16
    for s,a,d in zip(slots,q,delta,strict=True):
        p = 1/(m*d*d)
        precision[s] += p
        sums[s] += p*a
    return [x/g for x,g in zip(sums,precision,strict=True)], [[1/g if i == j else Q(0) for j in range(16)] for i,g in enumerate(precision)]


def receivers(y,cov,estimate,source,groups):
    yc = mul(y,cov)
    gram = mul(yc,tuple(zip(*y,strict=True)))
    predicted = mv(y,estimate)
    if not groups:
        return gram,predicted,[]
    t = [[sum(row[j] for j in group) for group in groups] for row in yc]
    metric = [[sum(cov[i][j] for i in group for j in column) for column in groups] for group in groups]
    gain = mul(t,inverse(metric))
    update = mul(gain,tuple(zip(*t,strict=True)))
    difference = [sum(source[i]-estimate[i] for i in group) for group in groups]
    return [[a-b for a,b in zip(row,change,strict=True)] for row,change in zip(gram,update,strict=True)], [a+b for a,b in zip(predicted,mv(gain,difference),strict=True)], gain


def gap_inertia(gram,budget,mask=None):
    if mask is None:
        mask = (True,)*len(gram)
    selected = [i for i,active in enumerate(mask) if active]
    return inertia([[gram[i][j]-(budget if i == j else 0) for j in selected] for i in selected])


def evaluate_path(path,source,tiles,decoder,y,kernel,reference,step, observations,spec):
    slots,scales,q,delta = observations
    estimate,cov = posterior(path,slots,q,delta)
    exact = mv(y,source)
    if path == "window-local":
        raw = [dot(kernel,q[i:i+9]) for i in range(0,36,9)]
    elif path == "winograd-post":
        raw = mv(decoder,q)
    else:
        raw = mv(y,q)
    mask = [x > 0 for x in reference]
    baseline = [a-b for a,b in zip(raw,exact,strict=True)]
    budget_unit = norm2(source)*norm2(kernel)
    min_margin = min(abs(x) for x in reference)/step
    menus = []
    for name in spec["candidate_sums"]:
        groups = GROUPS[name]
        gram,prediction,gain = receivers(y,cov,estimate,source,groups)
        error = [a-b for a,b in zip(prediction,exact,strict=True)]
        rows = []
        for target in spec["targets"]:
            bound = Q(target)**2*budget_unit
            full = gap_inertia(gram,bound)[0]
            masked = gap_inertia(gram,bound,mask)[0]
            assert full or norm2(error) <= bound
            assert masked or norm2([v for v,m in zip(error,mask,strict=True) if m]) <= bound
            rows.append([full,masked])
        stable = gap_inertia(gram,min_margin**2) == [0,4,0]
        relu_error = norm2([max(Q(0),v+step*e)-max(Q(0),v) for v,e in zip(reference,error,strict=True)])
        menus.append({"mode":name,"state":len(groups),"adds":sum(len(group)-1 for group in groups),
                      "sse":str(norm2(error)),"relu_sse":str(relu_error),"rank":rows,"stable_relu":stable,
                      "prediction":list(map(str,prediction)),"gram":[list(map(str,r)) for r in gram],"gain":[list(map(str,r)) for r in gain]})
    return {"path":path,"exact":list(map(str,exact)),"scale":list(map(str,scales)),"observed":list(map(str,q)),
            "raw_sse":str(norm2(baseline)),"budget_unit":str(budget_unit),"mask":mask,"menus":menus}


def inputs(item):
    with zipfile.ZipFile(archive_path(item["weights"])) as archive:
        _,channels = read_array(archive,"channel_indices","<i8")
        _,outputs = read_array(archive,"output_indices","<i8")
        _,weights = read_array(archive,"spatial8_codes","<i2")
        _,steps = read_array(archive,"spatial8_steps","<f4")
    with zipfile.ZipFile(archive_path(item["capture"])) as archive:
        shape,data = read_array(archive,"patches","<f4")
        refshape,reference = read_array(archive,"reference_fp64","<f8")
    assert len(channels) == len(outputs) == len(steps) == 1024 and len(weights) == 16*1024
    assert refshape[0] == shape[0] and refshape[-2:] == (4,4)
    return channels,outputs,weights,steps,shape,data,refshape,reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    spec = load_protocol()
    names = lineages(spec)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"cases.jsonl").open("w") as stream:
        for item in spec["archives"]:
            channels,outputs,weights,steps,shape,data,refshape,reference = inputs(item)
            for patch in spec["patches"]:
                raw,divisor = tile_units(data,shape,patch)
                _,tiles,_ = operators((0,)*9,((0,)*4,)*4)
                ranges = all_ranges(raw,tiles)
                for slot in spec["filters"]:
                    c,o = channels[slot],outputs[slot]
                    source = [Q(v,divisor) for v in raw[c]]
                    kernel,ufour = spatial_kernel(weights,slot)
                    y,tiles,decoder = operators(kernel,ufour)
                    step = 4*Q(steps[slot]); assert step > 0
                    start = (patch*refshape[1]+o)*16
                    ref = fractions(reference[start+i] for i in (0,1,4,5))
                    for fmt,control in spec["formats"].items():
                        menu = fractions(control["positive_levels"])
                        plans = []
                        for path in spec["paths"]:
                            samples = path_observations(path,source,tiles,ranges,divisor,c,shape[1],menu,Q(control["half_max_gap"]))
                            plans.append(evaluate_path(path,source,tiles,decoder,y,kernel,ref,step,samples,spec))
                        case = {"operator":item["operator"],"layer":names[item["operator"]],"patch":patch,"slot":slot,"channel":c,"output":o,"format":fmt,"data":plans}
                        stream.write(json.dumps(case,separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()
