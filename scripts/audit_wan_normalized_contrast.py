"""Check source-derived correlated error budgets for two normalized Wan outputs."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import chain
import json
from math import frexp, ldexp, sqrt
from pathlib import Path

import numpy as np

from audit_ltx_normalized_contrast import contrast_evidence
from contrast_operand_lowering import INPUT, flatten, quantize, transform
from dyadic_activation_codebook import E2M1, E4M3FN
from learned_temporal_contrast_lowering import common_shift
from learned_wan_receiver_admission import PROTOCOL, files, wan_sources, wan_weights
from normalized_contrast_bound import Region, difference, norm
from normalized_receiver_bounds import rms_energy_bounds
from paired_activation_metric import prepare


FORMATS = ("int4", "int8", "e2m1", "e4m3")
DIVISORS = (8, 16, 32, 64)
EPSILON = 1e-8


def prepared_filters(blob, outputs):
    values,_ = wan_weights(blob,outputs)
    shift = common_shift(chain.from_iterable(chain.from_iterable(values)))
    count = len(values[0][0])
    taps = len(values)//3
    planes = np.empty((3,outputs,taps*count),dtype=float)
    for plane in range(3):
        for tap in range(taps):
            for out in range(outputs):
                row = tuple(v >> shift for v in values[plane*taps+tap][out])
                assert max(map(abs,row)) <= 1 << 53
                planes[plane,out,tap*count:(tap+1)*count] = row
    exponent = frexp(float(np.max(np.abs(planes))))[1]
    return np.ldexp(planes,-exponent)


def routes(planes):
    left,center,right = planes
    zero = np.zeros_like(left)
    p0,p1,p2,p3 = 2*left,left+center+right,left-center+right,2*right
    return {
        "implicit-im2col": ((2*left,2*center,2*right,zero),(zero,2*left,2*center,2*right)),
        "temporal-winograd": ((p0,p1,p2,zero),(zero,p1,-p2,-p3)),
    }


def spectral(matrix, cache):
    maximum = float(np.max(np.abs(matrix)))
    if not maximum:
        return 0.
    key = sha256(matrix.tobytes()).hexdigest()
    negative = sha256((-matrix).tobytes()).hexdigest()
    if key not in cache:
        exponent = frexp(maximum)[1]
        bound = prepare(np.ldexp(matrix,-exponent),()).spectral_upper
        value = ldexp(sqrt(bound),exponent)
        cache[key] = cache[negative] = value
    return cache[key]


def compile_route(weights, cache):
    left,right = weights
    mean = [(a+b)/2 for a,b in zip(left,right,strict=True)]
    edge = [b-a for a,b in zip(left,right,strict=True)]
    return [tuple(spectral(x,cache) for x in group) for group in (left,right,mean,edge)]


def code_source(raw, fmt):
    spans = tuple((start,min(start+256,len(raw))) for start in range(0,len(raw),256))
    if fmt.startswith("int"):
        return tuple(v for a,b in spans for v in quantize(raw[a:b],int(fmt[3:]))),0
    codebook = E2M1 if fmt == "e2m1" else E4M3FN
    coded,exp,_ = codebook.packet_row(raw,spans)
    return coded,exp


def product_vector(weights, raw):
    return sum((matrix @ source for matrix,source in zip(weights,raw,strict=True)))


def bound_results(y, bounds, native):
    a,b,c,d = bounds
    comparison = Region.from_outputs(*y,EPSILON)
    independent,mixed = comparison.bounds(a,b,c,d)
    individual = []
    for length,radius in ((norm(y[0]),a),(norm(y[1]),b)):
        error,_ = rms_energy_bounds(length,radius,(-radius,radius),len(y[0])*EPSILON,len(y[0]))
        individual.append(sqrt(error))
    cap = min(independent,sum(individual))
    local = comparison.local_gap_bound(a,b,c,d)
    answers = dict(independent=cap,segment=min(cap,mixed),local=min(cap,local),shared=min(cap,mixed,local))
    return {key: dict(cap=value, passes=[k for k in DIVISORS
                                         if native["candidate"] > (k+1)*value+1e-10])
            for key,value in answers.items()}


def evaluate(raw, maps, caps):
    source_unit = max(1.,float(max(abs(v) for row in raw for v in row)))
    outputs = {}
    common_reference = None
    for name, weights in maps.items():
        terms = raw if name=="implicit-im2col" else transform(INPUT,raw)
        vectors = tuple(np.asarray(term,dtype=float)/source_unit for term in terms)
        x = tuple(product_vector(branch,vectors) for branch in weights)
        if common_reference is None:
            common_reference = x
        else:
            assert all(np.allclose(a,b,rtol=0.,atol=2e-10) for a,b in zip(x,common_reference,strict=True))
        results = {}
        for fmt in FORMATS:
            encoded = tuple(code_source(term,fmt) for term in terms)
            codes = tuple(np.ldexp(np.asarray(row,dtype=float),-exp)/source_unit for row,exp in encoded)
            residuals = [norm(difference(a,b)) for a,b in zip(vectors,codes,strict=True)]
            y = tuple(product_vector(branch,codes) for branch in weights)
            individual = [sum(a*b for a,b in zip(coeffs,residuals,strict=True)) for coeffs in caps[name]]
            a,b,c,d = (value*(1+1e-11) for value in individual)
            c,d = min(c,(a+b)/2),min(d,a+b)
            native = contrast_evidence(*x,*y,EPSILON)
            assert all(actual <= bound+1e-9 for actual,bound in zip(native["geometry"],(a,b,c,d),strict=True))
            measured = bound_results(y,(a,b,c,d),native)
            assert all(v["cap"]+1e-9 >= native["actual"] for v in measured.values())
            assert all(native["actual"]*k <= native["reference"] for item in measured.values() for k in item["passes"])
            results[fmt] = dict(error=native["actual"], reference=native["reference"],
                                candidate=native["candidate"], source_radii=residuals, before_norm=(a,b,c,d),
                                oracle=native["bounds"], observed=measured, true_radii=native["geometry"],
                                realized=[k for k in DIVISORS if native["reference"]>0
                                          and k*native["actual"]<=native["reference"]])
        outputs[name] = results
    return outputs


def study():
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    frozen = files(spec)
    captured = gzip.decompress(frozen[spec["capture"]+"/report.json.gz"])
    capture = json.loads(captured)
    coefficients = json.loads(gzip.decompress(frozen[spec["weights"]+"/report.json.gz"]))
    assert coefficients["capture_sha256"] == sha256(captured).hexdigest()
    records = []
    summary = Counter()
    for layer in sorted({layer for layer,_ in spec["pairs"]}):
        static = coefficients["layers"][layer]
        weights_name = spec["weights"]+"/"+static["file"]
        assert sha256(frozen[weights_name]).hexdigest() == static["sha256"]
        maps = routes(prepared_filters(frozen[weights_name],spec["outputs"]))
        cache = {}
        caps = {name:compile_route(plan,cache) for name,plan in maps.items()}
        for index,(who,call) in enumerate(spec["pairs"]):
            if layer != who:
                continue
            native = capture["calls"][call]
            path = spec["capture"]+"/"+native["arrays"]
            assert native["layer"] == static["layer"] and sha256(frozen[path]).hexdigest() == native["arrays_sha256"]
            point = spec["positions"][index % len(spec["positions"])]
            pair,where,frames = next(wan_sources(frozen[path],(point,)))
            shift = common_shift(chain.from_iterable(chain.from_iterable(frames)))
            raw = tuple(flatten(tuple(v>>shift for v in tap) for tap in frame) for frame in frames)
            outcome = evaluate(raw,maps,caps)
            for route,rows in outcome.items():
                for fmt,item in rows.items():
                    summary.update(f"{route}/{fmt}/realized/{k}" for k in item["realized"])
                    for label,row in item["observed"].items():
                        summary.update(f"{route}/{fmt}/{label}/{k}" for k in row["passes"])
            records.append(dict(call=call,layer=layer,position=where,pair=pair,results=outcome))
    assert len(records)==6
    return dict(records=records,summary=summary,protocol=sha256(protocol).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = study()
    args.output.resolve().relative_to(Path.cwd()/"results")
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    print("Checked 48 matched encoded Wan temporal contrasts with independent source-derived radii.",flush=True)


if __name__=="__main__":
    main()
