"""Measure when shared errors weaken across matched normalized decoder contrasts."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from math import cos, fsum, hypot, isclose, sin, sqrt
from pathlib import Path

from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES
from ltx_norm2_lowering_comparison import EPSILON, load_norm_operator, norm_sources
from normalized_contrast_bound import (Region, contrast_guard, difference, dot, hessian_norm, jacobian_gap, norm,
                                       normalize, silu, single_scale_contrast)
from normalized_receiver_bounds import rms_energy_bounds


FACTORS = (1., 1.25, 2.)
DIVISORS = (32, 64, 128, 192, 256)


def controls():
    checked = 0
    epsilon = 1/16
    for radius in (0., .1, .2, 1., 5., 30.):
        x = (radius,0.)
        cap = hessian_norm(x,epsilon)
        samples = []
        # Explicit second directional derivative of the independently
        # normalized (x + t*v), checked against the exact operator norm.
        length = sqrt(dot(x,x)+len(x)*epsilon)
        n_scale = sqrt(len(x))
        step = 1e-4
        for i in range(1025):
            angle = i*6.283185307179586/1024
            v = (cos(angle),sin(angle))
            p = dot(x,v)
            h = tuple(n_scale*(-2*p*w/length**3 - a/length**3 + 3*a*p*p/length**5)
                      for a,w in zip(x,v,strict=True))
            assert norm(h) <= cap+1e-13
            samples.append(norm(h))
            if i % 128 == 0:
                u,center,d = [normalize(tuple(a+k*w for a,w in zip(x,v,strict=True)),epsilon)
                              for k in (step,0.,-step)]
                numerical = tuple((hi-2*mid+lo)/step**2 for hi,mid,lo in zip(u,center,d,strict=True))
                assert norm(difference(h,numerical)) < 1e-5
            checked += 1
        assert isclose(max(samples),cap,rel_tol=4e-5,abs_tol=1e-13)

    for x0,x1,e0,e1 in product(((0.,0.),(.25,0.),(1.,-.5),(-1.,1.)),repeat=4):
        y0,y1 = (tuple(x+e for x,e in zip(a,b,strict=True)) for a,b in ((x0,e0),(x1,e1)))
        r = Region.from_outputs(y0,y1,epsilon)
        truth = norm(difference(
            difference(normalize(x0,epsilon),normalize(x1,epsilon)),
            difference(normalize(y0,epsilon),normalize(y1,epsilon))))
        left,right,common,diag = error_geometry(x0,x1,y0,y1)
        assert all(bound+1e-13 >= truth for bound in r.bounds(left,right,common,diag))
        assert r.local_gap_bound(left,right,common,diag)+1e-13 >= truth
        checked += 1

    r = Region.from_outputs((1.,1.),(1.,1.),epsilon)
    separate,mixed = r.bounds(.01,.01,.01,0.)
    assert separate > 0 and mixed == 0
    r = Region.from_outputs((1.,1.),(1.,1.001),epsilon)
    separate,mixed = r.bounds(.01,.01,.01,0.)
    assert mixed < separate/500
    a,b = (1.,1.),(-1.,-1.)
    assert jacobian_gap(a,b,epsilon) == 0
    region = Region.from_outputs(a,b,epsilon)
    assert region.local_gap_bound(.01,.01,.01,0.) < region.bounds(.01,.01,.01,0.)[1]/1000

    def observed_change(step, activation):
        base = tuple(activation(normalize(v,epsilon)) for v in (a,b))
        changed = tuple(activation(normalize((v[0]+step,v[1]-step),epsilon)) for v in (a,b))
        return norm(difference(difference(*base),difference(*changed)))

    assert isclose(observed_change(.01,tuple)/observed_change(.005,tuple),4.,rel_tol=1e-3)
    assert isclose(observed_change(.01,silu)/observed_change(.005,silu),2.,rel_tol=1e-3)
    checked += 6
    for a0,a1,b0,b1 in product((-1.,0.,.5,2.),repeat=4):
        left,right = (a0,a1),(b0,b1)

        def components(v):
            x,y = v
            scale = sqrt(x*x+y*y+2*epsilon)
            return tuple(sqrt(2)*entry/scale**3 for entry in
                         (y*y+2*epsilon,-x*y,x*x+2*epsilon))

        xx,xy,yy = difference(components(left),components(right))
        explicit = abs((xx+yy)/2)+hypot((xx-yy)/2,xy)
        assert isclose(explicit,jacobian_gap(left,right,epsilon),abs_tol=1e-14)
        checked += 1
    for left,right,order in product(product(range(-3,4),repeat=2),product(range(-3,4),repeat=2),(False,True)):
        fused=single_scale_contrast(left,right,epsilon,order)
        if fused is not None:
            got,cap,_=fused
            full=difference(normalize(left,epsilon),normalize(right,epsilon))
            assert norm(difference(full,got)) <= cap+1e-14
            admitted = contrast_guard(left,right,epsilon,DIVISORS,order)
            assert all(k*norm(difference(full,got)) <= norm(full)+1e-13 for k in admitted)
            checked += 1
    return checked


def error_geometry(x0,x1,y0,y1):
    e0,e1 = difference(x0,y0),difference(x1,y1)
    mean = tuple((a+b)/2 for a,b in zip(e0,e1,strict=True))
    return norm(e0),norm(e1),norm(mean),norm(difference(e0,e1))


def contrast_evidence(x0,x1,y0,y1,epsilon,composed=False):
    normed = tuple(normalize(row,epsilon) for row in (x0,x1,y0,y1))
    if composed:
        normed = tuple(silu(row) for row in normed)
    truth = difference(*normed[:2])
    candidate = difference(*normed[2:])
    actual = norm(difference(truth,candidate))
    g = Region.from_outputs(y0,y1,epsilon,composed)
    left,right,common,differential = error_geometry(x0,x1,y0,y1)
    bounds = {}
    for factor in FACTORS:
        a,b,c,d = [v*factor*(1+1e-12) for v in (left,right,common,differential)]
        separated, mixed = g.bounds(a,b,c,d)
        independent = []
        for length, radius in ((g.left_norm,a),(g.right_norm,b)):
            sse, _ = rms_energy_bounds(length,radius,(-radius,radius),epsilon*g.channels,g.channels)
            independent.append(g.outer_slope*sqrt(sse))
        baseline = min(separated,fsum(independent))
        _, differential_only = g.bounds(a,b,(a+b)/2,d)
        _, common_only = g.bounds(a,b,c,a+b)
        local = g.local_gap_bound(a,b,c,d)
        options = dict(independent=baseline, segment=min(baseline,mixed),
                       local=min(baseline,local), shared=min(baseline,mixed,local),
                       difference_only=min(baseline,differential_only,g.local_gap_bound(a,b,(a+b)/2,d)),
                       mean_only=min(baseline,common_only,g.local_gap_bound(a,b,c,a+b)))
        assert all(cap+1e-10 >= actual for cap in options.values())
        bounds[str(factor)] = options
    fused = {}
    if not composed:
        for name,order in (("single_scale",False),("higher_order",True)):
            result = single_scale_contrast(y0,y1,epsilon,order)
            if result is None:
                fused[name] = None
                continue
            estimated,cap,imbalance = result
            introduced = norm(difference(candidate,estimated))
            assert introduced <= cap+1e-10
            passes = contrast_guard(y0,y1,epsilon,DIVISORS,order)
            assert all(k*introduced <= norm(candidate)+1e-10 for k in passes)
            fused[name] = dict(candidate=norm(estimated),cap=cap,actual=introduced,
                               total=norm(difference(truth,estimated)),imbalance=imbalance,guard=passes)
    return dict(actual=actual, reference=norm(truth), candidate=norm(candidate),
                geometry=(left,right,common,differential), bounds=bounds) | fused



def pool(edges):
    error = fsum(r["actual"]**2 for r in edges)
    reference = fsum(r["reference"]**2 for r in edges)
    candidate = sqrt(fsum(r["candidate"]**2 for r in edges))
    caps = {}
    for factor in edges[0]["bounds"]:
        caps[factor] = {}
        for mode in edges[0]["bounds"][factor]:
            bound = sqrt(fsum(r["bounds"][factor][mode]**2 for r in edges))
            caps[factor][mode] = dict(cap=bound, admissions=[k for k in DIVISORS
                                                              if candidate > (k+1)*bound+1e-10])
            assert all(error*k*k <= reference for k in caps[factor][mode]["admissions"])
    extra = {}
    for name in ("single_scale","higher_order"):
        if name not in edges[0]:
            continue
        fused = [edge[name] for edge in edges]
        hybrid = {}
        for k in DIVISORS:
            selected = [item for item in fused if item is not None and k in item["guard"]]
            hybrid[k] = len(selected)
        extra[f"{name}_hybrid"] = hybrid
        if all(item is not None for item in fused):
            cap = sqrt(fsum(item["cap"]**2 for item in fused))
            actual_fused = sqrt(fsum(item["actual"]**2 for item in fused))
            observed = sqrt(fsum(item["candidate"]**2 for item in fused))
            total = sqrt(fsum(item["total"]**2 for item in fused))
            passes = [k for k in DIVISORS if observed > (k+1)*cap+1e-10]
            assert all(actual_fused*k <= candidate for k in passes)
            final_caps = {
                factor:[k for k in DIVISORS
                        if observed > (k+1)*(cap+row["shared"]["cap"])+1e-10]
                for factor,row in caps.items()
            }
            assert all(total*k <= sqrt(reference) for entries in final_caps.values() for k in entries)
            extra[name] = dict(bound=cap,actual=actual_fused,admitted=passes,total=final_caps,
                               largest_imbalance=max(item["imbalance"] for item in fused))
    return dict(error=error, reference=reference, observed=candidate,
                actual=[k for k in DIVISORS if reference>0 and error*k*k <= reference],
                caps=caps) | extra


def study():
    archive = ARCHIVE/CAPTURE/"report.json.gz"
    packed = archive.read_bytes()
    manifest = json.loads((ARCHIVE/"index.json").read_bytes())
    original, = [r for r in manifest["files"] if r["archive"] == f"{CAPTURE}/report.json.gz"]
    assert sha256(packed).hexdigest() == original["archive_sha256"]
    report = json.loads(gzip.decompress(packed))
    identities, provenance = norm_sources(report)
    outcomes = []
    summary = Counter()
    pairs = {
        "horizontal": [(i,i+1) for i in range(32) if i%2 == 0],
        "temporal": [(i,i+16) for i in range(16)],
    }
    for operator in report["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        shape, reference,candidates = load_norm_operator(operator,identities)
        n = shape[1]
        width = 32*n
        for region in range(shape[0]):
            begin = region*width
            r = tuple(tuple(reference[begin+i:begin+width:32]) for i in range(32))
            results = {}
            for mode in SCHEMES:
                y = tuple(tuple(candidates[mode][begin+i:begin+width:32]) for i in range(32))
                results[mode] = {}
                for (axis,edges), composed in product(pairs.items(),(False,True)):
                    receiver = f"{axis}-silu" if composed else axis
                    data = [contrast_evidence(r[i],r[j],y[i],y[j],EPSILON,composed) for i,j in edges]
                    results[mode][receiver] = pool(data) | {"geometry": [edge["geometry"] for edge in data]}
                    item = results[mode][receiver]
                    summary.update(f"{mode}/{receiver}/actual/{k}" for k in item["actual"])
                    for factor, entries in item["caps"].items():
                        for policy, evidence in entries.items():
                            summary.update(f"{mode}/{receiver}/{factor}/{policy}/{k}" for k in evidence["admissions"])
            outcomes.append(dict(operator=operator["operator"], region=region, channels=n, results=results))
    assert len(outcomes) == 105 and len({r["operator"] for r in outcomes}) == 20
    return dict(records=outcomes, summary=summary, provenance=provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    result = study() | {"controls": checks}
    args.output.resolve().relative_to(Path.cwd()/"results")
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    print(f"Checked {checks} finite mathematical controls and 105 paired native LTX regions.",flush=True)


if __name__ == "__main__":
    main()
