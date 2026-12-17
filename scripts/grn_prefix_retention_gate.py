"""Commit captured GRN chunks only when a whole-map certificate survives fallback."""

import argparse
import gzip
import itertools
import json
from math import fsum, sqrt
from pathlib import Path

from grn_signed_statistic_update import (
    EPS, K, SPATIAL, add, magnitude, mul, norm_lower, norm_upper, outward,
    point, root, source_data, sub, sum_bounds,
)
from shared_shift_precision_gate import covering_quantize, groups
from fractions import Fraction as F


HEIGHT = 32
DIVISORS = (16, 32, 64)
CAPACITY = 2 * 1024**2


def zeros():
    return [0] * K


def merge(a, b):
    return [x+y for x,y in zip(a,b,strict=True)]


def capture(source,unit):
    """Source-owned statistics and candidate summaries, with no GRN output."""
    data = []
    shift = unit.numerator.bit_length()-unit.denominator.bit_length()
    for frame in range(0, SPATIAL, HEIGHT):
        size = min(HEIGHT, SPATIAL-frame)
        energy, signed = zeros(), zeros()
        actions = {bits: (zeros(), zeros()) for bits in (4,8)}
        escapes = 0
        for p in range(frame, frame+size):
            x = source[p*K:(p+1)*K]
            for i,a in enumerate(x):
                energy[i] += a*a
                signed[i] += a
            for cell in groups(x,32):
                codes = [max(0,abs(v).bit_length()+shift+126) if v else 0 for v in cell]
                top = max(codes)
                escapes += sum(0 < word <= top-14 for word in codes)
            for bits,(difference,residual_energy) in actions.items():
                q = [v for panel in groups(x, 256) for v in covering_quantize(panel,bits)]
                for i,(a,b) in enumerate(zip(x,q,strict=True)):
                    e = b-a
                    difference[i] += e*(2*a+e)
                    residual_energy[i] += e*e
        data.append(dict(size=size, energy=energy, signed=signed, actions=actions, escapes=escapes))
    return data


def quadratic_min(a,b,c, interval):
    lo,hi = interval
    value = max(lo, min(hi, -b/(2*a))) if a else (lo if b >= 0 else hi)
    return a*value**2+b*value+c


def reference_floor(energy, signed, size, beta, gains, unit):
    return sum(quadratic_min(a*unit**2, 2*b*v*unit, size*v*v, gain)
               for a,b,v,gain in zip(energy,signed,beta,gains,strict=True))


def gains_from_energy(energy, gamma, unit):
    norms = [root(a,unit) for a in energy]
    denominator = add(mul(sum_bounds(norms),point(F(1,K))),point(EPS))
    out = []
    for n,g in zip(norms,gamma,strict=True):
        ratio = (n[0]/denominator[1], n[1]/denominator[0])
        out.append(outward(add(point(F(1)),mul(point(g),ratio))))
    return out


def unknown_gains(gamma):
    return [(min(F(1),1+K*g), max(F(1),1+K*g)) for g in gamma]


def freeze_unknown(residual, gamma, unit):
    """Worst numerator error over the shared GRN normalization simplex."""
    vertex_change = max(a*((1+K*g)**2-1) for a,g in zip(residual,gamma,strict=True))
    return (sum(residual)+max(0,vertex_change))*unit**2


def quadratic_max(a,b,c,upper):
    vertex = max(0,min(upper,-b/(2*a))) if a < 0 else None
    if vertex is not None:
        return a*vertex**2+b*vertex+c
    return max(c,a*upper**2+b*upper+c)


def simplex_upper(quadratics, extent):
    """Bound the maximum sum of separable quadratics on a simplex."""
    convex = [a*extent+b for a,b,_ in quadratics if a >= 0]
    trial = {0,max(0,max(convex,default=0)),max(0,max(b for _,b,_ in quadratics))}
    return min(lam*extent + sum(quadratic_max(a,b-lam,c,extent) for a,b,c in quadratics)
               for lam in trial)


def joint_gap(energy,signed,residual,size,unit,gamma,beta,divisor):
    """Keep the same gain in the encoding error and reference anchor."""
    quadratics = []
    for s,x,r,g,z in zip(energy,signed,residual,gamma,beta,strict=True):
        a = (r*divisor**2-s)*unit**2
        b = -2*x*z*unit
        c = -size*z*z
        quadratics.append((a*g*g,(2*a+b)*g,a+b+c))
    return simplex_upper(quadratics,K)


def recomputed_unknown(energy, change, residual, gamma, unit):
    old = [root(a,unit) for a in energy]
    new = [root(a+d,unit) for a,d in zip(energy,change,strict=True)]
    minimum = sum(n[0] for n in new)/K+EPS
    mean_l,mean_u = F(0),F(0)
    local_energy = F(0)
    for a,d,g,x,q in zip(energy,change,gamma,old,new,strict=True):
        if not d:
            continue
        radius = abs(d)*unit**2/(x[0]+q[0])
        if d > 0:
            mean_u += radius
        else:
            mean_l -= radius
        # h/(g+h) is at most 1/2 for a nonpositive energy change.
        local_energy += (g*d*unit**2/minimum*(1 if d > 0 else F(1,2)))**2
    shared = max(map(abs,gamma))*K*magnitude((mean_l,mean_u))
    return (norm_upper(freeze_unknown(residual,gamma,unit)) + norm_upper(local_energy) + shared)**2


def summary_bound(total, change, residual, original_gain, gamma, unit, mode):
    if mode == "freeze":
        return sum(a*unit**2*magnitude(g)**2 for a,g in zip(residual,original_gain,strict=True))
    trial_gain = gains_from_energy(merge(total,change),gamma,unit)
    aggregate = F(0)
    for s,t,r,g,h in zip(total,change,residual,original_gain,trial_gain,strict=True):
        shift = sub(h,g)
        modulation = (s+t)*magnitude(shift)**2
        local = r*magnitude(g)**2
        cross = F(t+r)*mul(g,shift)[int(t+r>=0)]
        aggregate += local+modulation+cross
    assert aggregate >= 0
    return aggregate*unit**2


def quant_width(bits,size):
    return K*size*2 if bits==16 else ((K*bits)//8 + 8)*size


def stream_policy(chunks,total,signed,wide_gain,unit,gamma,beta,divisor,information,mode,menu):
    current, linear, change, residual = zeros(),zeros(),zeros(),zeros()
    full_floor = reference_floor(total,signed,SPATIAL,beta,wide_gain,unit)
    envelope = unknown_gains(gamma)
    used = scratch_peak = last_bound = count = 0
    choices = []
    for col in chunks:
        width = col["size"]
        count += width
        current = merge(current,col["energy"])
        linear = merge(linear,col["signed"])
        floor = (full_floor if information=="summary" else
                 reference_floor(current,linear,count,beta,envelope,unit) if information=="stream" else 0)
        picked = 16
        for bits in menu:
            d,e = col["actions"][bits]
            proposed_d,proposed_e = merge(change,d),merge(residual,e)
            if information=="summary":
                upper = summary_bound(total,proposed_d,proposed_e,wide_gain,gamma,unit,mode)
            elif information=="joint":
                upper = joint_gap(current,linear,proposed_e,count,unit,gamma,beta,divisor)
            elif mode=="freeze":
                upper = freeze_unknown(proposed_e,gamma,unit)
            else:
                upper = recomputed_unknown(current,proposed_d,proposed_e,gamma,unit)
            if (upper <= 0 if information=="joint" else upper*divisor**2 <= floor):
                change,residual = proposed_d,proposed_e
                last_bound = upper
                picked = bits
                break
        # The old rows remain in their committed format. Price one raw chunk
        # and a trial compact chunk even if the eventual decision stays wide.
        scratch_peak = max(scratch_peak,used + quant_width(16,width)
                           + quant_width(max(menu),width))
        used += quant_width(picked,width)
        choices.append(picked)
    return dict(bits=choices, storage=used, scratch_peak=scratch_peak,
                final_bound=None if information=="joint" else float(last_bound),
                final_gap=float(last_bound) if information=="joint" else None),change,residual


def audit_chunks(source,chunks):
    results = []
    p = 0
    for block in chunks:
        original,signed = zeros(),zeros()
        actions = {bits: (zeros(), zeros()) for bits in (4,8)}
        for _ in range(block["size"]):
            x = source[p*K:(p+1)*K]
            for i,a in enumerate(x):
                original[i] += a*a
                signed[i] += a
            for bits,(encoded,errors) in actions.items():
                q = [v for panel in groups(x,256) for v in covering_quantize(panel,bits)]
                for i,(a,b) in enumerate(zip(x,q,strict=True)):
                    encoded[i] += b*b
                    errors[i] += (b-a)**2
            p += 1
        assert original == block["energy"]
        assert signed == block["signed"]
        for bits,(q,e) in actions.items():
            assert (sub_vector(q,original),e) == block["actions"][bits]
        results.append({**actions, 16: (original, zeros())})
    assert p == SPATIAL
    return results


def sub_vector(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]


def audit_final(checked,policy,total,signed,change,residual,unit,gamma,beta,divisor,mode):
    encoded,errors = zeros(),zeros()
    for block,bits in zip(checked,policy["bits"],strict=True):
        q,e = block[bits]
        encoded,errors = merge(encoded,q),merge(errors,e)
    assert encoded==merge(total,change) and errors==residual
    bounds = gains_from_energy(total,gamma,unit)
    proof = summary_bound(total,change,residual,bounds,gamma,unit,mode)
    anchor = reference_floor(total,signed,SPATIAL,beta,bounds,unit)
    assert proof*divisor**2 <= anchor
    old = [sqrt(a)*float(unit) for a in total]
    new = [sqrt(a)*float(unit) for a in encoded]
    u,v = fsum(old)/K+float(EPS),fsum(new)/K+float(EPS)
    g = [1+float(w)*a/u for w,a in zip(gamma,old,strict=True)]
    h = g if mode=="freeze" else [1+float(w)*a/v for w,a in zip(gamma,new,strict=True)]
    scale = float(unit**2)
    numerator = fsum((a*r*r + b*(s-r)**2 + (t+a)*r*(s-r))*scale
                     for a,b,t,r,s in zip(errors,encoded,change,g,h,strict=True))
    denominator = fsum(s*r*r*scale + 2*z*r*float(w*unit) + SPATIAL*float(w*w)
                       for s,z,r,w in zip(total,signed,g,beta,strict=True))
    assert numerator >= -1e-12
    assert denominator > 0 and numerator*divisor**2 <= denominator*(1+1e-12)
    return dict(relative=float(sqrt(max(0,numerator)/denominator)), final_certificate=float(proof))


def memory_trace(chunks,bits,lossless=False):
    used = scratch = 0
    for block,format_ in zip(chunks,bits,strict=True):
        size = block["size"]
        baseline = (3*K*size//2 + 6*K*size//32 + 4 + block["escapes"]
                    if lossless else quant_width(16,size))
        payload = baseline if format_==16 else quant_width(format_,size)
        # Stage a fresh raw chunk and its candidate representation.
        scratch = max(scratch,used + quant_width(16,size)
                      + (max(baseline,quant_width(8,size)) if lossless else quant_width(8,size)))
        used += payload
    return dict(storage=used,scratch_peak=scratch,within=scratch <= CAPACITY)


def budget_baselines(chunks,checked,total,signed,unit,gamma,beta,wide_gain,divisor):
    """Uniform-size INT8 candidates, frozen gain, two advance-budget controls."""
    assert all(c["size"]==HEIGHT for c in chunks)
    budget = reference_floor(total,signed,SPATIAL,beta,wide_gain,unit)/divisor**2
    costs = [summary_bound(total,c["actions"][8][0],c["actions"][8][1],
                           wide_gain,gamma,unit,"freeze") for c in chunks]
    saved = quant_width(16,HEIGHT)-quant_width(8,HEIGHT)
    scratch = quant_width(16,HEIGHT)+quant_width(8,HEIGHT)
    needed = max(1,-(-(quant_width(16,SPATIAL)+scratch-CAPACITY)//saved))
    minimum = []
    used = 0
    for j in sorted(range(len(chunks)), key=lambda k: (costs[k],k)):
        if used+costs[j] > budget:
            break
        used += costs[j]
        minimum.append(j)
    allocations = [i for i,value in enumerate(costs) if value <= budget/needed][:needed]
    report = {}
    for name,picks in (("cost_order",minimum),("fixed_reserve",allocations)):
        selected = set(picks)
        flags = [8 if j in selected else 16 for j in range(len(chunks))]
        differences = zeros()
        error = zeros()
        for j in picks:
            d,e = chunks[j]["actions"][8]
            differences = merge(differences,d)
            error = merge(error,e)
        what = audit_final(checked,dict(bits=flags),total,signed,differences,error,
                           unit,gamma,beta,divisor,"freeze")
        report[name] = dict(selected=picks,candidate_count=len(picks),
                            **memory_trace(chunks,flags),**what)
    return dict(divisor=divisor,goal_chunks=needed,**report)


def controls():
    gamma = [F(-1,4),F(1,16),F(-1,32)] + [F(0)]*(K-3)
    residual = [31,6,9]+zeros()[3:]
    energy = [459,39,69]+zeros()[3:]
    changes = [9,-3,6]+zeros()[3:]
    universal = recomputed_unknown(energy,changes,residual,gamma,F(1))
    freeze = freeze_unknown(residual,gamma,F(1))
    checked = 0
    for p,q,r in itertools.product((0,1,16,128),repeat=3):
        final = merge(energy,[p,q,r]+zeros()[3:])
        gains = gains_from_energy(final,gamma,F(1))
        assert summary_bound(final,changes,residual,gains,gamma,F(1),"recompute") <= universal
        assert summary_bound(final,changes,residual,gains,gamma,F(1),"freeze") <= freeze
        checked += 2
    quadratics = [(F(-1),F(4),F(-2)),(F(1),F(-2),F(-1)),(F(0),F(3,2),F(1))]
    upper = simplex_upper(quadratics,2)
    for n in itertools.product(range(17),repeat=3):
        if sum(n) <= 16:
            point = [F(x,8) for x in n]
            assert sum(a*t*t+b*t+c for (a,b,c),t in zip(quadratics,point,strict=True)) <= upper
            checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block",type=int,choices=range(3),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    checks = controls()
    data,unit,_,_,gamma,beta,inputs = source_data(args.block)
    chunks = capture(data,unit)
    verified_chunks = audit_chunks(data,chunks)
    total = [sum(v) for v in zip(*(r["energy"] for r in chunks),strict=True)]
    signed = [sum(v) for v in zip(*(r["signed"] for r in chunks),strict=True)]
    wide_gain = gains_from_energy(total,gamma,unit)
    results = []
    variants = [("stream","freeze"),("stream","recompute"),
                ("summary","freeze"),("summary","recompute"),("joint","freeze")]
    for divisor,(information,mode),menu in itertools.product(DIVISORS,variants,((8,),(4,8))):
        result,changes,errors = stream_policy(chunks,total,signed,wide_gain,unit,gamma,
                                              beta,divisor,information,mode,menu)
        verified = audit_final(verified_chunks,result,total,signed,changes,errors,
                               unit,gamma,beta,divisor,mode)
        wide_codec = memory_trace(chunks,result["bits"],True)
        results.append(dict(divisor=divisor,info=information,mode=mode,menu=menu,
                            lossless_fallback=wide_codec,**result,**verified))
    base = [budget_baselines(chunks,verified_chunks,total,signed,unit,gamma,beta,wide_gain,k)
            for k in DIVISORS]
    all_wide = memory_trace(chunks,[16]*len(chunks),True)
    args.output.mkdir(parents=True,exist_ok=True)
    payload = dict(block=args.block,checks=checks,inputs=inputs,capacity=CAPACITY,results=results,
                   lossless=all_wide,allocation=base)
    (args.output/f"block-{args.block}.json.gz").write_bytes(
        gzip.compress(json.dumps(payload,allow_nan=False).encode(),mtime=0)
    )
    print(args.block,len(results),checks,flush=True)


if __name__=="__main__":
    main()
