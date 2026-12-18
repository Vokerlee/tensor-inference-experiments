"""Finite rounded increments with the same unknown additive operand."""

from itertools import product
from math import isqrt

from contrast_operand_lowering import rnd_div


def ceil(x,y):
    return -(-x//y)


def pitch_shift(x, bits, minimum):
    return max(minimum,abs(x).bit_length()-bits)


def rounded(x, bits, minimum):
    step = 1 << pitch_shift(x,bits,minimum)
    return rnd_div(x,step)*step


def changes(offset, left, right, bits, minimum):
    """Integer interval starts where the rounding pitch changes."""
    a,b = left+offset,right+offset
    nearest = 0 if a<=0<=b else min(abs(a),abs(b))
    furthest = max(abs(a),abs(b))
    for k in range(max(bits+minimum,nearest.bit_length()-1),furthest.bit_length()):
        edge = 1 << k
        for start in (-edge+1-offset,edge-offset):
            if left<start<=right:
                yield start


def fixed_pitch(a, b, left, right, stride, p, q):
    """Evaluate coarse quantizer transitions within one translation period."""
    period = 2*max(p,q)
    stop = min(right,left+max(0,period-stride))
    coarse, offset = (p,a) if p>=q else (q,b)
    points = {left,stop}
    k = (2*(left+offset)-coarse)//(2*coarse)
    for n in range(k,k+4):
        twice = (2*n+1)*coarse-2*offset
        before = (twice//(2*stride))*stride
        for s in (before-stride,before,before+stride):
            if left<=s<=stop:
                points.add(s)
    return max(rnd_div(s+b,q)*q-rnd_div(s+a,p)*p for s in points)


def interval_increment(a, b, left, right, stride, bits, minimum):
    """Exact maximum over additive inputs in one aligned lattice interval."""
    if a==b:
        return 0
    if b<a:
        a,b = b,a
    cuts = sorted({left,right+1,*changes(a,left,right,bits,minimum),*changes(b,left,right,bits,minimum)})
    bound = 0
    for start,stop in zip(cuts,cuts[1:]):
        first,last = ceil(start,stride)*stride,(stop-1)//stride*stride
        if first>last:
            continue
        p = 1 << pitch_shift(first+a,bits,minimum)
        q = 1 << pitch_shift(first+b,bits,minimum)
        bound = max(bound,fixed_pitch(a,b,first,last,stride,p,q))
    return bound


def norm_floor(skip_energy, gated, bits, minimum):
    """Reverse triangle before the final gate-and-add rounding."""
    low,high = skip_energy
    energy = sum(x*x for x in gated)
    ls,lu = isqrt(low),isqrt(energy)
    us,uu = ceil_root(high),ceil_root(energy)
    pre = max(0,ls-uu,lu-us)
    # The usual relative rounding bound plus half a subnormal quantum.
    underflow = ceil(ceil_root(len(gated))*(1<<minimum),2)
    return max(0,pre-ceil(pre,1<<bits)-underflow)**2


def ceil_root(value):
    out = isqrt(value)
    return out+(out*out!=value)


def peak_increment(a, b, peak, bits, minimum):
    if a==b:
        return 0
    largest = peak+max(abs(a),abs(b))
    return abs(a-b)+(1 << pitch_shift(largest,bits,minimum))


def norm_constrained_charge(pairs, skip_energy, peak, bits, minimum):
    """Price the shared skip energy in an additive per-lane pitch envelope."""
    profiles = []
    for a,b in pairs:
        if a==b:
            continue
        top = max(abs(a),abs(b))
        delta = abs(a-b)
        first = pitch_shift(top,bits,minimum)
        last = pitch_shift(peak+top,bits,minimum)
        profile = [(0,(delta+(1<<first))**2)]
        for shift in range(first+1,last+1):
            minimum_amplitude = (1 << (shift+bits-1))-top
            assert 0<minimum_amplitude<=peak
            profile.append((minimum_amplitude**2,(delta+(1<<shift))**2))
        profiles.append(profile)
    if not profiles:
        return 0
    charge = sum(p[-1][1] for p in profiles)
    for price_shift in (6,8,10,12,14,16):
        dual = skip_energy + sum(max((weight<<price_shift)-energy for energy,weight in p) for p in profiles)
        charge = min(charge,ceil(dual,1<<price_shift))
    return charge


def band_increment(a, b, peak, exponent, tail, bits, minimum, precise):
    if a==b:
        return 0
    if tail:
        return peak_increment(a,b,min(peak,(1<<(exponent+1))-1),bits,minimum)
    lo = 1 << exponent
    step = 1 << pitch_shift(lo,bits,minimum)
    hi = min(peak,(lo<<1)-step)
    assert lo<=hi and lo%step==0 and hi%step==0
    if not precise:
        # A translated lattice of a single pitch needs only two parities.
        upper = 0
        for left,right in ((lo,hi),(-hi,-lo)):
            shifts = {pitch_shift(s+x,bits,minimum) for s,x in
                      ((left,a),(left,b),(right,a),(right,b))}
            crosses_zero = left+min(a,b)<=0<=right+max(a,b)
            if shifts=={step.bit_length()-1} and not crosses_zero:
                upper = max(upper,fixed_pitch(min(a,b),max(a,b),left,right,step,step,step))
            else:
                return peak_increment(a,b,hi,bits,minimum)
        return upper
    return max(interval_increment(a,b,*span,step,bits,minimum) for span in ((lo,hi),(-hi,-lo)))


def controls():
    checked = 0
    intervals = ((-32,32,1),(-32,0,2),(0,32,2),(-72,-8,4),(8,76,4),(-80,88,8),
                 (-73,91,16),(-1,1,4),(3,3,1),(-256,-145,8))
    for a,b,(lo,hi,step) in product(range(-25,26),range(-25,26),intervals):
        cases = range(ceil(lo,step)*step,hi+1,step)
        for bits in (2,3,4):
            answer = max(abs(rounded(s+a,bits,0)-rounded(s+b,bits,0)) for s in cases)
            assert interval_increment(a,b,lo,hi,step,bits,0)==answer
            checked += 1
    for skip,a,b in product(range(-48,49),range(-8,9),range(-8,9)):
        if not skip or skip!=rounded(skip,3,0):
            continue
        peak = 48
        exponent = abs(skip).bit_length()-1
        exact = abs(rounded(skip+a,3,0)-rounded(skip+b,3,0))
        cap = band_increment(a,b,peak,exponent,False,3,0,True) if exponent>=2 else peak_increment(a,b,peak,3,0)
        cheap = band_increment(a,b,peak,exponent,False,3,0,False) if exponent>=2 else peak_increment(a,b,peak,3,0)
        assert exact<=cap<=cheap
        checked += 1
    for a,b,skip in product(product(range(-5,6,2),repeat=2),product(range(-5,6,2),repeat=2),
                            product(range(-6,7,3),repeat=2)):
        energy = sum(x*x for x in skip)
        actual = sum((rounded(s+x,3,0)-rounded(s+y,3,0))**2 for s,x,y in zip(skip,a,b,strict=True))
        bound = norm_constrained_charge(tuple(zip(a,b,strict=True)),energy,6,3,0)
        assert actual<=bound<=sum(peak_increment(x,y,6,3,0)**2 for x,y in zip(a,b,strict=True))
        checked += 1
    return checked
