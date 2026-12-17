"""Exact BF16 re-encoding and finite observation words for a protected head."""

from math import floor, frexp, ldexp

import numpy as np

from contrast_operand_lowering import cover, rnd_div, source_terms
from coupled_cell_reflection import native_value
from dyadic_activation_codebook import E4M3FN
from quantizer_cell_support import signed_cell


BITS = (4,6,8,10,12,16)
STEPS = (1.,.875,.75,.625,.5,.375,.25,.125)
PACKET = 256


def nearest_bf16_units(value, unit):
    """Round a binary64 value expressed in original dyadic integer units."""
    top,bottom = float(value).as_integer_ratio()
    if not top:
        return 0
    binade = abs(top).bit_length() - bottom.bit_length()
    if (abs(top)<<max(0,-binade)) < (bottom<<max(0,binade)):
        binade -= 1
    step = max(0,binade-7,-133-unit)
    rounded = rnd_div(top,bottom<<step)<<step
    assert native_value(rounded,unit)
    return rounded


def spans(width):
    return tuple((start,min(start+PACKET,width)) for start in range(0,width,PACKET))


def range_constraints(rows):
    anchor = set()
    bounds = []
    for row in rows:
        each = []
        for lo,hi in spans(len(row)):
            a,b = min(row[lo:hi]),max(row[lo:hi])
            anchor.update((row.index(a,lo,hi),row.index(b,lo,hi)))
            each.append((a,b))
        bounds.append(tuple(each))
    return bounds,anchor


def terms_at(route, frames):
    implementation = "winograd" if route == "winograd" else "filter-difference"
    return tuple(value for row in source_terms(implementation,frames) for value in row)


def original_cells(raw, fmt):
    packets = spans(len(raw))
    if fmt=="int8":
        shifts = tuple(cover(raw[first:last],8) for first,last in packets)
        codes = tuple(rnd_div(x,1<<shift)<<shift for (first,last),shift in zip(packets,shifts,strict=True)
                      for x in raw[first:last])
        lattice = 0
        lo,hi = signed_cell(raw,codes,8,packets,(1,)*len(raw),False)
    else:
        codes,lattice,shifts = E4M3FN.packet_row(raw,packets)
        lo,hi = E4M3FN.signed_cells(tuple(x<<lattice for x in raw),codes,packets,
                                    (1,)*len(raw),lattice)
    return codes,lattice,shifts,tuple(lo),tuple(hi)


def compatible_native(original, raw_terms, goal, fraction, route, fmt, unit, cells):
    """Round raw frames, reverting loci that violate any fixed packet condition."""
    widths = len(original[0])
    constrained = tuple(tuple(raw_terms[i:i+widths]) for i in range(0,len(raw_terms),widths))
    frames_bounds,frames_locked = range_constraints(original)
    operand_bounds,operand_locked = range_constraints(constrained)
    fixed = frames_locked|operand_locked
    changed = tuple(tuple(x if i in fixed else nearest_bf16_units(x+fraction*(y-x),unit)
                          for i,(x,y) in enumerate(zip(frame,target,strict=True)))
                    for frame,target in zip(original,goal,strict=True))
    invalid = set()
    for frames, ranges in zip(changed,frames_bounds,strict=True):
        for i,value in enumerate(frames):
            lo,hi = ranges[i//PACKET]
            if not lo<=value<=hi:
                invalid.add(i)
    operand = terms_at(route,changed)
    code,lattice,_,low,high = cells
    for i,(value,q) in enumerate(zip(operand,code,strict=True)):
        piece,loc = divmod(i,widths)
        lo,hi = operand_bounds[piece][loc//PACKET]
        delta = q-(value<<lattice)
        if not (lo<=value<=hi and low[i]<=delta<=high[i]):
            invalid.add(loc)
    legal = tuple(tuple(old if i in invalid else new for i,(old,new) in enumerate(zip(before,after,strict=True)))
                  for before,after in zip(original,changed,strict=True))
    result = terms_at(route,legal)
    assert range_constraints(legal)[0] == frames_bounds
    framed_result = tuple(tuple(result[i:i+widths]) for i in range(0,len(result),widths))
    assert range_constraints(framed_result)[0] == operand_bounds
    reconstructed,sub,shifts,_,_ = original_cells(result,fmt)
    assert (reconstructed,sub,shifts) == cells[:3]
    if fmt=="e4m3":
        assert all((before<0)==(after<0) for q,before,after in zip(code,raw_terms,result,strict=True) if not q)
    edits = sum(a!=b for before,after in zip(original,legal,strict=True) for a,b in zip(before,after,strict=True))
    return legal,result,edits,len(invalid)


def unsigned_tag(value,bits):
    """Exponent and leading bits of a positive statistic."""
    mantissa,exponent = frexp(value)
    return exponent,floor(ldexp(mantissa,bits))


def observer_message(head, residual, projection, bits):
    energy = float(residual@residual)
    floor_square = float(head@head)+2*len(head)*1e-8
    energy_tag = unsigned_tag(energy,bits)
    exponent = -(-energy_tag[0]//2)-bits
    step = ldexp(1.,exponent)
    bins = tuple(map(int,np.floor(projection/step)))
    return (energy_tag,unsigned_tag(floor_square,bits),bins), (np.asarray(bins,dtype=float)+.5)*step


def controls():
    checked = 0
    for exponent in (-133,-126,-93,-24,-8,0):
        for value in (0.,.125,.5,1.5,2.5,255.49,255.5,256.5,257.,258.,-257.,-3.5,4096.25):
            actual = nearest_bf16_units(value,exponent)
            assert native_value(actual,exponent)
            for displacement in (-32,-8,-4,-2,-1,0,1,2,4,8,32):
                other = actual+displacement
                if native_value(other,exponent):
                    assert abs(value-actual) <= abs(value-other)
            checked += 1
    assert nearest_bf16_units(257.,-8)==256 and nearest_bf16_units(259.,-8)==260
    observed = np.asarray((-0.013,.028,.002))
    raw = np.asarray((.1,.2))
    wide = np.asarray((.6,.8))
    for bits in BITS:
        a,decoded = observer_message(wide,raw,observed,bits)
        b,_ = observer_message(wide.copy(),raw.copy(),observed.copy(),bits)
        assert a==b
        assert np.all(np.abs(decoded-observed)<=ldexp(1.,-(-a[0][0]//2)-bits-1)+1e-14)
        checked += 1
    return checked+2


def spectral_box_upper(message, decoder, eigen, bits, probe_error=None):
    """Output energy envelope from one finite metadata word.

    The coordinates use exact leading singular vectors in this
    diagnostic, so measured correction error and unresolved output
    error occupy orthogonal receiving subspaces.
    """
    energy_tag,head_tag,bins = message
    energy_exponent,energy_mantissa = energy_tag
    exponent = -(-energy_exponent//2)-bits
    step = ldexp(1.,exponent)
    energy_upper = ldexp(energy_mantissa+1,energy_exponent-bits)
    floor_square = ldexp(head_tag[1],head_tag[0]-bits)
    lower = np.asarray(bins,dtype=float)*step
    upper = lower+step
    if probe_error is not None:
        uncertainty=probe_error*np.sqrt(energy_upper)
        lower-=uncertainty
        upper+=uncertainty
    tail = eigen[len(bins)]
    end_low = eigen[:len(bins)]*np.square(lower-decoder)-tail*np.square(lower)
    end_high = eigen[:len(bins)]*np.square(upper-decoder)-tail*np.square(upper)
    envelope = max(0.,float(tail*energy_upper+np.sum(np.maximum(end_low,end_high))))
    return envelope,floor_square


def prepare_integer_probes(basis):
    """Prepare fixed signed INT8 coefficients with one dyadic scale per probe."""
    peak=np.max(np.abs(basis),axis=0)
    exponents=np.ceil(np.log2(peak/127)).astype(int)
    step=np.ldexp(np.ones(len(peak)),exponents)
    coefficients=np.rint(basis/step).astype(np.int64)
    assert np.max(np.abs(coefficients))<=127
    error=np.linalg.norm(basis-coefficients*step,axis=0)
    return coefficients,step,error


def integer_projections(prepared,codes,operand,lattice,unit):
    """Sum source-probe products exactly in integer arithmetic before scaling."""
    coefficients,step,_ = prepared
    residual = tuple(q-(x<<lattice) for q,x in zip(codes,operand,strict=True))
    absolute_sum = int(np.max(np.sum(np.abs(coefficients),axis=0)))
    limit = max(map(abs,residual))*max(1,absolute_sum)
    if limit < 1<<63:
        sums = np.asarray(residual,dtype=np.int64)@coefficients
    else:
        sums = np.asarray(residual,dtype=object)@coefficients.astype(object)
    return np.asarray(sums,dtype=float)*step/(unit*(1<<lattice))
