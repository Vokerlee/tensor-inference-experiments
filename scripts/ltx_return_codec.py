"""Finite carriers at the three interfaces of a separable Winograd inverse."""

from bisect import bisect_left
from itertools import product
from math import frexp, ldexp

from dyadic_activation_codebook import E4M3FN
from inverse_state_schedule import AXIS, evaluate, expression, f32
from ltx_inverse_precision_state import bf16


CODECS = {'fp32':512, 'bf16':256, 'int12':194, 'int10':162, 'int8':130, 'e4m3':130}
CUTS = {'direct':4, 'planes':16, 'half':8, 'spatial':4}


def cover(peak, limit):
    shift = frexp(peak)[1] - int(limit).bit_length()
    if ldexp(float(limit),shift)<peak:
        shift += 1
    return shift


def codec(values, name):
    if name=='fp32':
        return list(values)
    if name=='bf16':
        return list(map(bf16,values))
    peak = max(map(abs,values))
    if not peak:
        return list(values)
    levels = E4M3FN.codes if name=='e4m3' else None
    limit = levels[-1] if levels is not None else (1<<(int(name[3:])-1))-1
    scale = cover(peak,limit)
    if levels is None:
        return [f32(ldexp(round(ldexp(v,-scale)),scale)) for v in values]
    result = []
    for value in values:
        magnitude = ldexp(abs(value),-scale)
        k = bisect_left(levels,magnitude)
        left = max(0,k-1)
        low,high = magnitude-levels[left],levels[k]-magnitude
        choice = k if high<low or high==low and k%2==0 else left
        decoded = f32(ldexp(float(levels[choice]),scale))
        result.append(-decoded if value<0 else decoded)
    return result


def passes(rows):
    a,b,c,d = rows
    return ([f32(f32(x+y)+z) for x,y,z in zip(a,b,c,strict=True)],
            [f32(f32(x-y)-z) for x,y,z in zip(b,c,d,strict=True)])


def horizontal(planes):
    return [result for i in range(0,16,4) for result in passes(planes[i:i+4])]


def vertical(half):
    left,right = [passes(half[i::2]) for i in range(2)]
    return [left[0],right[0],left[1],right[1]]


def spatial(half,bias):
    return [[f32(x+b) for x,b in zip(row,bias,strict=True)] for row in vertical(half)]


def reconstructed(planes, half, full, direct, bias, cut, name):
    if cut=='planes':
        return spatial(horizontal([codec(row,name) for row in planes]),bias)
    if cut=='half':
        return spatial([codec(row,name) for row in half],bias)
    return [codec(row,name) for row in (direct if cut=='direct' else full)]


def controls():
    checked = 0
    program = expression('horizontal')
    for values in product((0.,1.,-1.,2.**24,-2.**24),repeat=4):
        planes = [values[(2*i+j*i+j)%4] for i,j in product(range(4),repeat=2)]
        result = spatial(horizontal([[v] for v in planes]),[0.])
        assert tuple(v[0] for v in result)==evaluate(planes,*program)
        checked += 1
    for i in range(16):
        entries = [[float(i==j)] for j in range(16)]
        expected = [AXIS[y][i//4]*AXIS[x][i%4] for y,x in product(range(2),repeat=2)]
        numerator = [row[0] for row in spatial(horizontal(entries),[0.])]
        assert numerator==expected
        checked += 1
    for power in (-23,-1,0,9):
        scale = 2.0**power
        for direction in (-1,1):
            values = [direction*scale*x for x in (0,1.0625,1.1875,448)]
            assert codec(values,'e4m3') == [direction*scale*x for x in (0,1,1.25,448)]
            assert codec(values,'fp32')==values
            checked += 1
    for bits in (8,10,12):
        bound = (1 << (bits-1))-1
        assert codec([bound,0.5,1.5,-1.5,-bound],f'int{bits}')==[bound,0,2,-2,-bound]
        checked += 1
    return checked
