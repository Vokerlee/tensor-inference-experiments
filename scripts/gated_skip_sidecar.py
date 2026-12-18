"""Small outward skip descriptors for a diagonal gate and additive residual."""

from itertools import product
from math import isqrt


SIDECARS = (('norm1',1,False),('norm4',4,False),('signed4',4,True))


def outward(value, bits=15):
    """Cover an integer by a signed mantissa and a signed binary exponent."""
    shift = max(0,abs(value).bit_length()-bits)
    mantissa = value >> shift
    assert -32768<=mantissa<=32767 and shift<32768
    floor = mantissa << shift
    ceiling = floor if value==floor else (mantissa+1) << shift
    return floor,ceiling


def ceil_sqrt(value):
    floor = isqrt(value)
    return floor + (floor*floor != value)


def square(box):
    a,b = box
    return max(0,a,-b)**2, max(abs(a),abs(b))**2


def norm_separation(left, right):
    low_a,high_a = left
    low_b,high_b = right
    return max(0,isqrt(low_a)-ceil_sqrt(high_b),isqrt(low_b)-ceil_sqrt(high_a))


def lower_signal(skip, gated, groups, signed):
    """An orientation-independent lower bound using group energies and sums."""
    assert len(skip)==len(gated) and len(skip)%groups==0
    width = len(skip)//groups
    lower = 0
    for start in range(0,len(skip),width):
        a,b = skip[start:start+width], gated[start:start+width]
        ea = outward(sum(v*v for v in a))
        eb = sum(v*v for v in b)
        if not signed:
            lower += norm_separation(ea,(eb,eb))**2
            continue
        pa = outward(sum(a))
        pb = sum(b)
        pa_sq = square(pa)
        hidden_a = max(0,width*ea[0]-pa_sq[1]),max(0,width*ea[1]-pa_sq[0])
        hidden_b = width*eb-pb*pb
        residual = norm_separation(hidden_a,(hidden_b,hidden_b))
        visible = square((pa[0]+pb,pa[1]+pb))[0]
        lower += (visible+residual*residual)//width
    return lower


def controls():
    checked = 0
    for a,b in product(product(range(-1,2),repeat=4),repeat=2):
        actual = sum((x+y)**2 for x,y in zip(a,b,strict=True))
        for groups in (1,2,4):
            for signed in (False,True):
                assert lower_signal(a,b,groups,signed)<=actual
                checked += 1
    for value in (0,-1,1,1<<200,-(1<<200),3<<200, (1<<200)-1, -((1<<200)-1)):
        lo,hi = outward(value)
        assert lo<=value<=hi
        checked += 1
    return checked
