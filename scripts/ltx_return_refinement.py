"""Reversible BF16 RNE prefix and packed suffix for finite FP32 results."""

from itertools import product
from struct import Struct

from inverse_state_schedule import FLOAT
from ltx_inverse_precision_state import bf16
from ltx_return_cut_guard import features, on_grid, pos_support, rounding_radius, squared, upper_root


U32 = Struct('<I')
U16 = Struct('<H')
RAW = 512
BASE = 256
# 2 bytes of width/offset plus 256 remainder bytes and at most 16 tie bytes.
TAIL_LIMIT = 274
# Four outward 32-bit summary words per plane vector.
WORDS = 16


def word(value):
    return U32.unpack(FLOAT.pack(value))[0]


def value(bits):
    return FLOAT.unpack(U32.pack(bits))[0]


def split(bits):
    high,low = bits >> 16,bits & 65535
    carry = low>32768 or low==32768 and high&1
    base = high+int(carry)
    if base & 0x7f80 == 0x7f80:
        raise ValueError('finite BF16 prefix required')
    return base,low,int(carry) if low==32768 else None


def merge(base,low,tie):
    if (low==32768)!=(tie is not None):
        raise ValueError('tie bit has inconsistent location')
    carry = tie if low==32768 else int(low>32768)
    return ((base-carry)<<16)|low


def pack(values,width):
    bits = 0
    for i,x in enumerate(values):
        assert 0<=x<1<<width
        bits |= x<<(i*width)
    return bits.to_bytes((len(values)*width+7)//8,'little')


def unpack(payload,width,n):
    assert len(payload)==(n*width+7)//8
    word = int.from_bytes(payload,'little')
    mask = (1<<width)-1
    assert word>>(n*width)==0
    return tuple((word>>(i*width))&mask for i in range(n))


def packet(values):
    base,low,tie = zip(*(split(word(v)) for v in values),strict=True)
    total = 0
    for x in low:
        total |= x
    shift = (total & -total).bit_length()-1 if total else 0
    width = max(low).bit_length()-shift
    ties = tuple(v for v in tie if v is not None)
    remainder = pack([v>>shift for v in low],width)
    tail = bytes((shift,width))+remainder+pack(ties,1)
    assert len(tail)<=TAIL_LIMIT
    return b''.join(U16.pack(x) for x in base),tail


def expand(base,tail=None):
    high = tuple(x for x, in U16.iter_unpack(base))
    if tail is None:
        return [value(x<<16) for x in high]
    shift,width = tail[:2]
    size = (len(high)*width+7)//8+2
    low = tuple(x<<shift for x in unpack(tail[2:size],width,len(high)))
    flags = iter(unpack(tail[size:],1,low.count(32768)))
    return [value(merge(a,b,next(flags) if b==32768 else None)) for a,b in zip(high,low,strict=True)]


def round_bound(x, upward):
    """Outward unsigned dyadic summary using a mantissa and exponent."""
    shift = max(0,x.bit_length()-15)
    step = 1<<shift
    return (-(-x//step) if upward else x//step)*step


def summary(original,narrow):
    row,lo,hi,_ = features(original)
    other = on_grid(narrow)
    error = upper_root(squared(a-b for a,b in zip(row,other,strict=True)))
    return round_bound(lo,False),round_bound(hi,True),round_bound(upper_root(squared(other)),True),round_bound(error,True)


def choose_suffix(summaries,bias,divisor,costs,verify=False):
    """Choose exact refinements for each independent horizontal column."""
    lanes = len(bias)
    _,blo,bhi,_ = features(bias)
    bounds = []
    for position in range(4):
        support = [i for i,_ in pos_support('half',position)]
        fragments = [summaries[i] for i in support]
        norms = [(a,b) for a,b,_,_ in fragments]+[(blo,bhi)]
        orig = sum(hi for _,hi in norms)
        low = max(0,max(lo+hi-orig for lo,hi in norms)-rounding_radius(orig,lanes))
        decoded = bhi+sum(max(hi,c) for _,hi,c,_ in fragments)
        allowance = rounding_radius(orig,lanes)+rounding_radius(decoded,lanes)
        bounds.append((support,low,allowance))

    def safe(position,mask):
        support,low,roundoff = bounds[position]
        error = sum(summaries[i][3] for i in support if not mask&(1<<i))
        return not error or (divisor+1)*(error+roundoff)<=low

    accepted = all(safe(pos,0) for pos in range(4))
    choice = 0
    for column in range(2):
        best = min((sum(costs[i] for i in range(column,8,2) if mask&(1<<i)),mask)
                   for mask in (sum(((k>>r)&1)<<(2*r+column) for r in range(4)) for k in range(16))
                   if safe(column,mask) and safe(2+column,mask))
        choice |= best[1]
    if verify:
        exhaustive = min((sum(cost for i,cost in enumerate(costs) if mask&(1<<i)),mask)
                         for mask in range(256) if all(safe(pos,mask) for pos in range(4)))
        assert exhaustive==(sum(cost for i,cost in enumerate(costs) if choice&(1<<i)),choice)
    return accepted,choice


def controls():
    checked = 0
    for h,r in product((0x0000,0x0001,0x0080,0x3f7f,0x3f80,0x8000,0xc101),range(65536)):
        bits = h<<16 | r
        base,low,t = split(bits)
        assert merge(base,low,t)==bits
        assert base<<16==word(bf16(value(bits)))
        checked += 1
    for sign,offset in product((0,0x80000000),(0,1,32767,32768,32769,65535)):
        data = [value(sign | ((0x3f00+i)<<16) | offset) for i in range(128)]
        base,tail = packet(data)
        assert len(base)==BASE and len(tail)<=TAIL_LIMIT
        assert list(map(word,expand(base,tail)))==list(map(word,data))
        checked += 1
    return checked
