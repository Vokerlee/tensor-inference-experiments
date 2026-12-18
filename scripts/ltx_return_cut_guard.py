"""Finite incremental error certificates for a cut of the spatial inverse."""

from itertools import product
from math import isqrt

from inverse_state_schedule import AXIS
from ltx_return_codec import CODECS, codec


DIVISORS = (128,256)
METHODS = ('norms','sketch','observed')
GROUP = 16


def on_grid(values):
    result = []
    for value in values:
        numerator,denominator = value.as_integer_ratio()
        shift = 150-denominator.bit_length()
        assert shift>=0
        result.append(numerator<<shift)
    return result


def squared(row):
    return sum(x*x for x in row)


def upper_root(value):
    out = isqrt(value)
    return out+int(out*out!=value)


def pos_support(cut, position):
    y,x = divmod(position,2)
    if cut=='planes':
        return [(4*i+j,a*b) for i,a in enumerate(AXIS[y]) for j,b in enumerate(AXIS[x]) if a*b]
    if cut=='half':
        return [(2*i+x,a) for i,a in enumerate(AXIS[y]) if a]
    return [(position,1)]


def features(row):
    lattice = on_grid(row)
    mass = squared(lattice)
    return lattice,isqrt(mass),upper_root(mass),[sum(lattice[i:i+GROUP]) for i in range(0,len(row),GROUP)]


def rounding_radius(total,lanes):
    # At most five binary32 roundings along a leaf-to-output path.
    # 2^-20 safely covers gamma_5, with a separate subnormal allowance.
    return -(-total//(1<<20))+32*upper_root(lanes)


def lower(parts,depth):
    weight = sum(p[2] for p in parts)
    norm = max((lo+hi-weight for _,lo,hi,_ in parts),default=0)
    means = [sum(v) for v in zip(*(p[-1] for p in parts),strict=True)]
    project = isqrt(squared(means)//GROUP)
    finite = rounding_radius(weight,len(parts[0][0])) if depth else 0
    return (max(0,norm-finite),max(0,norm-finite,project-finite)),finite


def signed_feature(feature,sign):
    row,lo,hi,means = feature
    return row,lo,hi,means if sign>0 else [-m for m in means]


def charges(cut,values,base,bias,decoded_outputs):
    lanes = len(values[0])
    before = [features(v) for v in values]
    add_bias = cut in ('planes','half')
    bfeat = features(bias) if add_bias else None
    supports = [pos_support(cut,p) for p in range(4)]
    base_grid = [on_grid(row) for row in base]
    reference = []
    for at,support in enumerate(supports):
        knots = [signed_feature(before[i],sign) for i,sign in support]
        if add_bias:
            knots.append(bfeat)
        energy = squared(base_grid[at])
        l,f = lower(knots,add_bias)
        assert all(n*n<=energy for n in l)
        reference.append((*l,isqrt(energy),f))
    menu = {'fp32':[(0,0)]*4}
    for name in CODECS:
        if name=='fp32':
            continue
        after = [on_grid(codec(row,name)) for row in values]
        incident = [upper_root(squared(a-b for a,b in zip(row,p[0],strict=True)))
                    for row,p in zip(after,before,strict=True)]
        after_norm = [upper_root(squared(row)) for row in after]
        charges = []
        for v,support in enumerate(supports):
            proxy = sum(incident[i] for i,_ in support)
            finite = 0
            if add_bias:
                finite = reference[v][3]+rounding_radius(sum(after_norm[i] for i,_ in support)+bfeat[2],lanes)
            trial = on_grid(decoded_outputs[name][v])
            seen = upper_root(squared(x-y for x,y in zip(trial,base_grid[v],strict=True)))
            assert seen<=proxy+finite
            charges.append((proxy+finite,seen))
        menu[name] = charges
    return reference,menu


def choose(reference,menu,count,divisor,method):
    index = METHODS.index(method)
    allowed = []
    for name,radii in menu.items():
        radius = 1 if method=='observed' else 0
        if all((divisor+1)*pair[radius]<=ref[index] for ref,pair in zip(reference,radii,strict=True)):
            allowed.append(name)
    return min(allowed,key=lambda x:(count*CODECS[x],x))
