"""Outward bounds from common signed channel observations and hidden tail norms."""

from itertools import product
from math import isqrt

from audit_wan_joint_temporal_cells import EPS_DENOMINATOR, GRID, norm_squared
from wan_tail_energy import ceil_sqrt
from wan_uniform_cell import ceil


def energy(row):
    return sum(x*x for x in row)


def root_div(row, lo, hi, regularizer):
    base = EPS_DENOMINATOR * energy(row) + regularizer
    return base + EPS_DENOMINATOR*lo, base + EPS_DENOMINATOR*hi


def normalized(values, masses):
    low, high = masses
    bounds = []
    for value in values:
        numerator = EPS_DENOMINATOR * (value*GRID)**2
        a, b = isqrt(numerator//high), 1+isqrt(numerator//low)
        bounds.append((a,b) if value >= 0 else (-b,-a))
    return bounds


def contrast(masks):
    return [(b-c, d-a) for (a,c), (b,d) in zip(*masks,strict=True)]


def certificate(wide, low, hidden, denominator, dimension):
    """Project both contrast branches onto the same retained channel indices."""
    regularizer = dimension*denominator**2
    wide_visible, low_visible, hidden_errors = [], [], []
    for w,l,(ww,wl,gap) in zip(wide,low,hidden,strict=True):
        wm = root_div(w,*ww,regularizer)
        lm = root_div(l,*wl,regularizer)
        wide_visible.append(normalized(w,wm))
        low_visible.append(normalized(l,lm))
        sw = isqrt(wm[0]//EPS_DENOMINATOR)
        sl = isqrt(lm[0]//EPS_DENOMINATOR)
        if not gap and not ww[1] and not wl[1]:
            hidden_errors.append(0)
            continue
        if not min(sw,sl):
            hidden_errors.append(2*GRID)
            continue
        # The augmented norm difference is at most the full branch difference.
        shift = ceil_sqrt(energy(a-b for a,b in zip(w,l,strict=True))+gap*gap)
        maximum = max(ceil_sqrt(ceil(wm[1],EPS_DENOMINATOR))-sl,
                      ceil_sqrt(ceil(lm[1],EPS_DENOMINATOR))-sw)
        shift = min(shift,maximum)
        up_from_wide = gap*sw + shift*ceil_sqrt(ww[1])
        up_from_low = gap*sl + shift*ceil_sqrt(wl[1])
        hidden_errors.append(min(2*GRID,ceil(GRID*min(up_from_wide,up_from_low),sw*sl)))
    reference = contrast(wide_visible)
    candidate = contrast(low_visible)
    difference = [(a-d,b-c) for (a,b),(c,d) in zip(reference,candidate,strict=True)]
    upper = norm_squared(difference)[1] + sum(hidden_errors)**2
    lower = norm_squared(reference)[0]
    return upper, lower


def exact_hidden(wide, low, observed):
    hidden = []
    for w,l in zip(wide,low,strict=True):
        remaining = [i for i in range(len(w)) if i not in observed]
        ww, ll = [w[i] for i in remaining], [l[i] for i in remaining]
        a, b = energy(ww), energy(ll)
        gap = ceil_sqrt(energy(x-y for x,y in zip(ww,ll,strict=True)))
        hidden.append(((a,a),(b,b),gap))
    return hidden


def coarse_hidden(anchor, low_radii, difference_radii, observed):
    hidden = []
    for branch,a,b in zip(anchor,low_radii,difference_radii,strict=True):
        square = energy(v for i,v in enumerate(branch) if i not in observed)
        lo, hi = isqrt(square), ceil_sqrt(square)
        wide = (max(0,lo-a-b)**2,(hi+a+b)**2)
        low = (max(0,lo-a)**2,(hi+a)**2)
        hidden.append((wide,low,b))
    return hidden


def observed_pair(vectors, mask):
    return [[x for i,x in enumerate(row) if i in mask] for row in vectors]


def controls():
    from audit_wan_joint_temporal_cells import distance_squared, receive

    count = 0
    for a,b,c,d in product(product(range(-1,2),repeat=2),repeat=4):
        ref = a,b
        low = c,d
        receiver = receive(ref,100)
        candidate = receive(low,100)
        lower, _ = norm_squared(receiver)
        observed_error, _ = distance_squared(receiver,candidate)
        for mask in (set(),{0},{1},{0,1}):
            bounds = exact_hidden(ref,low,mask)
            u,l = certificate(observed_pair(ref,mask),observed_pair(low,mask),bounds,100,2)
            assert l <= lower
            assert observed_error <= u
            count += 1
    return count
