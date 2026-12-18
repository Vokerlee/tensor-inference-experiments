"""Outward bounds from common signed channel observations and hidden tail norms."""

from itertools import combinations_with_replacement, product
from math import isqrt

from audit_wan_joint_temporal_cells import EPS_DENOMINATOR, GRID, norm_squared
from wan_tail_energy import ceil_sqrt
from wan_uniform_cell import ceil, times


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


def normalized_gram(rows, denominator, columns=None):
    """Outward inner products, optionally on a subspace with the full norms."""
    reg = len(rows[0])*denominator**2
    mass = [EPS_DENOMINATOR*energy(row)+reg for row in rows]
    gram = {}
    for i,j in combinations_with_replacement(range(len(rows)),2):
        if columns is None:
            dot = sum(a*b for a,b in zip(rows[i],rows[j],strict=True))
        else:
            dot = sum(rows[i][column]*rows[j][column] for column in columns)
        numerator = EPS_DENOMINATOR*GRID*dot
        v = isqrt(numerator**2//(mass[i]*mass[j]))
        gram[i,j] = (v,v+1) if dot >= 0 else (-v-1,-v)
    return gram


def quadratic(gram, weights):
    lower, upper = 0, 0
    for (i,j),(a,b) in gram.items():
        scale = weights[i]*weights[j]*(1 if i==j else 2)
        lower += min(scale*a,scale*b)
        upper += max(scale*a,scale*b)
    return max(0,lower), upper


def gram_verdict(gram, divisor):
    lo, hi = quadratic(gram,(1,-1,-1,1))
    low, high = quadratic(gram,(-1,1,0,0))
    if high>0 and divisor*divisor*lo>high:
        return False
    if low>0 and divisor*divisor*hi<=low:
        return True
    return None


def add(*boxes):
    return sum(a for a,_ in boxes),sum(b for _,b in boxes)


def scaled(box, factor):
    a,b = box
    return (a*factor,b*factor) if factor>=0 else (b*factor,a*factor)


def square(box):
    a,b = box
    return max(0,a,-b)**2, max(abs(a),abs(b))**2


def branch_gram(gram, i):
    w, l = i,i+2
    ww,wl,ll = gram[w,w],gram[w,l],gram[l,l]
    return ww,add(wl,scaled(ww,-1)),add(ww,ll,scaled(wl,-2))


def determinant(gram):
    a,b,c = gram
    low, high = add(times(a,c),scaled(square(b),-1))
    return max(0,low),max(0,high)


def root(box):
    return isqrt(max(0,box[0])),ceil_sqrt(max(0,box[1]))


def orthogonal_state(visible, hidden, divisor):
    """Optimize the signed budget margin over independent hidden rotations."""
    square_divisor = divisor**2
    first,second = (branch_gram(hidden,i) for i in (0,1))
    a,b,c = first
    d,e,f = second
    error = add(quadratic(visible,(1,-1,-1,1)),c,f)
    signal = add(quadratic(visible,(-1,1,0,0)),a,d)
    constant = add(scaled(error,square_divisor),scaled(signal,-1))
    frobenius = add(times(a,d),scaled(times(b,e),-2*square_divisor),
                    scaled(times(c,f),square_divisor**2))
    rank_two = scaled(root(times(determinant(first),determinant(second))),2*square_divisor)
    norm = scaled(root(add(frobenius,rank_two)),2)
    return dict(minimum=add(constant,scaled(norm,-1)),maximum=add(constant,norm))


def reflect_hidden(wide, low, observed):
    """A common orthogonal reflection on the second branch's hidden space."""
    first_wide, second_wide = wide
    first_low, second_low = low
    return (first_wide, [v if i in observed else -v for i,v in enumerate(second_wide)],
            first_low, [v if i in observed else -v for i,v in enumerate(second_low)])


def controls():
    from audit_wan_joint_temporal_cells import distance_squared, receive, relative

    count = 0
    for a,b,c,d in product(product(range(-1,2),repeat=2),repeat=4):
        ref = a,b
        low = c,d
        receiver = receive(ref,100)
        candidate = receive(low,100)
        lower, _ = norm_squared(receiver)
        observed_error, _ = distance_squared(receiver,candidate)
        oracle = normalized_gram((a,b,c,d),100)
        for k in (2,4,16):
            decision = relative(candidate,receiver,k)
            predicted = gram_verdict(oracle,k)
            assert decision is None or predicted is None or decision==predicted
        for mask in (set(),{0},{1},{0,1}):
            bounds = exact_hidden(ref,low,mask)
            u,l = certificate(observed_pair(ref,mask),observed_pair(low,mask),bounds,100,2)
            assert l <= lower
            assert observed_error <= u
            x,y,z,t = reflect_hidden(ref,low,mask)
            assert exact_hidden((x,y),(z,t),mask)==bounds
            visible = normalized_gram((a,b,c,d),100,mask)
            hidden = normalized_gram((a,b,c,d),100,set(range(2))-mask)
            reflected = normalized_gram((x,y,z,t),100)
            extrema = orthogonal_state(visible,hidden,2)
            for record in (oracle,reflected):
                margin = add(scaled(quadratic(record,(1,-1,-1,1)),4),
                             scaled(quadratic(record,(-1,1,0,0)),-1))
                assert extrema['minimum'][0]<=margin[1] and margin[0]<=extrema['maximum'][1]
                if len(mask)==1:
                    # In a one-dimensional hidden space the two orientations are exhaustive.
                    other = reflected if record is oracle else oracle
                    second = add(scaled(quadratic(other,(1,-1,-1,1)),4),
                                 scaled(quadratic(other,(-1,1,0,0)),-1))
                    smallest = min(margin[0],second[0]),min(margin[1],second[1])
                    largest = max(margin[0],second[0]),max(margin[1],second[1])
                    assert largest[0]<=extrema['maximum'][1] and extrema['maximum'][0]<=largest[1]
                    assert smallest[0]<=extrema['minimum'][1] and extrema['minimum'][0]<=smallest[1]
            count += 1
    return count
