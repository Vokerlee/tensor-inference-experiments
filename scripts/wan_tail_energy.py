"""A uniform tail-energy bound conditioned on a completed low candidate."""

from math import isqrt

from audit_wan_joint_temporal_cells import EPS_DENOMINATOR, GRID, norm_squared, receive
from wan_uniform_cell import ceil, rounding_budget


def ceil_sqrt(x):
    n = isqrt(x)
    return n + (n*n != x)


def compile_branch(rows, start):
    vectors = [tuple(x for w in column for x in w[start:]) for column in rows]
    limits = [0]*len(vectors)
    for i, a in enumerate(vectors):
        for j in range(i,len(vectors)):
            value = abs(sum(x*y for x,y in zip(a,vectors[j],strict=True)))
            limits[i] += value
            if j != i:
                limits[j] += value
    return max(limits)


def finite_radius(weights, source, prefix, width, exponent, start):
    records = []
    peak = [max(map(abs,row[start:])) for row in source]
    for branch, initial in zip(weights,prefix,strict=True):
        errors = []
        for col, anchor in zip(branch,initial,strict=True):
            magnitude = abs(anchor)
            fragments = 0
            for weight, limit in zip(col,peak,strict=True):
                if any(weight):
                    magnitude += limit*sum(map(abs,weight[start:]))
                    fragments += (len(weight)-start)//width
            errors.append(rounding_budget(magnitude,fragments,exponent))
        records.append(errors)
    return records


def normalized_deviation(low, radius, denominator):
    """Use normalization of (x, sqrt(n*eps)) and then drop the extra coordinate."""
    squared = sum(x*x for x in low)
    regularizer = len(low)*denominator**2
    cand = isqrt(squared+regularizer//EPS_DENOMINATOR)
    reference = max(isqrt(regularizer//EPS_DENOMINATOR),cand-radius)
    factor = isqrt(cand*reference)
    return None if not factor else ceil(radius*GRID,factor)


def anchored_preissue(prefix, magnitudes, residual_radii, denominator, budgets):
    """Bound both continuations from a completed common wide prefix."""
    movement = []
    error = []
    for row, radius_low, delta in zip(prefix,magnitudes,residual_radii,strict=True):
        reg = isqrt(len(row)*denominator**2//EPS_DENOMINATOR)
        start = isqrt(sum(x*x for x in row)+len(row)*denominator**2//EPS_DENOMINATOR)
        wide_radius = radius_low+delta
        end_low = max(reg,start-radius_low)
        end_wide = max(reg,start-wide_radius)
        e = isqrt(end_low*end_wide)
        shift = isqrt(start*end_wide)
        if not e or not shift:
            return dict(admitted={k:False for k in budgets},radius=None,signal_lower=0)
        error.append(ceil(delta*GRID,e))
        movement.append(ceil(wide_radius*GRID,shift))
    signal = isqrt(norm_squared(receive(prefix,denominator))[0])
    lower = max(0,signal-sum(movement))
    combined = sum(error)
    return dict(admitted={k:lower>0 and k*combined<=lower for k in budgets},radius=combined,signal_lower=lower)


def tail_gate(spectral, wide_weight, low_weight, raw, plane, q, prefix, low, exact, common, denominator, exponent, start, budgets):
    source = tuple(tuple(x << common for x in row) for row in plane)
    wide_source = tuple(tuple(x << common for x in row) for row in raw)
    start_acc = [[x << common for x in row] for row in prefix]
    abs_wide = finite_radius(wide_weight,wide_source,start_acc,128,exponent-common,start)
    abs_low = finite_radius(low_weight,q,start_acc,256,exponent-common,start)
    energies = []
    radii = []
    magnitudes = []
    for branch,ww,wl,compiled in zip(low_weight,abs_wide,abs_low,spectral,strict=True):
        live = [any(any(w) for w in frame) for frame in zip(*branch,strict=True)]
        square = sum(sum((a-b)**2 for a,b in zip(row[start:],coded[start:],strict=True))
                     for row,coded,used in zip(source,q,live,strict=True) if used)
        error = ceil_sqrt(sum((a+b)**2 for a,b in zip(ww,wl,strict=True)))
        low_energy = sum(sum(a*a for a in coded[start:]) for coded,used in zip(q,live,strict=True) if used)
        energies.append(square)
        radii.append(ceil_sqrt(compiled*square)+error)
        magnitudes.append(ceil_sqrt(compiled*low_energy)+ceil_sqrt(sum(x*x for x in wl)))
    normalized_radius = [normalized_deviation(c,r,denominator << common) for c,r in zip(low,radii,strict=True)]
    reference_lower = isqrt(norm_squared(exact)[0])
    pending = any(r is None for r in normalized_radius)
    total = sum(normalized_radius) if not pending else None
    admits = {k:not pending and (k+1)*total<=reference_lower for k in budgets}
    # Exact per-stream energies can reuse the same four packet statistics
    # for the two outputs. Their full BF16 lattice may be long in bits.
    anchor_only = anchored_preissue(start_acc,magnitudes,radii,denominator << common,budgets)
    return dict(energies=energies, radius=radii, normalized_radius=total, admitted=admits,anchor_only=anchor_only)


def controls():
    count = 0
    for a in range(-4,5):
        for b in range(-4,5):
            for c in range(-4,5):
                for d in range(-4,5):
                    r = ceil_sqrt((a-c)**2+(b-d)**2)
                    if not r:
                        continue
                    bound = normalized_deviation((a,b),r,2)
                    n = 8/EPS_DENOMINATOR
                    s = (a*a+b*b+n)**0.5
                    t = (c*c+d*d+n)**0.5
                    change = ((a/s-c/t)**2+(b/s-d/t)**2)**0.5
                    assert bound is None or change*GRID<=bound+0.125
                    count += 1
    good = anchored_preissue(((2,0),(0,2)),(0,0),(0,0),2,(8,16))
    assert all(good['admitted'].values())
    loose = anchored_preissue(((2,0),(0,2)),(100,100),(30,70),2,(8,16))
    assert not any(loose['admitted'].values())
    count += 2
    return count
