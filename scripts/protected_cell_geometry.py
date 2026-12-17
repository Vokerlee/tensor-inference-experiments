"""Optimize feasible same-cell perturbations in a protected receiver fiber."""

from math import sqrt

import numpy as np


def column_space(columns):
    gram = columns.T @ columns
    values, vectors = np.linalg.eigh(gram)
    active = values > max(1e-24, values[-1]*1e-12)
    if not np.any(active):
        return np.zeros((columns.shape[0], 0))
    basis = (columns @ vectors[:,active]) / np.sqrt(values[active])
    return np.linalg.qr(basis, mode="reduced")[0]


def outside(value, basis):
    return value-basis@(basis.T@value)


def lossgain(remaining, reference, candidate, epsilon):
    scales = [sqrt(float(item@item)+epsilon) for item in (reference,candidate)]
    normal = reference/scales[0]
    distance = normal - candidate/scales[1]
    gradient = -2.0*(remaining.T@(distance-normal*float(normal@distance)))/scales[0]
    return float(distance@distance), gradient


def angle_trial(known, radial, motion, low, high, angle):
    proposed = known + np.cos(angle)*radial + np.sin(angle)*motion
    return (proposed if np.all(proposed>=low) and np.all(proposed<=high) else None)


def bounded_move(known, radial, motion, low, high):
    lo, hi = 0., 0.35
    trial = angle_trial(known,radial,motion,low,high,hi)
    if trial is not None:
        return hi, trial
    best = None
    for _ in range(32):
        middle = (lo+hi)/2
        trial = angle_trial(known,radial,motion,low,high,middle)
        if trial is None:
            hi = middle
        else:
            lo, best = middle, trial
    return lo, best


def optimize(residual, low, high, restrictions, weight, reference, candidate, protected):
    """Use a finite sequence of feasible great-circle steps, starting at an exact fixture."""
    result = residual.copy()
    epsilon = len(reference)*1e-8
    fixed = (high == low)
    start, _ = lossgain(weight, reference, candidate, epsilon)
    best = start
    accepted = attempted = 0
    free_counts = []
    for threshold in (.0625,.03125,.03125,.015625,.015625,.0078125):
        directional_slack = np.minimum(result-low,high-result)
        free = np.flatnonzero(~fixed & (directional_slack>(high-low)*threshold))
        if len(free) <= restrictions.shape[1]+1:
            continue
        free_counts.append(len(free))
        restricted = restrictions[free]
        subspace = column_space(restricted)
        widths = np.minimum(result[free]-low[free],high[free]-result[free])
        widths /= max(widths)
        weighted = column_space(restricted*widths[:,None])
        block = weight[:,free]
        for _ in range(5):
            attempted += 1
            base = result[free]
            signal = reference-weight@(result-residual)
            loss, gradient = lossgain(block,signal,candidate,epsilon)
            radial = outside(base,subspace)
            radius = np.linalg.norm(radial)
            if radius<1e-14:
                break
            tangent = widths*outside(widths*gradient,weighted)
            normal = widths*outside(widths*radial,weighted)
            dot = float(radial@normal)
            if dot<1e-16:
                break
            tangent -= normal*(radial@tangent)/dot
            motion = outside(tangent,subspace)
            motion -= radial*(radial@motion)/(radius*radius)
            length = np.linalg.norm(motion)
            if length<1e-14:
                break
            motion *= radius/length
            angle, trial = bounded_move(base-radial,radial,motion,low[free],high[free])
            if trial is None or angle<=1e-7:
                break
            for factor in (.997,.6,.25):
                move = angle_trial(base-radial,radial,motion,low[free],high[free],angle*factor)
                if move is None:
                    continue
                new_signal = signal-block@(move-base)
                changed, _ = lossgain(block,new_signal,candidate,epsilon)
                if changed > loss+1e-13:
                    result[free] = move
                    best = changed
                    accepted += 1
                    break
            else:
                break
    delta = result-residual
    after = reference - weight@delta
    measured, _ = lossgain(weight,after,candidate,epsilon)
    assert np.all(result>=low) and np.all(result<=high)
    assert abs(float(result@result)-float(residual@residual)) < 1e-8*float(residual@residual)+1e-15
    np.testing.assert_allclose(restrictions.T@delta,0,atol=2e-10)
    np.testing.assert_allclose(after[protected],reference[protected],atol=2e-10,rtol=2e-9)
    np.testing.assert_allclose(measured,best,atol=2e-11,rtol=1e-8)
    return result, dict(base=sqrt(start), final=sqrt(measured), free_counts=free_counts,
                        attempted=attempted, accepted=accepted)


def coordinate_envelope(residual, lower, upper, restrictions, tail, remaining):
    """Independent projected row supports using the same continuous cells.

    This is an offline outer certificate. The per-row maxima can use
    different compatible residuals; their square sum encloses every
    single compatible output.
    """
    subspace = column_space(restrictions)
    fixed_terms = subspace @ (subspace.T@residual)
    unresolved = residual - fixed_terms
    variance = float(unresolved@unresolved)
    # Delta along an observed source direction cancels exactly.
    axes = tail-(tail@subspace)@subspace.T
    low, high = lower-residual, upper-residual
    positive,negative = np.maximum(axes,0), np.minimum(axes,0)
    from_box_low = positive@low + negative@high
    from_box_high = positive@high + negative@low
    # The same delta moves between points on the fixed fiber sphere.
    baseline = axes@unresolved
    radius = np.sqrt(np.einsum("ij,ij->i",axes,axes)*variance)
    low = np.maximum(from_box_low, -radius-baseline)
    high = np.minimum(from_box_high, radius-baseline)
    assert np.all(low <= 1e-12) and np.all(high >= -1e-12)
    return float(np.sum(np.maximum((remaining+low)**2,(remaining+high)**2)))


def controls():
    e = np.array((0.2,0.2,0.2,0.2))
    case = np.array(((1.,1.,-1.,-1.),(1.,-1.,0.,0.)))
    mask = np.array((False,True))
    restrictions = case[1:,:].T
    # The wide row has output 1 and remains fixed under the optimization.
    reference = np.array((1.,1.))
    candidate = np.array((1.,1.))
    p = column_space(restrictions)
    q = outside(e,p)
    tang = outside(np.array((1.,1.,-1.,-1.)),p)
    assert abs(q@tang)<1e-12
    motion = tang*np.linalg.norm(q)/np.linalg.norm(tang)
    lo, hi = e-0.01,e+0.01
    angle, trial = bounded_move(e-q,q,motion,lo,hi)
    assert 0<angle<0.35
    np.testing.assert_allclose(trial@trial,e@e,atol=1e-12)
    np.testing.assert_allclose(restrictions.T@trial,restrictions.T@e,atol=1e-12)
    alternate, report = optimize(e,lo,hi,restrictions,case,reference,candidate+(.001,0.),mask)
    assert report["final"]>=report["base"]
    assert np.linalg.norm(alternate-e)>0
    observed_tail = case[:1,:]@e
    assert coordinate_envelope(e,lo,hi,restrictions,case[:1,:],observed_tail)>=np.linalg.norm(case[:1,:]@trial)**2
    return 7
