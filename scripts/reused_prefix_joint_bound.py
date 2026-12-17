"""Bounds for a prefix anchor and two tails using a common linear map."""

from math import sqrt

import numpy as np


def separate(gram, anchor, cap, multiplier, epsilon):
    radius = sqrt(cap*gram[0,0])
    return multiplier*cap*gram[1,1] - max(0.,anchor-radius)**2 - epsilon


def isotropic(gram, anchor, cap, multiplier, epsilon):
    """Bracket the exact cap with only ||W||, two-source Gram and ||anchor||."""
    x,e = gram[0,0],gram[1,1]
    if not x or not e or not cap:
        answer=separate(gram,anchor,cap,multiplier,epsilon)
        return answer,answer,True
    radius=sqrt(cap*x)
    alpha=min(sqrt(e),abs(gram[0,1])/sqrt(x))
    beta=sqrt(max(0.,e-alpha**2))
    stop=min(1.,alpha**2/e)
    best_signal=min(1.,anchor/radius)
    independent=separate(gram,anchor,cap,multiplier,epsilon)
    if best_signal**2 >= stop:
        return independent,independent,True

    def value(z):
        scale=sqrt(z)
        reached=alpha*scale + beta*sqrt(1-z)
        return multiplier*cap*reached**2 - (anchor-radius*scale)**2 - epsilon

    def derivative(z):
        scale=sqrt(z)
        complement=sqrt(1-z)
        # Differentiate the square with no cancellation at its maximum.
        de=alpha**2-beta**2 + alpha*beta*(1-2*z)/(scale*complement)
        return multiplier*cap*de-radius**2 + anchor*radius/scale

    if not beta and derivative(1.-1e-14)>=0:
        outcome=value(1.)
        return outcome,outcome,False
    lo,hi=0.,min(1.,stop)
    for _ in range(49):
        mid=(lo+hi)/2
        if derivative(mid)>0:
            lo=mid
        else:
            hi=mid
    mid=(lo+hi)/2
    measured=value(mid)
    tangent=measured + max(derivative(mid)*(lo-mid),derivative(mid)*(hi-mid))
    bottom=max(measured,value(0.),value(stop))
    outward=1e-12*(anchor**2+cap*(x+multiplier*e)+epsilon)
    return bottom, max(bottom,min(independent,tangent+outward)), False


def spectrum(matrix):
    left=matrix @ matrix.T
    values,basis=np.linalg.eigh(left)
    pad=1e-12*max(1e-300,float(np.max(abs(left))))*len(left)
    return np.maximum(values,0.)+pad,basis


def bands(eigenvalues, coordinates, head):
    """Use spectrum of the whole operator or inflate its unrevealed tail."""
    anchor_energy=np.square(coordinates)
    if head is None:
        return eigenvalues,anchor_energy
    if not head:
        return eigenvalues[-1:],np.array([np.sum(anchor_energy)])
    tail=len(eigenvalues)-head
    return (np.r_[eigenvalues[tail-1],eigenvalues[tail:]],
            np.r_[np.sum(anchor_energy[:tail]),anchor_energy[tail:]])


def row_multiplier(mu, coefficients, eigenvalues):
    """One diagonal multiplier for the whitened two-column Gram constraint."""
    floor=max(0., float(np.max(mu*eigenvalues)))
    offsets=mu*eigenvalues
    use=coefficients>0
    if not np.any(use):
        return floor
    weights=coefficients[use]
    roots=offsets[use]

    def slope(a):
        return 1-float(np.sum(weights/np.square(a-roots)))

    scale=max(1e-300, floor, float(np.max(abs(roots))), sqrt(float(np.sum(weights))))
    lo=floor+scale*1e-14
    if slope(lo)>=0:
        return lo+float(np.sum(weights/(lo-roots)))
    hi=floor+sqrt(float(np.sum(weights)))+scale*1e-14
    for _ in range(43):
        mid=(lo+hi)/2
        if slope(mid)<0:
            lo=mid
        else:
            hi=mid
    return hi+float(np.sum(weights/(hi-roots)))


def diagonal_dual(gram, eigenvalues, energy, multiplier, epsilon):
    """Dual upper bound with a diagonal multiplier in the 2-D signed basis."""
    mass,basis=np.linalg.eigh(gram)
    factor=basis*np.sqrt(np.maximum(mass,0.))
    signal, error=factor
    m=multiplier*np.outer(error,error)-np.outer(signal,signal)
    mus,space=np.linalg.eigh(m)
    linear=space.T@signal
    score=sum(row_multiplier(mu, v*v*energy*eigenvalues, eigenvalues) for mu,v in zip(mus,linear,strict=True))
    reference=float(np.sum(energy))
    outward=1e-11*(reference+float(np.max(eigenvalues))*(gram[0,0]+multiplier*gram[1,1])+epsilon)
    return score-reference-epsilon+outward


def controls():
    e=np.eye(2)
    assert isotropic(e,1.,1.,1.,0.5)==(.5,.5,True)
    # A collinear residual with zero anchor. The independent bound
    # sees zero reference and unit error; jointly there is no such tail.
    singular=np.ones((2,2))
    lo,hi,tight=isotropic(singular,0.,1.,0.5,.1)
    assert not tight and abs(lo+.1)<1e-12 and abs(hi+.1)<1e-10
    rng=np.random.default_rng(20261217)
    cases=2
    for rank,m in [(1,2),(2,2),(2,3),(2,8)]:
        for i in range(48):
            weight=rng.normal(size=(m,m+3))
            coords=rng.normal(size=(m+3,rank))
            inputs=coords if rank==2 else np.c_[coords,(-.7 if i%2 else .2)*coords]
            g=inputs.T@inputs
            center=rng.normal(size=m)
            truth=weight@inputs
            eig,v=spectrum(weight)
            for factor in (.4,1.,8.):
                objective=factor*(truth[:,1]@truth[:,1])-np.linalg.norm(center+truth[:,0])**2-.1
                lo,hi,_=isotropic(g,np.linalg.norm(center),eig[-1],factor,.1)
                assert lo<=hi and objective<=hi+1e-9
                assert hi<=separate(g,np.linalg.norm(center),eig[-1],factor,.1)+1e-8
                for count in (0,1,None):
                    modal=bands(eig,v.T@center,count)
                    assert objective<=diagonal_dual(g,*modal,factor,.1)+1e-9
                    cases+=1
    return cases + sharp_controls()


def sharp_controls():
    count=0
    for target in (.0,.2,.6,1.):
        orthogonal=sqrt(1-target*target)
        raw=np.array((1.,0.))
        error=np.array((target,orthogonal))
        gram=np.column_stack((raw,error)).T@np.column_stack((raw,error))
        for amplitude in (.0,.3,.9,1.6):
            for risk in (.3,1.,2.):
                lo,hi,_=isotropic(gram,amplitude,1.,risk,.005)
                assert lo<=hi and hi-lo<=1e-8
                for level in np.linspace(0,1,65):
                    if level<target:
                        linear=np.array(((level,sqrt(1-level*level)),(0.,0.)))
                    else:
                        fraction=sqrt(max(0.,(level*level-target*target)/(1-target*target))) if orthogonal else 0.
                        linear=np.array(((target,orthogonal),(-orthogonal*fraction,target*fraction)))
                    wx,we=linear@raw,linear@error
                    witness=risk*(we@we)-(amplitude-np.linalg.norm(wx))**2-.005
                    expected=risk*(target*level+orthogonal*sqrt(1-level*level))**2 if level<target else risk
                    assert np.isclose(np.linalg.norm(wx),level)
                    assert np.isclose(witness,expected-(amplitude-level)**2-.005)
                    assert witness<=hi+1e-9
                    count+=1
                evals=np.array((.3,.8,1.))
                energy=np.array((.2,.9,amplitude))
                forms=static_bank(evals,risk)
                stored=outward_bank(forms)
                source=np.r_[gram[0,0],gram[0,1],gram[1,1],energy]
                for sign in (-1,1):
                    tested=gram.copy()
                    tested[0,1]*=sign
                    tested[1,0]*=sign
                    source[1]=tested[0,1]
                    original=float(np.min(forms@source)-.005)
                    assert original <= evaluate_bank(tested,energy,.005,stored)+1e-10
                    count+=1
    return count


def static_bank(spectrum_caps, multiplier):
    """Compile source-Gram and anchor-energy linear sufficient tests."""
    largest=float(np.max(spectrum_caps))
    forms=[]
    diagonal=(0.,.0625,.125,.25,.5,1.,2.,4.,8.)
    for a in diagonal:
        # With zero coupling the singular direction at the top eigenvalue
        # has no linear term. Its contribution to the supremum is zero.
        signal=a*largest
        coeff=spectrum_caps/(signal+spectrum_caps)-1
        forms.append(np.r_[signal,0.,multiplier*largest,coeff])
    for a in (.125,.5,1.,2.):
        signal=a*largest
        error=multiplier*largest*1.0625
        for sign in (-1,1):
            cross=sign*largest*sqrt(multiplier)*.125
            assert signal*error>=cross**2
            assert (signal+largest)*(error-multiplier*largest)>cross**2
            den=error-multiplier*spectrum_caps
            coeff=spectrum_caps*den/((signal+spectrum_caps)*den-cross**2)-1
            forms.append(np.r_[signal,2*cross,error,coeff])
    return np.asarray(forms)


def outward_bank(forms):
    """Store coefficients with dyadic signs for nonnegative and signed inputs."""
    maximum=np.max(np.abs(forms),axis=0)
    # Column-specific scales avoid letting the k^2 coefficient erase
    # the small output-energy coefficients.
    step=np.exp2(np.frexp(maximum)[1]-16)
    lower=step*np.floor(np.nextafter(forms/step,-np.inf))
    upper=step*np.ceil(np.nextafter(forms/step,np.inf))
    return lower, upper


def evaluate_bank(gram,energy,epsilon,stored):
    lower,upper=stored
    values=np.r_[gram[0,0],gram[0,1],gram[1,1],energy]
    assert all(v>=0 for i,v in enumerate(values) if i!=1)
    coefficients=upper if values[1]>=0 else np.c_[upper[:,0],lower[:,1],upper[:,2:]]
    risk=coefficients@values-epsilon
    allowance=1e-12*(float(np.max(np.abs(coefficients)@abs(values)))+epsilon)
    return float(np.min(risk))+allowance
