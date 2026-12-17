"""Compiled normalization-ray guards and feasible ambient Gram witnesses."""

from math import sqrt

import numpy as np

from reused_prefix_joint_bound import evaluate_bank, outward_bank, static_bank


GAINS = tuple(1. + j/256 for j in (-16,-8,-4,-2,-1,0,1,2,4,8,16))
MINIMUM_GAIN = GAINS[0]
DECOMPOSITIONS = {}



def candidate_scale_table(eigenvalues, multiplier, gain):
    """Compile a sufficient guard without actually rescaling any output."""
    if gain <= 0.:
        raise ValueError('the proof uses a positive normalization ray')
    if gain == 1.:
        coefficients=static_bank(eigenvalues,multiplier)
        return np.c_[coefficients,-np.ones(len(coefficients))]
    largest=float(eigenvalues[-1])
    shift=gain-1.
    v=np.array((-1.,multiplier*shift))
    transform=np.array(((1.,shift),(0.,gain)))
    constant=multiplier*shift*shift-1.
    rows=[]
    for a,b in [(value,0.) for value in (0.,.0625,.125,.25,.5,1.,2.,4.,8.)] + [
            (value,cross) for value in (.125,.5,1.,2.) for cross in (-.125,.125)]:
        h00=a*largest
        h11=multiplier*largest*(1.+(1./128 if not b else 1./16))
        h01=b*largest*sqrt(multiplier)
        assert h00*h11 >= h01*h01
        first=h00+eigenvalues
        second=h11-multiplier*eigenvalues
        denominator=first*second-h01*h01
        assert np.all(denominator>0.)
        costs=constant+eigenvalues*(second*v[0]**2-2*h01*v[0]*v[1]+first*v[1]**2)/denominator
        source=transform @ np.array(((h00,h01),(h01,h11))) @ transform.T
        rows.append(np.r_[source[0,0],2*source[0,1],source[1,1],costs,constant])
    return np.asarray(rows)


def score(gram, energies, epsilon, bank):
    return evaluate_bank(gram,np.r_[energies,epsilon],0.,bank)


def input_gain(gram):
    """Select one proof alternative through a short sequence of dyadic tests."""
    cov=float(gram[0,0]+gram[0,1])
    mass=float(gram[0,0]+2*gram[0,1]+gram[1,1])
    if not mass:
        return 1.
    gain=MINIMUM_GAIN
    for a,b in zip(GAINS[:-1],GAINS[1:],strict=True):
        if cov <= ((a+b)/2)*mass:
            break
        gain=b
    return gain


def euclidean_chord(reference,candidate,epsilon):
    an=sqrt(float(reference @ reference)+epsilon)
    bn=sqrt(float(candidate @ candidate)+epsilon)
    return float(np.linalg.norm(reference/an-candidate/bn))


def observer_adversary(weight,identity,anchor,gram,epsilon,original,steps=22):
    """Find one exactly lifted Gram-compatible ambient orientation.

    This search does not enforce the source's native quantizer cells. The
    returned orientation is mapped back to source space independently.
    """
    if identity not in DECOMPOSITIONS:
        if len(DECOMPOSITIONS)>=6:
            DECOMPOSITIONS.pop(next(iter(DECOMPOSITIONS)))
        DECOMPOSITIONS[identity]=np.linalg.svd(weight,full_matrices=False)
    left,values,right=DECOMPOSITIONS[identity]
    assert weight.shape[1]>=weight.shape[0]>=2
    energy,axis=np.linalg.eigh(gram)
    factor=np.sqrt(np.maximum(0.,energy))[:,None]*axis.T
    transformed=left.T@anchor
    f0=factor[:,0]
    f1=factor[:,0]+factor[:,1]

    def project(z):
        u,_,v=np.linalg.svd(z,full_matrices=False)
        return u@v

    def objective(z):
        wide=transformed+values*(z@f0)
        narrow=transformed+values*(z@f1)
        return euclidean_chord(wide,narrow,epsilon)

    def gradient(z):
        a,b=[transformed+values*(z@f) for f in (f0,f1)]
        ra,rb=[sqrt(float(x@x)+epsilon) for x in (a,b)]
        d=2*(b/rb-a/ra)
        grad_a=-(d-a*(d@a)/(ra*ra))/ra
        grad_b=(d-b*(d@b)/(rb*rb))/rb
        out=np.c_[values*grad_a,values*grad_b]
        return out @ np.stack((f0,f1))

    p=len(values)
    rng=np.random.default_rng(20261217)
    seeds=[np.eye(p)[:,:2],
           np.c_[np.eye(p)[:,0],-values*transformed],
           np.c_[-values*transformed,np.eye(p)[:,0]],rng.normal(size=(p,2))]
    best=float(original)
    witness=None
    for item in seeds:
        z=project(item)
        old=objective(z)
        for _ in range(steps):
            g=gradient(z)
            sym=(z.T@g+g.T@z)/2
            direction=g-z@sym
            length=float(np.linalg.norm(direction))
            if length<1e-14:
                break
            direction/=length
            for scale in (.35,.12,.04,.012,.004,.0012):
                moved=project(z+scale*direction)
                value=objective(moved)
                if value>old+1e-12:
                    old,z=value,moved
                    break
            else:
                break
        if old>best+1e-12:
            best=old
            witness=z
    if witness is None:
        return best,None
    source=right.T @ witness @ factor
    np.testing.assert_allclose(source.T@source,gram,rtol=3e-10,atol=2e-13)
    wide=anchor+weight@source[:,0]
    narrow=wide+weight@source[:,1]
    result=euclidean_chord(wide,narrow,epsilon)
    np.testing.assert_allclose(result,best,rtol=5e-10,atol=2e-13)
    return result,witness


def controls():
    rng=np.random.default_rng(20261217)
    count=0
    for i in range(80):
        w=rng.normal(size=(5,7))
        anchor=rng.normal(size=5)
        x,e=rng.normal(size=(2,7))
        g=np.c_[x,e].T@np.c_[x,e]
        epsilon=.01
        spectral,u=np.linalg.eigh(w@w.T)
        energy=np.square(u.T@anchor)
        r=anchor+w@x
        q=r+w@e
        for gamma in (.9,1.,1.1):
            for d in (4,16):
                factor=4*d**4/(4*d*d-1)
                exact=factor*(float((gamma*q-r)@(gamma*q-r))+epsilon*(gamma-1)**2)
                exact-=float(r@r)+epsilon
                upper=score(g,energy,epsilon,outward_bank(candidate_scale_table(spectral,factor,gamma)))
                assert exact<=upper+1e-10
                count+=1
    # Positive scaling of the augmented vector is an identity of the
    # normalized directions, even when epsilon is material.
    anchor=np.array((2.,.7))
    candidate=np.array((2.3,.7))
    r=np.r_[anchor,1.]
    q=np.r_[candidate,1.]
    for gamma in GAINS:
        assert np.isclose(np.linalg.norm(r/np.linalg.norm(r)-q/np.linalg.norm(q)),
                          np.linalg.norm(r/np.linalg.norm(r)-(gamma*q)/np.linalg.norm(gamma*q)))
        count+=1
    return count


def gain_interval(reference, candidate, epsilon, divisor):
    """Positive gains that satisfy the augmented angular test for a single pair."""
    a=float(reference @ reference)+epsilon
    b=float(candidate @ candidate)+epsilon
    c=float(reference @ candidate)+epsilon
    level=1.-1./(2*divisor*divisor)
    threshold=level*level*a
    discriminant=c*c-b*threshold
    if c<=0. or discriminant<0.:
        return None
    upper=(c+sqrt(discriminant))/b
    return threshold/(b*upper),upper


def radial_pair(weight, identity, anchor, gram, epsilon, divisors):
    """Construct two passing radial cases whose common-gain intervals can split."""
    values,basis=np.linalg.eigh(gram)
    if values[0] <= values[-1]*1e-10:
        return None
    left,sv,right=DECOMPOSITIONS[identity]
    if sv[-1] <= sv[0]*1e-10 or len(anchor)+2>weight.shape[1]:
        return None
    p=left.T@anchor/sv
    preimage=float(np.linalg.norm(p))
    if preimage<=1e-15:
        return None

    # Both tail signals equal t*anchor. Keep half the admissible axial
    # leverage for an error in either of the two opposite radial directions.
    step=-min(.75,.5*sqrt(gram[0,0])/preimage)
    inverse=(basis/values)@basis.T
    remainder=1./(preimage*preimage)-inverse[0,0]*step*step
    if remainder<=0.:
        return None
    mixed=abs(step*inverse[0,1])
    limit=remainder/(mixed+sqrt(mixed*mixed+inverse[1,1]*remainder))
    delta=min((1.+step)/2,limit*.95)
    y_wide=(1.+step)*anchor
    rng=np.random.default_rng(20261217)
    seeds=rng.normal(size=(weight.shape[1],2))
    kernel,_=np.linalg.qr(seeds-right.T@(right@seeds))
    assert np.linalg.norm(weight@kernel)<=1e-8*np.linalg.norm(weight)
    endpoints=[]
    for sign in (-1,1):
        particular=right.T @ np.outer(p,[step, sign*delta])
        unused=gram-particular.T@particular
        vals,vec=np.linalg.eigh(unused)
        assert np.min(vals)>=-1e-10*values[-1]
        source=particular+kernel@((vec*np.sqrt(np.maximum(0.,vals)))@vec.T)
        np.testing.assert_allclose(source.T@source,gram,atol=2e-12,rtol=3e-9)
        x,e=(weight@source).T
        np.testing.assert_allclose(anchor+x,y_wide,atol=1e-9,rtol=1e-8)
        np.testing.assert_allclose(e,sign*delta*anchor,atol=1e-9,rtol=1e-8)
        endpoints.append(anchor+x+e)
    separated=[]
    for divisor in divisors:
        intervals=[gain_interval(y_wide,v,epsilon,divisor) for v in endpoints]
        if all(intervals) and min(v[1] for v in intervals)<max(v[0] for v in intervals)-1e-10:
            separated.append(divisor)
    return dict(reference_scale=step+1.,candidate_offsets=(-delta,delta),separated=separated,
                maximum_visible_error=max(euclidean_chord(y_wide,v,epsilon) for v in endpoints))
