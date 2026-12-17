"""Price and verify pairs of exact tail probes before narrow dispatch."""

from math import sqrt

import numpy as np

from prefix_receiver_direction import DECOMPOSITIONS, euclidean_chord
from reused_prefix_joint_bound import diagonal_dual, evaluate_bank, outward_bank, static_bank


PROBES=(4,16,32,64)


def lift_search(a, a_known, e_known, values, gram, epsilon, original, iterations=10):
    """Lower witness on the orthogonal suffix, with the measured part fixed."""
    eigen,basis=np.linalg.eigh(gram)
    factor=np.sqrt(np.maximum(0.,eigen))[:,None]*basis.T
    f0=factor[:,0]
    f1=factor[:,0]+factor[:,1]
    end=a_known+e_known

    def projections(z):
        x=np.r_[a_known, a+values*(z@f0)]
        q=np.r_[end, a+values*(z@f1)]
        return x,q

    def project(z):
        u,_,v=np.linalg.svd(z,full_matrices=False)
        return u@v

    def gradient(z,x,q):
        nx,nq=(sqrt(float(v@v)+epsilon) for v in (x,q))
        difference=2*(q/nq-x/nx)
        g1=-(difference-x*(difference@x)/(nx*nx))/nx
        g2=(difference-q*(difference@q)/(nq*nq))/nq
        k=len(a_known)
        return np.c_[values*g1[k:],values*g2[k:]]@np.stack((f0,f1))

    p=len(values)
    best,witness=original,None
    for initial in (np.eye(p)[:,:2],np.c_[-values*a,np.eye(p)[:,0]]):
        z=project(initial)
        x,q=projections(z)
        old=euclidean_chord(x,q,epsilon)
        for _ in range(iterations):
            g=gradient(z,x,q)
            d=g-z@((z.T@g+g.T@z)/2)
            norm=float(np.linalg.norm(d))
            if norm<1e-14:
                break
            for scale in (.3,.07,.015,.002):
                z_new=project(z+(scale/norm)*d)
                x_new,q_new=projections(z_new)
                changed=euclidean_chord(x_new,q_new,epsilon)
                if changed > old+1e-12:
                    z,x,q,old=z_new,x_new,q_new,changed
                    break
            else:
                break
        if old>best+1e-12:
            best=old
            witness=z@factor
    return best,witness


def probe_sweep(weight,digest,anchor,raw,residual,epsilon,original,budgets):
    # Reuse the decomposition from the full-Gram ambiguity check.
    left,singular,right=DECOMPOSITIONS[digest]
    rotated=left.T@anchor
    source=np.column_stack((raw,residual))
    gram=source.T@source
    result={}
    for count in PROBES:
        observed=right[:count]@source
        known=singular[:count,None]*observed
        remaining=(gram-observed.T@observed)
        a_known=rotated[:count]+known[:,0]
        e_known=known[:,1]
        lower,witness=lift_search(rotated[count:],a_known,e_known,singular[count:],remaining,epsilon,original)
        if witness is not None:
            synthesized=right.T @ np.vstack((observed,witness))
            np.testing.assert_allclose(synthesized.T@synthesized,gram,atol=2e-12,rtol=3e-9)
            np.testing.assert_allclose(right[:count]@synthesized,observed,atol=2e-12,rtol=3e-9)
            wide=anchor+weight@synthesized[:,0]
            actual=euclidean_chord(wide,wide+weight@synthesized[:,1],epsilon)
            np.testing.assert_allclose(actual,lower,rtol=5e-9,atol=1e-12)
        e_rem=np.square(rotated[count:])
        values=np.square(singular[count:])+1e-12*np.square(singular[0])
        cases={}
        for k in budgets:
            multiplier=4*k**4/(4*k*k-1)
            known_guard=multiplier*float(e_known@e_known)-float(a_known@a_known)
            full_bound=known_guard+diagonal_dual(remaining,values,e_rem,multiplier,epsilon)
            bank=outward_bank(static_bank(values[:1],multiplier))
            table_bound=known_guard+evaluate_bank(remaining,np.array([np.sum(e_rem)]),epsilon,bank)
            truth=original*k<=1.
            certified=table_bound<-1e-9
            exact_covariance=full_bound<-1e-9
            assert truth or not (certified or exact_covariance)
            ambiguous=bool(truth and lower*k>1.+1e-9)
            assert not (ambiguous and (certified or exact_covariance))
            cases[str(k)]=dict(actual=truth, verified_bank=bool(certified), full_covariance_bound=bool(exact_covariance),
                               compatible_ambient_failure=ambiguous,
                               full_score=full_bound, bank_score=table_bound)
        result[str(count)]=dict(known_products=2*count*weight.shape[1], decisions=cases, ambient_error=lower)
    return result


def paid_service(rows):
    """Reuse the wide reservation model, paying both tail source projections."""
    from itertools import product
    from reused_prefix_dispatch import dispatch

    records=[]
    for route,fmt in sorted({(x['route'],x['format']) for x in rows}):
        region=[x for x in rows if (x['route'],x['format'])==(route,fmt)]
        for label in region[0]['cases']:
            if not label.startswith('natural/'):
                continue
            sequence=[x['cases'][label] for x in region]
            p,b=sequence[0]['prefix_blocks'],sequence[0]['tail_blocks']
            assert all((x['prefix_blocks'],x['tail_blocks'])==(p,b) for x in sequence)
            for batch,issue,rate,guard,k,head in product(
                    (1,4,8),(1,4),(128,512,2048),(1,4),(16,32,64),(0,4,16)):
                if not head:
                    source=[(x['decisions'][str(k)]['passed']['head_4_bank'],3*b*256) for x in sequence]
                    anchor_projection_count=4
                else:
                    source=[(x['ray_study']['paid_tail_projections'][str(head)]['decisions'][str(k)]['verified_bank'],
                             3*b*256+x['ray_study']['paid_tail_projections'][str(head)]['known_products'])
                            for x in sequence]
                    anchor_projection_count=head
                parts=[dispatch(source[i:i+batch],p,b,issue,rate,guard,anchor_projection_count,wait=False)
                       for i in range(0,len(source),batch)]
                metrics={key:sum(item[key] for item in parts)
                         for key in ('baseline','finish','observer_products','probed','narrow')}
                records.append(dict(route=route,format=fmt,label=label,batch=batch,issue=issue,rate=rate,guard=guard,
                                    divisor=k,tail_projections=head,peak_context_bytes=512*min(batch,len(source)),
                                    prefix_export_bytes=512*metrics['probed'],**metrics))
    return records
