"""Fix a useful prefix, complete codes and the joint raw/residual Gram."""

from collections import defaultdict

import numpy as np

from audit_wan_normalized_contrast import code_source
from coupled_cell_reflection import inverse_step, native_value, packet_extrema, prepare_cells, term_rows
from prefix_receiver_direction import euclidean_chord


NORMAL=(1,1,-1,-1)


def sampled_normals(values, free, rng):
    """Sample disjoint pairs of equal code sum: h is orthogonal to the codes."""
    count=len(free)
    if count<4:
        return
    by_sum=defaultdict(list)
    for i,j in rng.integers(0,count,size=(256,2)):
        a,b=free[int(i)],free[int(j)]
        if a!=b:
            by_sum[values[a]+values[b]].append((a,b))
    for options in by_sum.values():
        for i,j in zip(options[::2],options[1::2]):
            pos=i+j
            if len(set(pos))==4:
                yield pos


def source_gram(terms,codes,lattice,blocks,packet_width):
    raw=[x*lattice for stream,start in blocks for x in terms[stream][start:start+packet_width]]
    encoded=[x for stream,start in blocks for x in codes[stream][start:start+packet_width]]
    errors=[x-y for x,y in zip(raw,encoded,strict=True)]
    return sum(x*x for x in raw),sum(x*y for x,y in zip(raw,errors,strict=True)),sum(y*y for y in errors)


def search(raw,route,fmt,unit,source_shift,weight,bias,tail_starts,packet_width,epsilon):
    width=len(raw[0])
    blocks=tuple(divmod(start,width) for start in tail_starts)
    spans=tuple((p,p+packet_width) for p in range(0,width,packet_width))
    assert width%packet_width==0
    original=tuple(tuple(row) for row in term_rows(raw,route))
    exponent,encoded,residuals,cells,original_codes=prepare_cells(original,fmt,spans)
    lattice=1<<exponent

    residual=[list(row) for row in residuals]
    current=[list(row) for row in raw]
    raw_limits,raw_pinned=packet_extrema(raw,spans)
    term_limits,term_pinned=packet_extrema(original,spans)
    anchors=raw_pinned|term_pinned
    formatted=[list(row) for row in original]
    reference=weight@(np.asarray(original,dtype=float).ravel()/unit)
    if bias is not None:
        reference=reference+bias
    approximate=reference.copy()
    for stream,start in blocks:
        e=np.asarray(residuals[stream][start:start+packet_width],dtype=float)/(unit*lattice)
        p=stream*width+start
        approximate-=weight[:,p:p+packet_width]@e
    base=quality=euclidean_chord(reference,approximate,epsilon)
    rng=np.random.default_rng(20261217)
    attempted=valid=accepted=0

    groups=[(stream,start,[i for i in range(start,start+packet_width) if i not in anchors])
            for stream,start in blocks]
    for _ in range(7):
        for stream,start,free in groups:
            packet=residual[stream]
            for locations in sampled_normals(encoded[stream],free,rng):
                attempted+=1
                half,odd=divmod(sum(h*packet[i] for i,h in zip(locations,NORMAL,strict=True)),2)
                if odd or not half:
                    continue
                direction=tuple(half if i==stream else 0 for i in range(len(original)))
                frame_step=inverse_step(direction,route,lattice)
                if frame_step is None:
                    continue
                new_raw=[[row[i]-h*d for i,h in zip(locations,NORMAL,strict=True)]
                         for row,d in zip(current,frame_step,strict=True)]
                if any(not (raw_limits[f][start][0]<=v<=raw_limits[f][start][1]
                            and native_value(v,source_shift-133))
                       for f,group in enumerate(new_raw) for v in group):
                    continue
                update=[packet[i]-half*h for i,h in zip(locations,NORMAL,strict=True)]
                if any(not (cells[stream][i][0]<=e<=cells[stream][i][1]
                            and term_limits[stream][start][0]*lattice<=e+encoded[stream][i]
                            <=term_limits[stream][start][1]*lattice)
                       for i,e in zip(locations,update,strict=True)):
                    continue
                valid+=1
                partial=weight[:,[stream*width+i for i in locations]]@np.asarray(NORMAL,dtype=float)
                next_reference=reference-partial*(half/(lattice*unit))
                outcome=euclidean_chord(next_reference,approximate,epsilon)
                if outcome<=quality+1e-13:
                    continue
                reference,quality=next_reference,outcome
                for i,e in zip(locations,update,strict=True):
                    packet[i]=e
                    formatted[stream][i]=(e+encoded[stream][i])//lattice
                for row,values in zip(current,new_raw,strict=True):
                    for i,value in zip(locations,values,strict=True):
                        row[i]=value
                accepted+=1

    altered=tuple(tuple(row) for row in current)
    rebuilt=term_rows(altered,route)
    assert rebuilt==tuple(tuple(row) for row in formatted)
    assert tuple(code_source(row,fmt) for row in rebuilt)==original_codes
    assert packet_extrema(altered,spans)[0]==raw_limits and packet_extrema(rebuilt,spans)[0]==term_limits
    assert source_gram(original,encoded,lattice,blocks,packet_width)==source_gram(rebuilt,encoded,lattice,blocks,packet_width)
    tail_set=set(blocks)
    for stream,(a,b) in enumerate(zip(original,rebuilt,strict=True)):
        for start,stop in spans:
            if (stream,start) not in tail_set:
                assert a[start:stop]==b[start:stop]
    ref=weight@(np.asarray(rebuilt,dtype=float).ravel()/unit)
    if bias is not None:
        ref=ref+bias
    np.testing.assert_allclose(ref,reference,atol=1e-12,rtol=2e-10)
    final=euclidean_chord(ref,approximate,epsilon)
    assert np.isclose(final,quality,atol=1e-12,rtol=2e-10)
    edits=[(f,i,b) for f,(r,s) in enumerate(zip(raw,altered,strict=True))
           for i,(a,b) in enumerate(zip(r,s,strict=True)) if a!=b]
    return dict(base=base,final=final,attempted=attempted,valid=valid,accepted=accepted,edits=edits)
