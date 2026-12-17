"""Finite held-prefix scheduling with a guarded suffix and a wide reservation."""

from itertools import product


def ticks(amount,rate):
    return -(-amount//rate)


def dispatch(rows, prefix, tail, issue, rate, scalar_slots, head, *, wait):
    """All operands have arrived. One issue station and two observer stations.

    Only schedule an optional guard if its service fits the original wide
    reservation. Reusing an earlier issue gap must preserve that reservation.
    """
    prefix_end=2*prefix*issue*len(rows)
    wide_ticks=2*tail*issue
    observer_end=scalar_end=0
    ready=[]
    cost=0
    for j,(eligible,raw_products) in enumerate(rows):
        deadline=prefix_end+j*wide_ticks
        anchor=2*prefix*issue*(j+1)+1
        raw_done=observer_end+ticks(raw_products,rate)
        projection_end=max(raw_done,anchor)+ticks((head+1)*128+head,rate)
        verdict=max(projection_end,anchor,scalar_end)+scalar_slots
        if verdict<=deadline:
            ready.append((verdict,eligible))
            observer_end,scalar_end=projection_end,verdict
            cost+=raw_products+(head+1)*128+head
        else:
            ready.append((None,False))
    free=prefix_end
    events=[]
    for j,(verdict,passed) in enumerate(ready):
        deadline=prefix_end+j*wide_ticks
        start=free
        if verdict is not None and wait:
            start=max(start,verdict)
        low=bool(verdict is not None and verdict<=start and passed)
        assert start<=deadline
        free=start+tail*issue*(1 if low else 2)
        assert free<=deadline+wide_ticks
        events.append(dict(verdict=verdict,start=start,deadline=deadline,last=free,narrow=low))
    return dict(baseline=prefix_end+len(rows)*wide_ticks,finish=free,
                observer_products=cost,probed=sum(value is not None for value,_ in ready),
                narrow=sum(row['narrow'] for row in events),events=events)


def service_controls():
    count=0
    for size, head, slow in product(range(1,5),(0,4),(1,4)):
        for mask in range(1<<size):
            rows=[(bool(mask&(1<<i)),8+16*i) for i in range(size)]
            for wait in (False,True):
                traced=dispatch(rows,2,1,1,32,slow,head,wait=wait)
                assert traced['finish']<=traced['baseline']
                prior=4*size
                for index,event in enumerate(traced['events']):
                    assert event['deadline']==4*size+2*index
                    assert event['start']>=prior
                    assert event['last']-event['start']==2-event['narrow']
                    if event['narrow']:
                        assert rows[index][0] and event['verdict']<=event['start']
                    prior=event['last']
                count+=1
    return count


def service_grid(rows):
    results=[]
    for route,fmt in sorted({(x['route'],x['format']) for x in rows}):
        region=[x for x in rows if (x['route'],x['format'])==(route,fmt)]
        for label in region[0]['cases']:
            if not label.startswith('natural/'):
                continue
            cases=[r['cases'][label] for r in region]
            prefix,tail=cases[0]['prefix_blocks'],cases[0]['tail_blocks']
            assert all((f['prefix_blocks'],f['tail_blocks'])==(prefix,tail) for f in cases)
            for batch,issue,rate,guard,divisor,observer in product(
                    (1,2,4,8),(1,4),(128,512,2048),(1,4),(16,32,64),
                    ('separate','joint_isotropic','head_4','head_16','head_0_bank','head_4_bank','head_16_bank')):
                head={'separate':0,'joint_isotropic':0,'head_4':4,'head_16':16,
                      'head_0_bank':0,'head_4_bank':4,'head_16_bank':16}[observer]
                input_rows=[(f['decisions'][str(divisor)]['passed'][observer],
                             f['lower_observer_products'][observer]-(head+1)*128-head) for f in cases]
                for wait in (False,True):
                    counts=[dispatch(input_rows[i:i+batch],prefix,tail,issue,rate,guard,head,wait=wait)
                            for i in range(0,len(input_rows),batch)]
                    metrics={key:sum(c[key] for c in counts)
                             for key in ('baseline','finish','observer_products','probed','narrow')}
                    results.append(dict(route=route,format=fmt,label=label,batch=batch,issue=issue,
                                        rate=rate,guard=guard,divisor=divisor,observer=observer,wait=wait,
                                        peak_context_bytes=512*min(batch,len(input_rows)),
                                        prefix_export_bytes=512*metrics['probed'],
                                        scalar_table_products=(head+4)*17*metrics['probed']
                                        if observer.endswith('_bank') else None,**metrics))
    return results
