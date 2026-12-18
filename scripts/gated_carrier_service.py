"""Finite service accounting for a carrier and an independent skip-summary path."""

from itertools import product


def ceil(x,y):
    return -(-x//y)


def fifo(ready, work):
    """Fixed order, one task at a time, events visible at a tick boundary."""
    end = []
    tick = ready[0] if ready else 0
    for release,cost in zip(ready,work,strict=True):
        tick = max(tick,release)+cost
        end.append(tick)
    return end


def reserved(writes, releases, payloads):
    changes = []
    for a,b,bytes_per_panel in zip(writes,releases,payloads,strict=True):
        assert a<=b
        if a<b:
            changes.extend(((a,bytes_per_panel),(b,-bytes_per_panel)))
    peak = live = 0
    for _,change in sorted(changes):
        live += change
        peak = max(peak,live)
    assert live==0
    return peak


def replay(payload, lag, summary_bytes, lanes_per_tick, data_bytes_per_tick, lead, dynamic=True):
    """Service an ordered N128 return stream and its deferred receiver."""
    count = len(payload)
    arrival = list(range(0,4*count,4))
    skip = [x+4*lag for x in arrival]
    pass_ticks = ceil(128,lanes_per_tick)
    meta = [0]*count
    if summary_bytes:
        passes = 2 if summary_bytes==32 else 1
        upstream = fifo([t-lead for t in arrival],[passes*pass_ticks]*count)
        meta = fifo(upstream,[ceil(summary_bytes,16)]*count)
    raw_peak = pending_peak = needed_lead = 0
    if dynamic:
        # The sender's gate/peak stage and the reference credit stage
        # are independent resources. Keep wide products used for later credit.
        observed = fifo(arrival,[2*pass_ticks]*count)
        credited = max(0,count-lag)
        exact = fifo([max(t,s) for t,s in zip(observed[:credited],skip[:credited],strict=True)],
                     [pass_ticks]*credited)
        required = [max(t,exact[j-lag]) if j>=lag else t for j,t in enumerate(observed)]
        if summary_bytes:
            needed_lead = max(0,max(h+lead-r for h,r in zip(meta,required,strict=True)))
        decisions = [max(a,b) for a,b in zip(required,meta,strict=True)]
        packed = fifo(decisions,[pass_ticks if size<256 else 0 for size in payload])
        raw_peak = reserved(arrival,packed,[256]*count)
        pending_peak = reserved(observed[:credited],exact,[512]*credited)
    else:
        assert not summary_bytes and all(size==256 for size in payload)
        packed = arrival
    delivery = fifo(packed,[ceil(b,data_bytes_per_tick) for b in payload])
    ready_peak = reserved(packed,delivery,payload)
    if dynamic:
        # The packing transition releases the raw panel and allocates its message.
        joint_peak = reserved(arrival+packed,packed+delivery,[256]*count+payload)
    else:
        joint_peak = ready_peak
    final = fifo([max(t,s) for t,s in zip(delivery,skip,strict=True)],[2*pass_ticks]*count)
    return dict(first=final[0],last=final[-1],payload=sum(payload),metadata=count*summary_bytes,
                carrier_peak=raw_peak,product_peak=pending_peak,metadata_lead=needed_lead,
                queue_peak=ready_peak,joint_peak=joint_peak)


def controls():
    checked = 0
    for ready in product(range(4),repeat=3):
        for work in product(range(3),repeat=3):
            values = fifo(ready,work)
            for i,t in enumerate(values):
                assert t==max(ready[j]+sum(work[j:i+1]) for j in range(i+1))
            checked += 1
    assert reserved([0,2,2],[2,4,4],[256]*3)==512
    assert replay([256],1,0,32,32,0,False)['last']==16
    return checked+2
