"""Schedule the same finite residual across two placements of a vector join."""

from itertools import product

from gated_carrier_service import ceil, fifo, reserved


PITCH = 4
RAW = 256
PRICES = {'light':(3,4), 'middle':(6,7), 'heavy':(12,10)}


def messages(jobs, rate):
    """Fixed release-order arbitration with stable tie-breaking by job id."""
    ordered = sorted(jobs)
    ends = fifo([at for at,_,_ in ordered],[ceil(size,rate) for _,_,size in ordered])
    return {key:end for (_,key,_),end in zip(ordered,ends,strict=True)}


def service(sites, path, payload, lag, lanes, wire, prices):
    """Use one full-duplex link, two vector units and finite live carriers."""
    count = len(path)
    assert count==len(sites)==len(payload)
    arrival = list(range(0,PITCH*count,PITCH))
    ready_skip = [t+PITCH*lag for t in arrival]
    unit = ceil(128,lanes)
    pre,post = PRICES[prices]
    names = ('z','s','h')
    # A norm/peak is ready at an upstream observation tap. Movement of the full
    # skip begins only when that owner's execution port exposes the full panel.
    reverse = []
    forward_skip = []
    for i,(site,(route,dynamic)) in enumerate(zip(sites,path,strict=True)):
        if route=='post' and site=='r':
            reverse.append((ready_skip[i],(names[1],i),RAW))
        elif route!='post' and site=='p':
            forward_skip.append((ready_skip[i],(names[1],i),RAW))
        elif route!='post' and site=='r' and dynamic:
            reverse.append((arrival[i],(names[2],i),6))
    back = messages(reverse,wire)
    prepare,work = [],[]
    for i,(site,(route,dynamic)) in enumerate(zip(sites,path,strict=True)):
        a,s = arrival[i],ready_skip[i]
        if route=='post':
            ready = max(a,back.get(('s',i),s))
            passes = post if dynamic else 2
        elif dynamic:
            ready = max(a,back.get(('h',i),s))
            passes = pre
        else:
            ready,passes = a,int(route=='product')
        prepare.append(ready)
        work.append(passes*unit)
    # Zero-work raw pre messages bypass the producer vector unit.
    paid = [i for i,w in enumerate(work) if w]
    compact = fifo([prepare[i] for i in paid],[work[i] for i in paid])
    ready_message = dict(zip(paid,compact,strict=True))
    packed = [ready_message.get(i,arrival[i]) for i in range(count)]
    forward = forward_skip + [(t,(names[0],i),size) for i,(t,size) in enumerate(zip(packed,payload,strict=True))]
    sent = messages(forward,wire)
    receive,recv_work = [],[]
    for i,(route,_) in enumerate(path):
        delivery = sent['z',i]
        decode = int(payload[i]<RAW)
        if route!='post':
            receive.append(max(delivery,sent.get(('s',i),ready_skip[i])))
            recv_work.append((1+int(route=='pre')+decode)*unit)
        else:
            receive.append(delivery)
            recv_work.append(decode*unit)
    # The consumer sees completed panels in logical order.
    result = fifo(receive,recv_work)
    forward_bytes = sum(x[2] for x in forward)
    reverse_bytes = sum(x[2] for x in reverse)
    stored = reserved(arrival+packed,packed+[sent['z',i] for i in range(count)],[RAW]*count+list(payload))
    sink_carrier = reserved([sent['z',i] for i in range(count)],result,payload)
    # Charge source-owned skip until send or local use; charge received copies
    # on their receiving side. Skip reservation starts at execution-port readiness.
    source_writes,source_releases,sink_writes,sink_releases = [],[],[],[]
    for i,(site,(route,dynamic)) in enumerate(zip(sites,path,strict=True)):
        if site=='b':
            if route=='post' or dynamic:
                source_writes.append(ready_skip[i])
                source_releases.append(packed[i])
            if route!='post':
                sink_writes.append(ready_skip[i])
                sink_releases.append(result[i])
        elif site=='p':
            source_writes.append(ready_skip[i])
            if route!='post':
                source_releases.append(sent['s',i])
                sink_writes.append(sent['s',i])
                sink_releases.append(result[i])
            else:
                source_releases.append(packed[i])
        elif route!='post':
            sink_writes.append(ready_skip[i])
            sink_releases.append(result[i])
        else:
            sink_writes.append(ready_skip[i])
            sink_releases.append(back['s',i])
            source_writes.append(back['s',i])
            source_releases.append(packed[i])
    return dict(first=result[0],last=result[-1],forward=forward_bytes,reverse=reverse_bytes,
                carrier_peak=stored,sink_carrier_peak=sink_carrier,
                skip_p_peak=reserved(source_writes,source_releases,[RAW]*len(source_writes)),
                skip_r_peak=reserved(sink_writes,sink_releases,[RAW]*len(sink_writes)),
                sender_ticks=sum(work),receiver_ticks=sum(recv_work))


def controls():
    checked = 0
    for sites,choices,lag in product(product('prb',repeat=2),product(('pre','product','post'),repeat=2),(0,1,3)):
        for dynamic in (False,True):
            path = [(x,dynamic) for x in choices]
            payload = (130,66) if dynamic else (RAW,RAW)
            trace = service(sites,path,payload,lag,64,32,'light')
            forward = sum(payload)+RAW*sum(s=='p' and c!='post' for s,c in zip(sites,choices,strict=True))
            reverse = RAW*sum(s=='r' and c=='post' for s,c in zip(sites,choices,strict=True))
            reverse += 6*sum(dynamic and s=='r' and c!='post' for s,c in zip(sites,choices,strict=True))
            assert trace['forward']==forward and trace['reverse']==reverse
            assert trace['last']>=trace['first'] and trace['carrier_peak']>=min(payload)
            checked += 1
    assert service('r',[('pre',False)],(RAW,),0,64,32,'light')['last']==12
    assert service('r',[('post',False)],(RAW,),0,64,32,'light')['last']==20
    return checked+2
