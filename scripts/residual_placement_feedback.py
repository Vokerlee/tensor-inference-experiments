"""Causal residual credit returned after exact receiver-side consumption."""

from math import isqrt

from gated_carrier_service import ceil, reserved
from gated_skip_sidecar import outward
from shared_skip_rounding import ceil_root


def take_slot(occupied, first):
    """Send one descriptor in the first tick free of committed headers."""
    at = first
    while at in occupied:
        at += 1
    occupied.add(at)
    return at+1


def reference_credit(energy, error):
    reported = outward(energy)[0]
    return max(0,isqrt(reported)-ceil_root(error))**2 if error else reported


def feedback(tiles, divisor, lag, lanes, wire, passes, strategy):
    """Keep the skip downstream and return only completed exact norm credit."""
    n = len(tiles)
    unit = ceil(128,lanes)
    arrival = list(range(0,n*4,4))
    occupied = set(arrival)
    pending = []
    credit = exact_error = reference = 0
    encoder = link = receiver = tap = 0
    decisions,deliveries,payload,returns = [],[],[],[]
    granted = 0
    seed = {'none':0,'raw_ack':0,'seed1':1,'seed3':3,'all_ack':0}[strategy]
    for i, tile in enumerate(tiles):
        when = max(encoder,arrival[i]+1)+passes*unit
        encoder = when
        credit += tile['lower']
        available = [entry for entry in pending if entry[0]<=when]
        pending = [entry for entry in pending if entry[0]>when]
        credit += sum(a for _,a in available)
        granted += sum(a>0 for _,a in available)
        # Early seed panels deliberately pay the same full observation service.
        candidates = tile['pre'][:1] if i<seed else tile['pre']
        name,size,actual,bound = min((o for o in candidates if divisor**2*o[3]<=credit),
                                     key=lambda o:(o[1],o[3],o[0]))
        credit -= divisor**2*bound
        exact_error += divisor**2*actual
        reference += tile['signal']
        assert 0<=credit and exact_error<=reference
        encoder += unit if size<256 else 0
        link = max(encoder,link)+ceil(size,wire)
        receiver = max(receiver,link,arrival[i]+4*lag)+(2+int(size<256))*unit
        if i<n-1 and (strategy=='all_ack' or strategy!='none' and size==256):
            certified = reference_credit(tile['received'][name],bound)
            assert certified<=tile['signal']
            extra = max(0,certified-tile['lower'])
            tap = max(tap,receiver)+unit
            ready = take_slot(occupied,tap)
            assert ready>receiver
            pending.append((ready,extra))
            returns.append(ready)
        decisions.append(encoder)
        deliveries.append(link)
        payload.append(size)
    return dict(last=receiver,body=sum(payload),headers=n*6,ack_bytes=len(returns)*4,
                received=granted,peak=reserved(arrival+decisions,decisions+deliveries,[256]*n+payload))


def controls():
    peak_bound = [('bf16',256,0,0),('e4m3',130,5,5)]
    tile = dict(lower=0,signal=100,pre=peak_bound,received={'bf16':100,'e4m3':100})
    assert take_slot({0,1,2},1)==4
    plain = feedback([tile]*4,2,0,128,128,3,'none')
    ack = feedback([tile]*4,2,0,128,128,3,'raw_ack')
    delay = feedback([tile]*4,2,10,128,128,3,'raw_ack')
    assert plain['body']==1024 and plain['ack_bytes']==0
    assert ack['received']>0 and ack['body']<plain['body']
    assert delay['received']==0 and delay['body']==plain['body']
    extended = feedback([tile]*4,2,0,128,128,3,'all_ack')
    assert extended['ack_bytes']==12 and extended['body']<=ack['body']
    for wide in range(-16,17):
        for narrow in range(-16,17):
            bound = (wide-narrow)**2
            assert 0<=reference_credit(narrow*narrow,bound)<=wide*wide
    return 5+33**2
