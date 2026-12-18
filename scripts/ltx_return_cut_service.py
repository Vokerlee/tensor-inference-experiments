"""Model the location of both inverse passes relative to the result link."""

from collections import Counter
from functools import lru_cache
from heapq import heappop, heappush
from itertools import product

from gated_carrier_service import ceil, reserved
from inverse_state_schedule import RASTER
from ltx_banked_lowering_schedule import MODES, RHS_BYTES, matrix_requests
from ltx_return_codec import CODECS, CUTS


VEC = 512
# Per tile/panel records; result-link latches and RMS staging are separate.
RECORD = {'direct':(4,0),'planes':(1,9),'half':(5,6),'spatial':(9,0)}
ENCODER = {'fp32':0,'bf16':1,'int12':3,'int10':3,'int8':3,'e4m3':3}
ORDERS = ('tile-major','weight-major/2','weight-major/4','weight-major/8')


class Link:
    """One packed message latch at each end and one decoded-plane latch."""

    def __init__(self,width,name):
        self.write = self.read = self.decoded_free = 0
        self.bytes = self.count = 0
        self.payload = CODECS[name]
        self.encode = ENCODER[name]
        self.decode = int(name!='fp32')
        self.ticks = ceil(self.payload,width)

    def transfer(self,ready):
        copied = max(ready,self.write)+self.encode
        self.write = max(copied,self.read-self.ticks)+self.ticks
        self.read = max(self.write,self.decoded_free)+self.decode
        self.bytes += self.payload
        self.count += 1
        return copied,self.read


class Inverse:
    def __init__(self,cut,width,codec):
        self.cut = cut
        self.link = Link(width,codec)
        self.horizontal_free = self.vertical_free = 0
        self.old_source = {}
        self.old_consumer = {}
        self.work = Counter()

    def direct(self,ready):
        accepted = ready
        for _ in range(4):
            _,end = self.link.transfer(ready)
        return accepted,end

    def accept(self,token,position,ready):
        row,col = divmod(position,4)
        matrix_release = ready
        if self.cut=='planes':
            matrix_release,ready = self.link.transfer(ready)
        first = max(ready,self.horizontal_free)
        if col==3:
            # One pair belongs to each record through its previous consumer.
            release = self.old_source.get(token,0)
            first = max(first,release-1)
        self.horizontal_free = first+1
        self.work['horizontal'] += (0,1,2,1)[col]
        if self.cut=='planes':
            self.link.decoded_free = first
        else:
            matrix_release = first
        if col!=3:
            return matrix_release,None

        h = self.horizontal_free
        if self.cut=='half':
            release = self.old_consumer.get(token,0)
            _,_ = self.link.transfer(max(h,release))
            consumed,h = self.link.transfer(max(h,release))
            self.old_source[token] = consumed
        cost = (2,2,4,2)[row]
        self.work['vertical'] += (0,2,4,2)[row]
        self.vertical_free = max(h,self.vertical_free)+cost
        self.old_consumer[token] = self.vertical_free
        if self.cut!='half':
            self.old_source[token] = self.vertical_free
        end = self.vertical_free
        if row>=2 and self.cut=='spatial':
            for _ in range(2):
                _,end = self.link.transfer(self.vertical_free)
        return matrix_release,end if row==3 else None


@lru_cache(maxsize=128)
def plan(channels,panels,kind,order,issue,pitch):
    key = (MODES[kind],'aligned','split',1,pitch)
    requests,misses,_,_,packets = matrix_requests(key,channels,panels,order,RASTER if kind else ())
    rhs_ticks = ceil(RHS_BYTES,4096)
    batches = []
    for count,batch in requests:
        events = []
        earliest = duration = 0
        for available,miss,mark in batch:
            work = issue+rhs_ticks*miss
            earliest = max(earliest,available)+work
            duration += work
            if mark is not None:
                events.append((mark,earliest,duration))
                earliest = duration = 0
        assert duration==0
        batches.append((count,events))
    return batches,misses,panels*packets


def service(channels,panels,cut,codec,order,issue,pitch,width,cap):
    batches,misses,packets = plan(channels,panels,cut!='direct',order,issue,pitch)
    need_p,need_c = [cell*VEC for cell in RECORD[cut]]
    credit = min(cap//d for d in (need_p,need_c) if d)
    if max(batch for batch,_ in batches)>credit:
        return None
    engine = Inverse(cut,width,codec)
    complete = []
    launches,releases = [],[]
    final_tiles = [0]*8
    pending = []
    now = stalls = 0
    for i,(count,events) in enumerate(batches):
        while pending and (pending[0]<=now or len(pending)+count>credit):
            now = max(now,heappop(pending))
        start = now
        for mark,earliest,duration in events:
            now = max(earliest,now+duration)
            if cut=='direct':
                tile = mark
                accepted,finished = engine.direct(now)
            else:
                tile,position = mark
                accepted,finished = engine.accept((i,tile),position,now)
            stalls += accepted-now
            now = accepted
            if finished is not None:
                heappush(pending,finished)
                complete.append(finished)
                launches.append(start)
                releases.append(finished)
                final_tiles[tile] = max(final_tiles[tile],finished)
    assert len(complete)==panels*8 and all(final_tiles)
    assert engine.link.count==len(complete)*CUTS[cut]
    assert engine.link.bytes==engine.link.count*CODECS[codec]
    if cut!='direct':
        assert engine.work['horizontal']==len(complete)*16
        assert engine.work['vertical']==len(complete)*8
    peak_p = reserved(launches,releases,[need_p]*len(releases))
    peak_c = reserved(launches,releases,[need_c]*len(releases))
    assert max(peak_p,peak_c)<=cap
    norm = 0
    for release in sorted(final_tiles):
        norm = max(norm,release)+12*panels+4
    return dict(order=order,ticks=norm,link_done=engine.link.read,stall=stalls,rhs=misses*RHS_BYTES,
                payload=engine.link.bytes,operand=packets*256,peak_p=peak_p,peak_c=peak_c,
                rms_staging=32*panels*VEC)


def controls():
    checked = 0
    for cut,name in product(CUTS,CODECS):
        engine = Inverse(cut,128,name)
        if cut=='direct':
            _,tail = engine.direct(0)
        else:
            for i in range(16):
                _,tail = engine.accept((0,0),i,i)
        assert tail>=engine.link.read
        assert engine.link.count==CUTS[cut] and engine.link.bytes==CODECS[name]*CUTS[cut]
        checked += 1
    assert RECORD['planes'][0]<RECORD['half'][0]<RECORD['spatial'][0]
    return checked
