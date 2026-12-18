"""Price a reversible early return with fixed per-site record reservations."""

from heapq import heappop, heappush
from itertools import product

from gated_carrier_service import ceil, reserved
from ltx_return_cut_service import ORDERS, VEC, guarded_service, plan, service
from ltx_return_refinement import BASE, TAIL_LIMIT, WORDS


P_RECORD = 4096
C_RECORD = 4096
P_SCRATCH = 2*VEC+BASE
C_SCRATCH = VEC
TAG = 2


class Return:
    def __init__(self,width,summary):
        self.width = width
        self.summary = summary
        self.h = self.v = self.link = self.scratch = self.check = self.decode = 0
        self.return_bytes = 0

    def send(self,start,size):
        self.link = max(self.link,start)+ceil(size,self.width)
        self.return_bytes += size
        return self.link

    def plane(self,position,ready,tails,mask,selection):
        row,col = divmod(position,4)
        accepted = max(ready,self.h)
        if col==3:
            accepted = max(accepted,self.scratch-1)
        self.h = accepted+1
        if col!=3:
            return accepted,None

        scan = self.h
        for _ in range(2):
            scan += self.summary
            self.scratch = self.send(scan,BASE)
        if row!=3:
            return accepted,None

        self.check = max(self.check,scan)+selection
        tag = self.send(self.check,TAG)
        # Discard each consumed pair of bases before using its two decoded
        # vectors. Do not retain all reconstructed FP32 vectors at the sink.
        release = tag
        for r in range(4):
            t = release
            for i in (2*r,2*r+1):
                if mask&(1<<i):
                    t = self.send(t,tails[i])
            self.decode = max(self.decode,t)+2
            self.v = max(self.v,self.decode)+(2,2,4,2)[r]
            release = self.v
        return accepted,release


def staged(channels,panels,items,divisor,order,width,cap,summary,selective=False):
    batches,misses,_ = plan(channels,panels,1,order,1,1)
    credit = min((cap-P_SCRATCH)//P_RECORD,(cap-C_SCRATCH)//C_RECORD)
    if max(c for c,_ in batches)>credit:
        return None
    engine = Return(width,summary)
    indices = {(x['tile'],x['panel']):x for x in items}
    ready = [0]*8
    now = blocked = 0
    pending = []
    opened,closed = [],[]
    for batch,(count,events) in enumerate(batches):
        while pending and (pending[0]<=now or len(pending)+count>credit):
            now = max(now,heappop(pending))
        start = now
        panel = batch//(8//count) if order.startswith('weight-major/') else batch%panels
        for (tile,pos),earliest,duration in events:
            release = max(earliest,now+duration)
            item = indices[tile,panel]
            mask = item['selective'][divisor] if selective else (0 if item['admitted'][divisor] else 255)
            now,finish = engine.plane(pos,release,item['tail'],mask,4 if selective else 1)
            blocked += now-release
            if finish is not None:
                ready[tile] = max(ready[tile],finish)
                heappush(pending,finish)
                opened.append(start)
                closed.append(finish)

    norm = 0
    for done in sorted(ready):
        norm = max(norm,done)+panels*12+4
    expected = 0
    for item in items:
        mask = item['selective'][divisor] if selective else (0 if item['admitted'][divisor] else 255)
        expected += 8*BASE+TAG+sum(size for i,size in enumerate(item['tail']) if mask&(1<<i))
    assert expected==engine.return_bytes
    peak = reserved(opened,closed,[P_RECORD]*len(opened))
    assert peak+P_SCRATCH<=cap and peak+C_SCRATCH<=cap
    return dict(order=order,ticks=norm,rhs=misses*33280,payload=expected,
                peak_p=peak+P_SCRATCH,peak_c=peak+C_SCRATCH,blocked=blocked)


def timing(cases):
    records = []
    for case in cases:
        channels,panels = case['channels'],case['panels']
        items = case['items']
        for k,cap,width,scan in product((128,256),(16,36,64),(64,128),(1,3)):
            formats = ['bf16' if x['admitted'][k] else 'fp32' for x in items]
            staged_paths = [staged(channels,panels,items,k,o,width,cap*1024,scan) for o in ORDERS]
            selective_paths = [staged(channels,panels,items,k,o,width,cap*1024,scan,True) for o in ORDERS]
            guarded_paths = [guarded_service(channels,panels,'half',formats,o,width,cap*1024,scan) for o in ORDERS]
            candidates = {}
            for mode,paths in (('staged',staged_paths),('selective',selective_paths),('late',guarded_paths)):
                candidates[mode] = min((x for x in paths if x is not None),
                                       key=lambda x:(x['ticks'],x['rhs'],x['order']))
            for name,cut,fmt in (('half_int12','half','int12'),('half_bf16','half','bf16'),
                                 ('spatial_int12','spatial','int12'),('direct_fp32','direct','fp32')):
                times = [service(channels,panels,cut,fmt,o,1,1,width,cap*1024) for o in ORDERS]
                candidates[name] = min((x for x in times if x is not None),key=lambda x:(x['ticks'],x['rhs'],x['order']))
            records.append(dict(operator=case['operator'],divisor=k,cap=cap,width=width,scan=scan,paths=candidates))
    return records


def controls():
    checked = 0
    assert 3*VEC+8*(TAIL_LIMIT+WORDS)<=P_RECORD
    assert max([8*BASE,*((6-2*r)*BASE+(4 if r==0 else 6)*VEC for r in range(4))])<=C_RECORD
    for width,admit,tail in product((64,128),(False,True),(2,67,274)):
        engine = Return(width,1)
        for t in range(16):
            _,finish = engine.plane(t,t,[tail]*8,0 if admit else 255,1)
        assert finish>=engine.link
        assert engine.return_bytes==8*BASE+TAG+(0 if admit else 8*tail)
        checked += 1
    return checked+2
