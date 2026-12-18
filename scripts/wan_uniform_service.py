"""A declared common issue calendar for the temporal certificate audit."""

from itertools import product

from contrast_operand_lowering import INPUT
from wan_uniform_cell import ceil


PACKETS = 9
FRAMES = 4
GROUPS = 8
VECTOR_TICKS = 4
LINK_BYTES = 16


def source_pair(frame, packet, order):
    seq = frame*PACKETS + packet if order == 'frame' else packet*FRAMES + frame
    return 2*seq+1, 2*seq+2


def code_packets(order):
    direct = [[source_pair(f, p, order)[1]+1 for p in range(PACKETS)] for f in range(FRAMES)]
    winograd = [[max(source_pair(f, p, order)[1] for f, coefficient in enumerate(row) if coefficient)+2
                 for p in range(PACKETS)] for row in INPUT]
    return direct, winograd


def issue_ready(order):
    return fragments(order,0,PACKETS)


def fragments(order, begin, end):
    branches = ((0,1,2),(1,2,3))
    wide = [tick for branch in branches for f in branch for p in range(begin,end) for tick in source_pair(f,p,order)]
    return wide, *([rows[f][p] for branch in branches for f in branch for p in range(begin,end)]
                   for rows in code_packets(order))


def finish(ready, gate):
    tick = gate
    for t in ready:
        tick = max(tick,t)+1
    return tick+VECTOR_TICKS


def latest(ready, deadline):
    if finish(ready, 0) > deadline:
        return None
    return deadline-VECTOR_TICKS-len(ready)


def descriptor_events(peaks, shift, order, compact, skip=0):
    """Use packet-closed descriptors and a separate FIFO of 16 bytes/tick."""
    arrivals = []
    for f, p, g in product(range(FRAMES), range(skip,PACKETS), range(GROUPS)):
        close = source_pair(f, p, order)[1]+1
        # Exact BF16 accumulation uses its full subnormal lattice. The 8-bit
        # variant exports one signed code and reuses the known packet peak.
        bound = peaks[f][p]*32 << shift
        size = 1 if compact else ceil(1+bound.bit_length(), 8)
        index = (f*PACKETS+p)*GROUPS+g
        arrivals.append((close,index,size))
    time = 0
    events = [(0,0)]*(FRAMES*PACKETS*GROUPS)
    for ready, index, size in sorted(arrivals):
        time = max(time,ready*LINK_BYTES)+size
        events[index] = ceil(time, LINK_BYTES), size
    return events


def snapshots(order, peaks, shift, deadlines=(0,8,24)):
    wide, direct, winograd = issue_ready(order)
    all_codes = max(max(row) for path in code_packets(order) for row in path)
    base = finish(wide, 0)
    gates = {slack: dict(wide=latest(wide, base+slack), direct=latest(direct, base+slack),
                         winograd=latest(winograd, base+slack)) for slack in deadlines}
    full_candidate = {'direct': finish(direct,0), 'winograd': finish(winograd,0)}
    observations = {v: descriptor_events(peaks,shift,order,v=='int8') for v in ('int8','exact')}
    ticks = sorted({all_codes, max(tick for tick,_ in observations['int8']),
                    max(tick for tick,_ in observations['exact']),
                    *(t for modes in gates.values() for t in modes.values() if t is not None and t >= all_codes)})
    return dict(base=base, codes=all_codes, gates=gates, completed_candidate=full_candidate, observations=observations,
                ticks=ticks)


def prefix_service(order, complete, deadlines=(0,8,24)):
    """An optimistic control: both actions reuse one physically issued BF16 prefix."""
    full_wide, _, _ = issue_ready(order)
    original_deadline = finish(full_wide,0)
    cases = []
    for count in range(PACKETS):
        prefix, *_ = fragments(order,0,count)
        wide,direct,winograd = fragments(order,count,PACKETS)
        prefix_done = finish(prefix,0)-VECTOR_TICKS
        gate = max(prefix_done,complete)
        wide_end = finish(wide,gate)
        direct_end = finish(direct,gate)
        winograd_end = finish(winograd,gate)
        action = dict(wide=wide_end,direct=direct_end,winograd=winograd_end)
        matched_wide = finish(wide,prefix_done)
        cases.append(dict(packets=count, gate=gate, wide_at_gate=wide_end,
                          narrow_at_gate={'direct':direct_end,'winograd':winograd_end},
                          original_budget={slack:all(t<=original_deadline+slack for t in action.values()) for slack in deadlines},
                          matched_budget={slack:all(t<=matched_wide+slack for t in action.values()) for slack in deadlines},
                          prefix_issues=len(prefix), narrow_issues=len(prefix)+len(direct),
                          live_suffix_bytes=(PACKETS-count)*FRAMES*256*2,
                          matched_wide_earliest=matched_wide, original_wide_earliest=original_deadline))
    return cases


def controls():
    count = 0
    for ready in product(range(4), repeat=3):
        for deadline in range(4,13):
            feasible = [s for s in range(deadline+1) if finish(ready,s) <= deadline]
            assert latest(ready,deadline) == (max(feasible) if feasible else None)
            count += 1
    for order in ('frame','packet'):
        wide,direct,winograd = issue_ready(order)
        assert len(wide)==108 and len(direct)==len(winograd)==54
        peaks = ((127,)*9,)*4
        events = descriptor_events(peaks,20,order,True)
        assert len(events)==288 and sum(b for _,b in events)==288
        assert all(t > source_pair(f,p,order)[1] for f,p,g in product(range(FRAMES),range(PACKETS),range(GROUPS))
                   for t,_ in (events[(f*PACKETS+p)*GROUPS+g],))
        prefix = prefix_service(order,0)
        assert prefix[0]['wide_at_gate']==finish(wide,0)
        assert [p['prefix_issues'] for p in prefix] == list(range(0,108,12))
        assert all(p['wide_at_gate']==p['matched_wide_earliest'] for p in prefix)
        count += 6
    return count
