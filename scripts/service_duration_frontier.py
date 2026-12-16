"""Optimize FIFO publication with heterogeneous matrix service and a fixed format mask."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import accumulate, product
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from banked_compact_observer import while_live
from bf16_common_lattice import grouped
from compact_observer_feeder import peak
from conv_budgeted_issues import UNIT, blocks, round_group, weights
from conv_finite_format import PRODUCT_UNIT, exact_receive, ordered_sum, rn, rounded_receive
from conv_receiver_energy import dot
from ordered_buffer_flow import Window, raw_lifetimes


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/service-duration-frontier-20261217/protocol.json"


def output_ready(milestones, returns, epilogue):
    clock = output = 0
    for end in milestones:
        clock = max(clock,end)+returns
        output = max(output,clock)+epilogue
    return output


def internal_deadlines(finish, tiles, returns, epilogue):
    """Invert the two downstream FIFO service recurrences exactly."""
    return [finish-returns-epilogue-(tiles-1-j)*max(returns,epilogue) for j in range(tiles)]


def last_finish(deadlines, per_tile):
    return tuple(c for c in deadlines for _ in range(per_tile))


def calendar_peak(birth, duration, sizes, words, users, latency, reserve, begins):
    raw = [(r,birth[users[w]]-latency,64) for w,r in words.items()]
    operands = [(b,i+d,v) for b,i,d,v in zip(birth,begins,duration,sizes,strict=True)]
    return peak(raw+operands)+reserve


def earliest_publication(releases, period, origin):
    previous = origin-period
    publications = []
    for first in releases:
        ready = origin+((first-origin+period-1)//period)*period
        previous = max(ready,previous+period)
        publications.append(previous)
    return publications


def issue_immediately(publications,duration):
    issue = 0
    begins = []
    for release,d in zip(publications,duration,strict=True):
        start = max(release,issue)
        begins.append(start)
        issue = start+d
    return begins


def greedy(birth, duration, period, origin):
    publications = earliest_publication([w.first for w in birth],period,origin)
    assert all(t<=w.last for t,w in zip(publications,birth,strict=True))
    return publications,issue_immediately(publications,duration)


def descriptor_limit(raw, issued, mask, duration, period, origin, target, returns, epilogue, per_tile):
    """Largest equal descriptor service time with unbounded state and no latest birth bounds."""
    tiles = len(duration)//per_tile
    internal = last_finish(internal_deadlines(target,tiles,returns,epilogue),per_tile)
    late = [end-issue for end,issue in zip(internal,duration,strict=True)]
    for i in reversed(range(len(late)-1)):
        late[i] = min(late[i],late[i+1]-duration[i])
    late = [origin+(t-origin)//period*period for t in late]
    for i in reversed(range(len(late)-1)):
        late[i] = min(late[i],late[i+1]-period)
    if any(r>limit for r,limit in zip(raw,late,strict=True)):
        return -1
    selected = [i for i,use in enumerate(mask) if use]
    service = min(((late[i]-issued[j][0])//(k-l+1)
                   for k,i in enumerate(selected) for l,j in enumerate(selected[:k+1])),default=9999)
    service = max(-1,service)
    for ticks in {0, max(0,service), max(0,service+1)}:
        births = earliest_publication(gated_ready(raw,issued,mask,ticks),period,origin)
        starts = issue_immediately(births,duration)
        finishes = [starts[i]+duration[i] for i in range(per_tile-1,len(duration),per_tile)]
        assert (output_ready(finishes,returns,epilogue)<=target)==(ticks<=service)
    return service


def exact(birth, duration, sizes, words, users, latency, period, origin, milestones, per_tile, reserve):
    """Minimize the peak bytes for one internal deadline on a fixed mask."""
    n = len(birth)
    deadlines = last_finish(milestones,per_tile)
    assert latency>=1 and len(deadlines)==n and len(sizes)==n and len(duration)==n
    if deadlines[0]<0:
        return None,0
    # Suffix service makes the latest feasible external issue start explicit.
    latest = [end-d for end,d in zip(deadlines,duration,strict=True)]
    for j in reversed(range(n-1)):
        latest[j] = min(latest[j],latest[j+1]-duration[j])
    begin = min(min(words.values()),origin-latency)
    if latest[0]<begin:
        return None,0
    by_last = Counter(users.values())
    consumed = [0,*accumulate(by_last[j] for j in range(n))]
    output_sizes = [0,*accumulate(sizes)]
    arrivals = Counter(words.values())
    # State is (preparation launches, matrix completions, publication pipe, issue remaining).
    states = {(0,0,0,0):(0,None)}
    useful, visited = None,0
    live_reads = 0
    for t in range(begin,deadlines[-1]+1):
        live_reads += arrivals[t]
        following = {}
        for (prepared,done,pipe,left),(highest,trail) in states.items():
            visited += 1
            if done==n:
                assert prepared==n and pipe==0 and left==0
                if useful is None or highest<useful[0]:
                    useful = highest,trail
                continue
            if useful is not None and highest>=useful[0]:
                continue
            if t==deadlines[-1] or (left==0 and t>latest[done]) or (left and t+left>deadlines[done]):
                continue
            if prepared<n and birth[prepared].last<t+latency:
                continue
            published = prepared-pipe.bit_count()+(pipe & 1)
            launch_allowed = (prepared<n and (t+latency-origin)%period==0
                              and birth[prepared].first<=t+latency<=birth[prepared].last)
            # With a fixed FIFO mask and fixed births, starting the next ready
            # matrix issue immediately only frees its storage earlier.
            issue = left==0 and published>done
            next_left = (duration[done] if issue else left)
            consumed_now = next_left==1
            awaiting = max(0,next_left-1)
            next_done = done+consumed_now
            for launch in range(1+launch_allowed):
                count = prepared+launch
                raw = live_reads-consumed[count]
                if raw<0:
                    continue
                at_cut = 64*raw + output_sizes[published]-output_sizes[done]+reserve
                bound = max(highest,at_cut)
                if useful is not None and bound>=useful[0]:
                    continue
                key = count,next_done,(pipe >> 1)|(launch << (latency-1)),awaiting
                old = following.get(key)
                if old is None or bound<old[0]:
                    record = (trail,t,launch,issue) if launch or issue else trail
                    following[key] = bound,record
        states = following
        if not states:
            break
    if useful is None:
        return None,visited
    size,trace = useful
    a,b = [],[]
    while trace is not None:
        trace,t,launch,issue = trace
        if launch:
            a.append(t+latency)
        if issue:
            b.append(t)
    a.reverse()
    b.reverse()
    assert len(a)==len(b)==n
    assert all(w.first<=t<=w.last for w,t in zip(birth,a,strict=True))
    assert all(y-x>=period for x,y in zip(a,a[1:]))
    assert all((t-origin)%period==0 for t in a)
    assert all(a[i]<=b[i] and b[i]+duration[i]<=deadlines[i] for i in range(n))
    assert all(b[i]+duration[i]<=b[i+1] for i in range(n-1))
    assert all(words[w]<=a[users[w]]-latency for w in words)
    assert calendar_peak(a,duration,sizes,words,users,latency,reserve,b)==size
    return dict(bytes=size,births=a,begins=b,matrix_ends=[b[i]+duration[i] for i in range(per_tile-1,n,per_tile)]),visited


def exact_finish(birth,duration,sizes,words,users,latency,period,origin,returns,epilogue,per_tile,reserve,cap,ceiling,cache):
    tiles = len(birth)//per_tile
    if cap is not None and cap<min(sizes)+reserve:
        return None
    low = output_ready([origin+sum(duration[:i]) for i in range(per_tile,len(duration)+1,per_tile)],returns,epilogue)
    high = ceiling
    def query(horizon):
        if horizon not in cache:
            ends = internal_deadlines(horizon,tiles,returns,epilogue)
            cache[horizon] = exact(birth,duration,sizes,words,users,latency,period,origin,ends,per_tile,reserve)
        return cache[horizon][0]

    found = query(high)
    if found is None or cap is not None and found['bytes']>cap:
        return None
    while low<high:
        mid = (low+high)//2
        result = query(mid)
        if result is None or cap is not None and result['bytes']>cap:
            low = mid+1
        else:
            high = mid
            found = result
    actual = output_ready(found['matrix_ends'],returns,epilogue)
    assert actual==low
    return dict(finish=actual,**found)


def independent_control():
    rng = Random(87)
    checks = 0
    for _ in range(32):
        n = 4
        lag = rng.choice((1,2,3))
        duration = [rng.choice((1,2)) for _ in range(n)]
        sizes = [rng.choice((256,512)) for _ in range(n)]
        opens = sorted(rng.randrange(lag,lag+5) for _ in range(n))
        birth = [Window(t,t+2) for t in opens]
        words = dict(enumerate(t-lag for t in opens))
        users = {i:i for i in range(n)}
        horizon = rng.randrange(11,17)
        r,v = rng.choice((1,2,3)),rng.choice((1,2,3))
        ends = internal_deadlines(horizon,2,r,v)
        best = None
        def visit(index, previous, published, issues):
            nonlocal best,checks
            if index==n:
                checks += 1
                dest = [issues[1]+duration[1],issues[3]+duration[3]]
                assert (output_ready(dest,r,v)<=horizon)==all(a<=b for a,b in zip(dest,ends,strict=True))
                if output_ready(dest,r,v)<=horizon:
                    value = calendar_peak(published,duration,sizes,words,users,lag,0,issues)
                    best = value if best is None else min(best,value)
                return
            for release in range(max(birth[index].first,published[-1]+1 if published else 0),birth[index].last+1):
                for issue in range(max(previous,release),horizon-duration[index]+1):
                    visit(index+1,issue+duration[index],(*published,release),(*issues,issue))
        visit(0,0,(),())
        result,_ = exact(birth,duration,sizes,words,users,lag,1,lag,ends,2,0)
        assert (result is None) == (best is None)
        if result is not None:
            assert result['bytes']==best
    return checks


def finite_check(path, tiles, family, outputs, mask, k):
    per_tile = len(mask)//len(tiles)
    rounding = lambda x: rn(x,24,-149,PRODUCT_UNIT)
    records = []
    for index, tile in enumerate(tiles):
        filters = weights(len(tile)//8,outputs,family)
        references = [[] for _ in range(outputs)]
        subissues = [[] for _ in range(outputs)]
        for j,(row,kernel,_) in enumerate(blocks(tile,filters,outputs,path)):
            front = [rn(value,8,-133,UNIT) for value in row]
            use = mask[index*per_tile+j]
            if use:
                delta = round_group(front,8)[1]
                operand = [a+b for a,b in zip(front,delta,strict=True)]
                width = 256
            else:
                operand,width = front,128
            for lane,w in enumerate(kernel):
                references[lane].append(dot(row,w))
                subissues[lane].append([dot(operand[pos:pos+width],w[pos:pos+width]) for pos in range(0,len(row),width)])
        assert len(references[0])==per_tile
        errors,amplitude = [],0
        for lane,group in enumerate(subissues):
            ref = exact_receive(path,references[lane])
            if path=='winograd':
                got = rounded_receive(path,[ordered_sum(block,rounding) for block in group])
            else:
                got = [ordered_sum([x for block in group[i:i+9] for x in block],rounding)
                       for i in range(0,len(group),9)]
            errors.extend(abs(a-b) for a,b in zip(ref,got,strict=True))
            amplitude = max(amplitude,max(map(abs,ref)))
        amplitude = max(amplitude,1 << -PRODUCT_UNIT)
        records.append(dict(error=max(errors),amplitude=amplitude,passes=max(errors)*k<=amplitude))
    return records


def witness_inputs(spec, bank):
    wd = json.loads((ROOT/bank['source_protocol']).read_bytes())
    wd.update(position_starts=[[0,0],[0,2]],patch_limit=1)
    with ZipFile(ROOT/spec['banked_evidence']) as archive:
        evidence = json.loads(gzip.decompress(archive.read('cases.json.gz')))
    cache = {}
    for mechanism, case in evidence['witnesses'].items():
        path = mechanism.split('/')[0]
        label,family = case['label']
        if label not in cache:
            archive = next(a for a in wd['archives'] if a[0]==label)
            cache[label] = [[(lo >> 16, hi >> 16) for lo,hi in words]
                            for key,words in grouped(archive,wd) if key[5]==0]
        tiles = cache[label]
        assert len(tiles)==2
        mask = [use for _,_,use in case['compact']['issued']]
        key = path,tuple(case['setting'])
        yield mechanism,key,case,mask,tiles,wd['active_outputs'],family


def gated_ready(base, issued, mask, charge):
    """Extra ordered descriptor service, after the archived decision witness."""
    result = []
    descriptor = 0
    for p,(decision,_,used),active in zip(base,issued,mask,strict=True):
        assert used==active
        if active:
            descriptor = max(descriptor,decision)+charge
            p = max(p,descriptor)
        result.append(p)
    return result


def replay(spec,bank):
    profiles = {}
    rows = []
    for name,key,case,mask,tiles,outputs,family in witness_inputs(spec,bank):
        path,setting = key
        if key not in profiles:
            profiles[key] = while_live(bank,setting,path)
        profile = profiles[key]
        assert profile is not None
        profile = dict(profile, cache_reads={tuple(w):tick for w,tick in case['reads']})
        words,users,latency = raw_lifetimes(profile,path,bank)
        assert peak([(t,profile['last'][w],64) for w,t in words.items()])==case['compact']['source_peak']
        ready = profile['ready']
        origin,period = ready[0],setting[-1]
        per_tile = profile['per_tile']
        returns,epilogue = (32,16) if path=='winograd' else (8,4)
        result_bytes = 10240 if path=='winograd' else 2048
        assert 2*result_bytes <= bank['result_budget']
        n = len(ready)
        zero = finite_check(path,tiles,family,outputs,[False]*n,spec['tolerance_denominator'])
        mixed = finite_check(path,tiles,family,outputs,mask,spec['tolerance_denominator'])
        qualified = all(r['passes'] for r in mixed)
        for charge in spec['metadata_extra_service_ticks']:
            gates = gated_ready(ready,case['compact']['issued'],mask,charge)
            absolute = [g+period*spec['preparation_slack_packets']
                        for g in earliest_publication(gates,period,origin)]
            widths = [256 if use else 512 for use in mask]
            durations = [1 if use else 2 for use in mask]
            reserve = bank['metadata_slots']*bank['metadata_bytes']
            menu = [('wide',ready,[2]*n,[512]*n,0),('gated_wide',gates,[2]*n,[512]*n,reserve),
                    ('packed_serial',gates,[2]*n,widths,reserve),('compact',gates,durations,widths,reserve)]
            ceilings = []
            for _,visible,ticks,_,_ in menu:
                birth = [Window(first,last) for first,last in zip(visible,absolute,strict=True)]
                _,begins = greedy(birth,ticks,period,origin)
                ends = [begins[i]+ticks[i] for i in range(per_tile-1,n,per_tile)]
                ceilings.append(output_ready(ends,returns,epilogue))
            ceiling = max(ceilings)+spec['finish_slack_ticks']
            variants = {}
            for mode,visible,ticks,sizes,extra in menu:
                birth = [Window(first,last) for first,last in zip(visible,absolute,strict=True)]
                cache = {}
                fronts = {}
                for cap in [*spec['capacities_bytes'],None]:
                    floors = exact_finish(birth,ticks,sizes,words,users,latency,period,origin,returns,epilogue,per_tile,
                                            extra,cap,ceiling,cache)
                    fronts[str(cap)] = floors
                _,begin_times = greedy(birth,ticks,period,origin)
                ends = [begin_times[i]+ticks[i] for i in range(per_tile-1,n,per_tile)]
                assert fronts['None']['finish']==output_ready(ends,returns,epilogue)
                variants[mode] = dict(frontiers=fronts,issues=sum(ticks),traffic=sum(sizes),metadata_bytes=64*sum(mask) if extra else 0,
                                      states=sum(value[1] for value in cache.values()))
            for cap in [*spec['capacities_bytes'],None]:
                key_cap = str(cap)
                wide = variants['wide']['frontiers'][key_cap]
                gated = variants['gated_wide']['frontiers'][key_cap]
                packed = variants['packed_serial']['frontiers'][key_cap]
                compact = variants['compact']['frontiers'][key_cap]
                if gated is not None:
                    assert wide is not None and wide['finish']<=gated['finish']
                    assert packed is not None and packed['finish']<=gated['finish']
                if packed is not None:
                    assert compact is not None and compact['finish']<=packed['finish']
            wide_finish = variants['wide']['frontiers']['None']['finish']
            maximum_charge = descriptor_limit(ready,case['compact']['issued'],mask,durations,period,origin,
                                              wide_finish-1,returns,epilogue,per_tile)
            shorter = variants['compact']['frontiers']['None']['finish']<wide_finish
            assert shorter==(charge<=maximum_charge)
            rows.append(dict(name=name,label=case['label'],setting=setting,charge=charge,gate=qualified,finite_wide=zero,
                             finite_compact=mixed,narrow=sum(mask),ceiling=ceiling,descriptor_limit=maximum_charge,variants=variants))
            print(name,charge,qualified,{m:r['frontiers']['None']['finish'] for m,r in variants.items()},flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output = parser.parse_args().output
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    bank = json.loads((ROOT/spec['banked_protocol']).read_bytes())
    checks = independent_control()
    print(dict(exhaustive_schedules=checks),flush=True)
    rows = replay(spec,bank)
    output.mkdir(parents=True,exist_ok=False)
    record = dict(protocol_sha256=sha256(protocol).hexdigest(),checks=checks,rows=rows)
    (output/'cases.json.gz').write_bytes(gzip.compress(json.dumps(record,separators=(',',':')).encode(),mtime=0))


if __name__ == '__main__':
    main()
