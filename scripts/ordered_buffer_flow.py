"""Solve ordered buffer lifetimes and their raw-cache constraints using integral flow."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import accumulate, product
import json
from pathlib import Path
from random import Random
from typing import NamedTuple
from zipfile import ZipFile

from banked_compact_observer import AXES, Flow, schedule, while_live
from compact_observer_feeder import peak
from conv_bank_deadlines import requests


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ordered-buffer-flow-20261217/protocol.json"


class Window(NamedTuple):
    first: int
    last: int


def agreeable(windows):
    """Both interval endpoints increase in the same declared job order."""
    return all(a.first <= b.first and a.last <= b.last for a,b in zip(windows,windows[1:]))


def minimum_cap(ceiling, solve):
    saturated = solve(ceiling)
    if saturated is None:
        return None
    low, high = 0, ceiling
    witness = saturated
    while low < high:
        mid = (low+high)//2
        candidate = solve(mid)
        if candidate is None:
            low = mid+1
        else:
            high = mid
            witness = candidate
    return low,witness


def fixed_birth_solver(births, jobs, calendars, bus, capacity, extra=()):
    """Reuse a fixed-retirement source-flow construction in reversed time."""
    if not births:
        return {} if peak(extra) <= capacity else None
    horizon = max(max(it,default=0) for it in calendars) + 1
    inverse = {i: (bank, horizon-end, horizon-max(start,births[i]))
               for i,(bank,start,end) in jobs.items()}
    if any(first >= end for _,first,end in inverse.values()):
        return None
    reversed_slots = [sorted(horizon-1-v for v in cal) for cal in calendars]
    retirement = {i:horizon+1-b for i,b in births.items()}
    other = Counter()
    for a,b,s in extra:
        other[horizon+1-b] += s
        other[horizon+1-a] -= s
    result = schedule(inverse,{},reversed_slots,bus,retention=(capacity,retirement,other))
    if result is None:
        return None
    reads,_ = result
    decoded = {i:horizon-1-slot for i,slot in reads.items()}
    assert all(births[i] <= slot and jobs[i][1] <= slot < jobs[i][2] and slot in calendars[jobs[i][0]]
               for i,slot in decoded.items())
    assert peak([*((births[i], slot+1, 1) for i,slot in decoded.items()),*extra]) <= capacity
    return decoded


def anonymous(birth, death, ingress, egress, capacity, extra=()):
    """Solve anonymous unit inventory with separate ingress and egress service."""
    n = len(birth)
    assert len(death) == n
    if not n:
        return ((),()) if peak(extra) <= capacity else None
    flow = Flow()
    begin_jobs = [flow.node() for _ in birth]
    end_jobs = [flow.node() for _ in death]
    events = sorted(set(ingress) | set(egress) | {t for a,b,_ in extra for t in (a,b)})
    queue = {}
    changes = Counter()
    for a,b,word in extra:
        changes[a] += word
        changes[b] -= word
    before, last = None, 0
    for t in events:
        available, carried = flow.node(),flow.node()
        if before is not None:
            flow.add(before,available,capacity-last)
        last += changes[t]
        if last > capacity:
            return None
        flow.add(available,carried,n)
        queue[t] = (available,carried)
        before = carried
    sources, sinks = {},{}
    for t, count in ingress.items():
        source = flow.node()
        sources[t] = source,flow.add(source,queue[t][1],count)
    for t, count in egress.items():
        sink = flow.node()
        sinks[t] = sink,flow.add(queue[t][0],sink,count)
    enter, leave = sorted(sources),sorted(sinks)
    for node, w in zip(begin_jobs,birth,strict=True):
        flow.add(0,node,1)
        for t in enter[bisect_left(enter,w.first):bisect_right(enter,w.last)]:
            flow.add(node,sources[t][0],1)
    for node, w in zip(end_jobs,death,strict=True):
        flow.add(node,1,1)
        for t in leave[bisect_left(leave,w.first):bisect_right(leave,w.last)]:
            flow.add(sinks[t][0],node,1)
    if flow.fill() != n:
        return None
    starts = tuple(t for t,(_,e) in sorted(sources.items()) for _ in range(flow.capacity[e ^ 1]))
    ends = tuple(t for t,(_,e) in sorted(sinks.items()) for _ in range(flow.capacity[e ^ 1]))
    assert len(starts) == len(ends) == n
    assert all(a < b for a,b in zip(starts,ends,strict=True))
    assert peak([*((a,b,1) for a,b in zip(starts,ends,strict=True)),*extra]) <= capacity
    return starts,ends


def ordered(birth, death, ingress, egress, capacity, extra=()):
    assert agreeable(birth) and agreeable(death)
    chosen = anonymous(birth,death,ingress,egress,capacity,extra)
    if chosen is None:
        return None
    starts,ends = chosen
    assert all(w.first <= p <= w.last for w,p in zip(birth,starts,strict=True))
    assert all(w.first <= p <= w.last for w,p in zip(death,ends,strict=True))
    return chosen


def force_raw_fifo(birth, word_release, last_user, prep_latency, raw_cap):
    """Translate raw-copy capacity into cumulative producer deadlines."""
    assert set(word_release) == set(last_user)
    copies_by_last = sorted(last_user.values())
    cuts = Counter(word_release.values())
    deadlines = [w.last for w in birth]
    total = 0
    for tick,words in sorted(cuts.items()):
        total += words
        need = total-raw_cap
        if need>0:
            i = copies_by_last[need-1]
            deadlines[i] = min(deadlines[i],tick+prep_latency)
    # With FIFO publication, deadlines imply the same bound on all earlier jobs.
    for i in reversed(range(len(deadlines)-1)):
        deadlines[i] = min(deadlines[i],deadlines[i+1])
    return [Window(w.first,last) for w,last in zip(birth,deadlines,strict=True)]


def evaluate(starts, ends, word_release, last_user, latency, sizes=None):
    raw = [(tick,starts[last_user[w]]-latency,1) for w,tick in word_release.items()]
    if sizes is None:
        sizes = [512]*len(starts)
    prepare = [(a,b,1) for a,b in zip(starts,ends,strict=True)]
    prepared_bytes = [(a,b,size) for (a,b,_),size in zip(prepare,sizes,strict=True)]
    return dict(raw=peak(raw),prepared=peak(prepare),prepared_bytes=peak(prepared_bytes),
                combined_bytes=peak([*((a,b,v*64) for a,b,v in raw),*prepared_bytes]))


def valid_slots(values, capacity):
    return all(count <= capacity.get(t,0) for t,count in Counter(values).items())


def exhaustive(birth,death,ingress,egress,extra=(),words=None,users=None,latency=0,raw_cap=None,shared=False,sizes=None):
    options_a = [[t for t in ingress if w.first <= t <= w.last] for w in birth]
    options_b = [[t for t in egress if w.first <= t <= w.last] for w in death]
    best = None
    for a in product(*options_a):
        if not valid_slots(a,ingress):
            continue
        if words is not None:
            if any(a[i]>a[i+1] for i in range(len(a)-1)):
                continue
            if any(a[users[w]]-latency < v for w,v in words.items()):
                continue
            if raw_cap is not None and peak([(v,a[users[w]]-latency,1) for w,v in words.items()]) > raw_cap:
                continue
        for b in product(*options_b):
            if valid_slots(b,egress) and all(t<u for t,u in zip(a,b,strict=True)):
                score = (evaluate(a,b,words,users,latency,sizes)['combined_bytes'] if shared
                         else peak([*((t,u,1) for t,u in zip(a,b,strict=True)),*extra]))
                candidate = score,a,b
                if best is None or candidate < best:
                    best = candidate
    return best



def shared_fifo(birth, death, ingress, egress, words, users, latency, sizes=None):
    """Joint raw/prepared peak optimum for a fixed out-of-place FIFO pipeline."""
    assert latency >= 1 and agreeable(birth) and agreeable(death)
    assert all(cap == 1 for cap in (*ingress.values(),*egress.values()))
    assert words and set(words) == set(users)
    n = len(birth)
    payload = [0,*accumulate(sizes if sizes is not None else [512]*n)]
    raw_suffix = Counter(users.values())
    consumed = [0,*accumulate(raw_suffix[i] for i in range(n))]
    arrival = Counter(words.values())
    end = max(egress)
    begin = min(min(ingress)-latency,min(arrival))
    pending_ends = list(reversed(list(accumulate(int(t in egress) for t in reversed(range(begin,end+1))))))
    live_reads = 0
    states = {(0,0,0): (0,None)}
    best, visited = None, 0
    for t, left in zip(range(begin,end+1),pending_ends,strict=True):
        live_reads += arrival[t]
        following = {}
        for (started,finished,pipeline),(highest,trail) in states.items():
            visited += 1
            if left < n-finished or (started < n and birth[started].last < t+latency):
                continue
            if finished < n and death[finished].last < t:
                continue
            previous_outputs = started-pipeline.bit_count()
            can_retire = (finished < previous_outputs and t in egress
                          and death[finished].first <= t <= death[finished].last)
            can_start = (started < n and t+latency in ingress
                         and birth[started].first <= t+latency <= birth[started].last)
            for prep,went in product(range(1+can_start),range(1+can_retire)):
                launches, retires = started+prep,finished+went
                live_raw = live_reads-consumed[launches]
                live_prepared = previous_outputs+(pipeline & 1)-retires
                if live_raw < 0 or live_prepared < 0:
                    continue
                bytes_prepared = payload[previous_outputs+(pipeline & 1)] - payload[retires]
                score = max(highest,64*live_raw+bytes_prepared)
                if best is not None and score >= best[0]:
                    continue
                trace = (trail,t,prep,went) if prep or went else trail
                if retires == n:
                    assert launches == n and pipeline == 0
                    best = score,trace
                    continue
                key = launches,retires,(pipeline >> 1) | (prep << (latency-1))
                old = following.get(key)
                if old is None or score < old[0]:
                    following[key] = score,trace
        states = following
    if best is None:
        return None,visited
    score,trace = best
    a,b = [],[]
    while trace is not None:
        trace,t,prep,went = trace
        if prep:
            a.append(t+latency)
        if went:
            b.append(t)
    a.reverse()
    b.reverse()
    assert len(a) == len(b) == n and valid_slots(a,ingress) and valid_slots(b,egress)
    assert all(w.first <= t <= w.last for w,t in zip(birth,a,strict=True))
    assert all(w.first <= t <= w.last for w,t in zip(death,b,strict=True))
    assert all(x < y for x,y in zip(a,b,strict=True))
    state = evaluate(a,b,words,users,latency,sizes)
    assert state['combined_bytes'] == score
    return dict(**state,births=a,deaths=b), visited

def controls():
    chooser = Random(6215)
    count = Counter()
    for _ in range(160):
        n = chooser.randrange(1,5)
        starts = sorted(chooser.randrange(4) for _ in range(n))
        ends = sorted(a+chooser.randrange(1,4) for a in starts)
        ingress = {t:chooser.randrange(1,3) for t in range(6) if chooser.randrange(5)}
        egress = {t:chooser.randrange(1,3) for t in range(8) if chooser.randrange(5)}
        born = [Window(s,e) for s,e in zip(starts,ends,strict=True)]
        release = sorted(chooser.randrange(1,6) for _ in range(n))
        due = sorted(t+chooser.randrange(1,4) for t in release)
        leave = [Window(a,b) for a,b in zip(release,due,strict=True)]
        extra = [(2,4,chooser.randrange(3))]
        expected = exhaustive(born,leave,ingress,egress,extra)
        observed = minimum_cap(n+peak(extra),lambda cap: ordered(born,leave,ingress,egress,cap,extra))
        assert (expected is None) == (observed is None)
        if observed is not None:
            assert observed[0] == expected[0]
        count['ordered_cases'] += 1
    for _ in range(160):
        n = chooser.randrange(1,5)
        born = [chooser.randrange(5) for _ in range(n)]
        times = [[t for t in range(8) if chooser.randrange(4)] for _ in range(3)]
        bus = chooser.choice((1,2))
        jobs = {i:(chooser.randrange(3),t,t+chooser.randrange(1,4)) for i,t in enumerate(born)}
        extra = [(1,3,chooser.randrange(3))]
        best = n+peak(extra)+1
        for cal in product(*[[t for t in times[bank] if start<=t<end] for bank,start,end in jobs.values()]):
            if len({(jobs[i][0],t) for i,t in enumerate(cal)}) != n or max(Counter(cal).values(),default=0)>bus:
                continue
            best = min(best,peak([*((b,t+1,1) for b,t in zip(born,cal,strict=True)),*extra]))
        value = minimum_cap(n+peak(extra),lambda cap: fixed_birth_solver(dict(enumerate(born)),jobs,times,bus,cap,extra))
        assert (value is None and best>n+peak(extra)) or (value is not None and value[0]==best)
        count['fixed_birth_cases'] += 1
    for _ in range(96):
        n=3
        ready = sorted(chooser.randrange(1,5) for _ in range(n))
        original = [Window(t,t+2) for t in ready]
        leave = [Window(t+1,8) for t in ready]
        words = dict(enumerate(ready))
        words.update({i+n:chooser.randrange(ready[i]+1) for i in range(n)})
        users = {i:i % n for i in words}
        cap = chooser.randrange(1,7)
        inlet,outlet = {t:1 for t in range(1,8)},{t:1 for t in range(2,9)}
        tightened = force_raw_fifo(original,words,users,0,cap)
        expected = exhaustive(original,leave,inlet,outlet,words=words,users=users,latency=0,raw_cap=cap)
        solved = minimum_cap(n,lambda c: ordered(tightened,leave,inlet,outlet,c))
        assert (expected is None) == (solved is None)
        if solved is not None:
            assert solved[0] == expected[0]
            assert evaluate(*solved[1],words,users,0)['raw'] <= cap
        count['raw_coupled_cases'] += 1
        shared_ingress = {t+1:cap_value for t,cap_value in inlet.items()}
        shared_birth = [Window(w.first+1,w.last+1) for w in original]
        optimum = exhaustive(shared_birth,leave,shared_ingress,outlet,words=words,users=users,latency=1,shared=True)
        witness,_ = shared_fifo(shared_birth,leave,shared_ingress,outlet,words,users,1)
        assert (optimum is None) == (witness is None)
        if witness is not None:
            assert witness['combined_bytes'] == optimum[0]
        sizes = [chooser.choice((256,512,1024)) for _ in range(n)]
        expected = exhaustive(shared_birth,leave,shared_ingress,outlet,words=words,users=users,latency=1,shared=True,sizes=sizes)
        variable,_ = shared_fifo(shared_birth,leave,shared_ingress,outlet,words,users,1,sizes)
        assert (expected is None) == (variable is None)
        if variable is not None:
            assert variable['combined_bytes'] == expected[0]
        count['shared_coupled_cases'] += 1
        count['heterogeneous_shared_cases'] += 1
    # Each identity is feasible alone, but both need the same ingress slot.
    b = [Window(0,1),Window(0,0)]
    d = [Window(1,1),Window(2,2)]
    assert anonymous(b,d,{0:1,1:1},{1:1,2:1},2) == ((0,1),(1,2))
    assert exhaustive(b,d,{0:1,1:1},{1:1,2:1}) is None
    count['identity_counterexamples'] += 1
    # A retirement at the birth boundary cannot consume the new transfer.
    assert ordered([Window(2,2)],[Window(2,2)],{2:1},{2:1},1) is None
    return count



def raw_lifetimes(profile,path,rules):
    width = rules['reduction_words']
    latency = 1 if path == 'im2col' else 4
    born = {word:t+1 for word,t in profile['cache_reads'].items()}
    uses = requests(6,width,width,path)
    final = {}
    for i,tick in enumerate(profile['ready']):
        for word in next(uses):
            assert born[word] <= tick-latency
            final[word] = i
    assert all(profile['last'][word] == profile['ready'][i]-latency for word,i in final.items())
    return born,final,latency


def compact_frontier(spec,rules):
    with ZipFile(ROOT/spec['banked_evidence']) as archive:
        evidence = json.loads(gzip.decompress(archive.read('cases.json.gz')))
    result = []
    for path in ('im2col','winograd'):
        case = evidence['witnesses'][f'{path}/coallocated']
        setting = tuple(case['setting'])
        profile = while_live(rules,setting,path)
        assert profile is not None
        words,users,latency = raw_lifetimes(profile,path,rules)
        ready = profile['ready']
        gap = setting[-1]
        fixed_sizes = [256 if use else 512 for _,_,use in case['compact']['issued']]
        assert len(fixed_sizes) == len(ready)
        choices = []
        cursor = ready[0]-gap
        for i,(release,(decision,_,admitted)) in enumerate(zip(ready,case['compact']['issued'],strict=True)):
            if admitted:
                release = max(release,decision)
            # Keep the original FIFO issue labels and shared preparation rate.
            release = ready[0]+((release-ready[0]+gap-1)//gap)*gap
            cursor = max(release,cursor+gap)
            choices.append(cursor)
        ends = []
        cursor = ready[0]-1
        for t in choices:
            cursor = max(cursor+2,t+1)
            if (cursor-ready[0]-1) % 2:
                cursor += 1
            ends.append(cursor)
        margin = spec['preparation_slack_packets']*gap
        horizon = max(ends[-1],profile['starts'][-1]+1)
        inlet = {t:1 for t in range(ready[0],choices[-1]+margin+1,gap)}
        outlet = {t:1 for t in range(ready[0]+1,horizon+1,2)}
        result_row = dict(path=path,label=case['label'],setting=setting,horizon=horizon,narrow=sum(v==256 for v in fixed_sizes),
                          metadata_reserve=rules['metadata_slots']*rules['metadata_bytes'])
        common_last = [min(horizon-1,t+margin) for t in choices]
        variants = [('wide_nominal',ready,[min(horizon-1,t+margin) for t in ready],None),
                    ('wide',ready,common_last,None),('gated_wide',choices,common_last,None),
                    ('gated_compact',choices,common_last,fixed_sizes)]
        for variant, releases, deadlines, sizes in variants:
            birth = [Window(first,last) for first,last in zip(releases,deadlines,strict=True)]
            death = [Window(t+1,horizon) for t in releases]
            value,states = shared_fifo(birth,death,inlet,outlet,words,users,latency,sizes)
            assert value is not None
            result_row[variant] = dict(**value,states=states)
        n,c,g,w = (result_row[k]['combined_bytes'] for k in ('wide_nominal','gated_compact','gated_wide','wide'))
        assert w <= n and w <= g and c <= g
        result.append(result_row)
    return result

def bank_profiles(spec, rules):
    cases = []
    sampled = Counter()
    for setting in product(*(spec[field] for field in AXES)):
        for path in ('im2col','winograd'):
            p = while_live(rules,setting,path)
            if p is None:
                cases.append(dict(path=path,setting=setting,infeasible_source=True))
                continue
            points = p['ready']
            born_words,last_user,latency = raw_lifetimes(p,path,rules)
            fixed_raw = peak([(t,p['last'][word],1) for word,t in born_words.items()])
            gap = setting[-1]
            jitter = gap*spec['preparation_slack_packets']
            windows = [Window(t,t+jitter) for t in points]
            ingress = {t:1 for t in range(points[0],points[-1]+jitter+1,gap)}
            canonical_end = [t+1 for t in p['starts']]
            results = []
            compare_shared = sampled[path,gap] < spec['shared_cases_per_path']//len(spec['preparation_gaps'])
            if compare_shared:
                sampled[path,gap] += 1
            for slack in spec['deadline_slack_ticks']:
                end = canonical_end[-1]+slack
                egress = {t:1 for t in range(points[0]+1,end+1,2)}
                leave = [Window(t+1,end) for t in points]
                # Preserve the canonical wide service plan as the control.
                assert all(t in egress for t in canonical_end)
                base = evaluate(points,canonical_end,born_words,last_user,latency)
                assert base['raw'] == fixed_raw
                selections = []
                for delta in spec['raw_headroom_words']:
                    raw_cap = fixed_raw+delta
                    tightened = force_raw_fifo(windows,born_words,last_user,latency,raw_cap)
                    solution = minimum_cap(len(points),lambda c: ordered(tightened,leave,ingress,egress,c))
                    assert solution is not None
                    prepared, (a,b) = solution
                    assert prepared <= base['prepared']
                    data = evaluate(a,b,born_words,last_user,latency)
                    assert data['raw']<=raw_cap and data['prepared']==prepared
                    selections.append(dict(raw_cap=raw_cap, prepared=prepared, **{k:v for k,v in data.items() if k not in ('prepared','prepared_bytes')},
                                           births=a, deaths=b))
                order = [x['prepared'] for x in selections]
                assert order == sorted(order,reverse=True)
                result = dict(slack=slack,deadline=end,control=base,choices=selections)
                if compare_shared:
                    optimum, states = shared_fifo(windows,leave,ingress,egress,born_words,last_user,latency)
                    assert optimum is not None
                    assert optimum['combined_bytes'] <= min(base['combined_bytes'],*(c['combined_bytes'] for c in selections))
                    result['shared_exact'] = dict(**optimum,states=states)
                results.append(result)
            cases.append(dict(path=path,setting=setting,infeasible_source=False,raw_words=len(born_words),packets=len(points),cases=results))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    rules = json.loads((ROOT/spec['banked_protocol']).read_bytes())
    checked = controls()
    print(dict(controls=checked),flush=True)
    cases = bank_profiles(spec,rules)
    compact = compact_frontier(spec,rules)
    print(dict(profiles=len(cases),compact_patterns=len(compact),infeasible_source=sum(r['infeasible_source'] for r in cases)),flush=True)
    output.mkdir(parents=True,exist_ok=False)
    data = dict(protocol_sha256=sha256(protocol).hexdigest(),controls=checked,cases=cases,compact=compact)
    (output/'cases.json.gz').write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))


if __name__ == '__main__':
    main()
