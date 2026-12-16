"""Bound the capacity and deadline of a task graph with explicitly live operands."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from heapq import heappop, heappush
from itertools import combinations, product
import json
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile

from delayed_affine_readout import Task, calendar, calendar_graph, high_water, run_calendar


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/live-cut-bounds-20261216/protocol.json"


class Window(NamedTuple):
    first_birth: int
    last_birth: int
    first_death: int
    last_death: int
    duration: int
    size: int


def graph_windows(tasks, objects, deadline):
    es = []
    descendants = []
    followers = [[] for _ in tasks]
    for i, t in enumerate(tasks):
        es.append(max([t.ready, *(es[p]+tasks[p].ticks for p in t.parents)]))
        past = {i: 0}
        for p in t.parents:
            followers[p].append(i)
            for ancestor, bound in descendants[p].items():
                past[ancestor] = max(past.get(ancestor,0), bound+tasks[p].ticks)
        descendants.append(past)
    latest = [deadline-t.ticks for t in tasks]
    for i in reversed(range(len(tasks))):
        for j in followers[i]:
            latest[i] = min(latest[i], latest[j]-tasks[i].ticks)
    if any(a>b for a,b in zip(es,latest,strict=True)):
        return None
    by_port = defaultdict(list)
    for i,t in enumerate(tasks):
        by_port[t.resource].append(Window(es[i],latest[i],es[i]+t.ticks,latest[i]+t.ticks,t.ticks,1))
    live = []
    for condition, anchor, readers, size in objects:
        soon = max(es[i]+tasks[i].ticks for i in readers)
        late = max(latest[i]+tasks[i].ticks for i in readers)
        if condition == "time":
            left = right = anchor
            duration = max(0, soon-anchor)
        else:
            shift = tasks[anchor].ticks if condition == "end" else 0
            left, right = es[anchor]+shift,latest[anchor]+shift
            duration = max([0,*(descendants[i][anchor]+tasks[i].ticks-shift
                                for i in readers if anchor in descendants[i])])
        live.append(Window(left,right,soon,late,duration,size))
    return es,latest,by_port,live


def overlap(a,b,start,end):
    return max(0,min(b,end)-max(a,start))


def compulsory(window, left, right):
    # The minimum over a movable lifetime is reached at an extreme birth.
    a,b,c,d,minimum,_ = window
    last = min(b,d-minimum)
    assert a <= last and c <= d
    earliest_finish = max(c,a+minimum)
    final_finish = max(c,last+minimum)
    return min(overlap(left,right,a,earliest_finish),overlap(left,right,last,final_finish))


def checked_intervals(ports, live, deadline, all_intervals):
    if all_intervals:
        return list(combinations(range(deadline+1),2))
    events = {0,deadline}
    for window in (*live,*(window for port in ports.values() for window in port)):
        events.add(window.last_birth)
        events.add(window.first_death)
    ordered = sorted(e for e in events if 0 <= e <= deadline)
    # Include the intervals spanning every adjacent or nearby breakpoint,
    # plus full-prefix and full-suffix demand. All are necessary tests.
    spans = {(0,deadline)}
    for i,a in enumerate(ordered[:-1]):
        spans.add((a,deadline))
        if a:
            spans.add((0,a))
        spans.update((a,b) for b in ordered[i+1:i+5])
    return sorted(spans)



def released_weight(jobs, stop):
    """Maximum weight of unit terminal slots on one port before the cut."""
    available = []
    jobs = iter(sorted(jobs))
    entry = next(jobs,None)
    if entry is None:
        return 0
    weight = 0
    for slot in range(entry[0],stop):
        while entry is not None and entry[0] <= slot:
            heappush(available,-entry[1])
            entry = next(jobs,None)
        if available:
            weight -= heappop(available)
    return weight


def terminals(tasks, objects, es, live):
    items = []
    for (_,_,readers,size), w in zip(objects,live,strict=True):
        terminal = max(readers,key=lambda i:(es[i]+tasks[i].ticks,i))
        items.append((w.last_birth,terminal,size))
    return sorted(items)


def born_bytes(tasks, items, es, tick):
    readers = defaultdict(int)
    for born,terminal,size in items:
        if born > tick:
            break
        readers[terminal] += size
    ports = defaultdict(list)
    for terminal,size in readers.items():
        task = tasks[terminal]
        ports[task.resource].append((es[terminal]+task.ticks-1,size))
    retired = sum(released_weight(jobs,tick) for jobs in ports.values())
    return sum(readers.values())-retired


def completion_cut(tasks, items, es, deadline):
    # With no new mandatory births, a later cut can only allow more service.
    return max(((born_bytes(tasks,items,es,t),t)
                for t in {birth for birth,_,_ in items if 0 <= birth < deadline}),default=(0,0))


def max_deferrable(items, capacity):
    value = [0]*(capacity+1)
    for weight, size in items:
        for available in range(capacity,weight-1,-1):
            value[available] = max(value[available],value[available-weight]+size)
    return value[-1]


def pressured_cut(tasks, objects, es, live, items, deadline):
    followers = [[] for _ in tasks]
    for i, t in enumerate(tasks):
        for j in t.parents:
            followers[j].append(i)
    successors = [set((i,)) for i in range(len(tasks))]
    for i in reversed(range(len(tasks))):
        for j in followers[i]:
            successors[i].update(successors[j])
    eligible = [(anchor,size,w) for (edge,anchor,_,size),w in zip(objects,live,strict=True) if edge=="start"]
    best = (0,0)
    for time in range(deadline):
        weights = defaultdict(int)
        for anchor,size,w in eligible:
            if w.first_birth <= time < min(w.last_birth,w.first_death):
                weights[anchor] += size
        if not weights:
            continue
        start = time+1
        traffic = [min(t.ticks,max(0,es[i]+t.ticks-start)) for i,t in enumerate(tasks)]
        used = defaultdict(int)
        for t,volume in zip(tasks,traffic,strict=True):
            used[t.resource] += volume
        charged = set()
        by_port = defaultdict(list)
        for anchor,size in weights.items():
            resource = tasks[anchor].resource
            demand = 0
            for i in sorted(successors[anchor]):
                t = tasks[i]
                if t.resource != resource or i in charged:
                    continue
                charged.add(i)
                demand += t.ticks-traffic[i]
            by_port[resource].append((demand,size))
        can_defer = sum(max_deferrable(candidates,max(0,deadline-start-used[port]))
                        for port,candidates in by_port.items())
        total = born_bytes(tasks,items,es,time)+sum(weights.values())-can_defer
        if total > best[0]:
            best = total,time
    return best


def bound(tasks, objects, deadline, all_intervals=False, pressure=False):
    windows = graph_windows(tasks, objects, deadline)
    if windows is None:
        return dict(feasible_dag=False, feasible_ports=False)
    es, _, ports, live = windows
    forced = high_water([(w.last_birth,w.first_death,w.size) for w in live if w.last_birth < w.first_death])
    best, port_witness = (forced,None), None
    for a,b in checked_intervals(ports,live,deadline,all_intervals):
        span = b-a
        if port_witness is None:
            for port,windows in ports.items():
                demand = sum(compulsory(w,a,b) for w in windows)
                if demand > span:
                    port_witness = (port,a,b,demand)
                    break
        mass = sum(compulsory(w,a,b)*w.size for w in live)
        required = (mass+span-1)//span
        if required > best[0]:
            best = required,(a,b,mass)
    items = terminals(tasks,objects,es,live)
    cut = completion_cut(tasks,items,es,deadline)
    strain = pressured_cut(tasks,objects,es,live,items,deadline) if pressure and port_witness is None else None
    minimum = max(cut[0],best[0],strain[0] if strain else 0)
    return dict(feasible_dag=True, feasible_ports=port_witness is None, forced=forced,minimum=minimum,area=best[0],
                byte_witness=best[1],port_witness=port_witness,completion=cut,pressure=strain)


def occupancy(objects, start_mask, done, time):
    total = 0
    for edge, anchor, reader_mask, size in objects:
        if done & reader_mask == reader_mask:
            continue
        born = (time >= anchor if edge == "time" else
                start_mask & (1 << anchor) if edge == "start" else done & (1 << anchor))
        if born:
            total += size
    return total


def exact(tasks, objects, deadline):
    """Exhaustive synchronous dispatch, with idle allowed on every port."""
    windows = graph_windows(tasks,objects,deadline)
    if windows is None:
        return None,0
    es,ls,ports,_ = windows
    ports = {port:[i for i,t in enumerate(tasks) if t.resource == port] for port in ports}
    m = len(tasks)
    all_done = (1 << m)-1
    bits = [1 << i for i in range(m)]
    dependencies = [sum(bits[i] for i in t.parents) for t in tasks]
    converted = [(edge,anchor,sum(bits[i] for i in readers),size) for edge,anchor,readers,size in objects]
    states = {(0,()):0}
    seen = 0
    best = None
    for tick in range(deadline+1):
        next_states = {}
        for (done,running),peak in states.items():
            seen += 1
            if done == all_done:
                best = min(best,peak) if best is not None else peak
                continue
            if tick == deadline or (best is not None and peak >= best):
                continue
            active = sum(bits[i] for i,_ in running)
            started = done | active
            if any(not started & bits[i] and tick > ls[i] for i in range(m)):
                continue
            busy = {tasks[i].resource for i,_ in running}
            choices = [[None]+[i for i in indices if not started & bits[i] and es[i]<=tick<=ls[i]
                               and done & dependencies[i] == dependencies[i]]
                       for port,indices in ports.items() if port not in busy]
            for selection in product(*choices):
                now = tuple(i for i in selection if i is not None)
                now_bits = sum(bits[i] for i in now)
                used = occupancy(converted,started | now_bits,done,tick)
                next_peak = max(peak,used)
                if best is not None and next_peak >= best:
                    continue
                all_running = (*running,*((i,tasks[i].ticks) for i in now))
                complete = done | sum(bits[i] for i,left in all_running if left==1)
                waiting = tuple(sorted((i,left-1) for i,left in all_running if left>1))
                key = complete,waiting
                old = next_states.get(key)
                if old is None or next_peak < old:
                    next_states[key] = next_peak
        states = next_states
    return best,seen



def verify_schedule(tasks,objects,times,horizon,capacity):
    slots = defaultdict(list)
    for i,job in enumerate(tasks):
        start = times[i]
        finish = start+job.ticks
        assert job.ready <= start and finish <= horizon
        assert all(times[j]+tasks[j].ticks <= start for j in job.parents)
        slots[job.resource].append((start,finish))
    for port in slots.values():
        intervals = sorted(port)
        assert all(left[1] <= right[0] for left,right in zip(intervals,intervals[1:]))
    epochs = []
    for edge,anchor,readers,size in objects:
        start = anchor if edge == "time" else times[anchor]+(tasks[anchor].ticks if edge=="end" else 0)
        stop = max(times[j]+tasks[j].ticks for j in readers)
        epochs.append((start,stop,size))
    peak = high_water(epochs)
    assert peak <= capacity
    return peak,max(t+job.ticks for t,job in zip(times,tasks,strict=True))


def constructive(tasks,objects,horizon,capacity,width):
    """Search for valid schedules; exhausted beam is an unresolved outcome."""
    windows = graph_windows(tasks,objects,horizon)
    if windows is None:
        return None,0
    es,ls,by_port,_ = windows
    m = len(tasks)
    bits = [1 << i for i in range(m)]
    mask = (1 << m)-1
    by_port = {port:[i for i,t in enumerate(tasks) if t.resource==port] for port in by_port}
    deps = [sum(bits[i] for i in t.parents) for t in tasks]
    converted = [(edge,anchor,sum(bits[i] for i in readers),size) for edge,anchor,readers,size in objects]
    reads = [[] for _ in tasks]
    births = [0]*m
    for edge,anchor,readers,size in objects:
        if edge == "start":
            births[anchor] += size
        required = sum(bits[i] for i in readers)
        for i in readers:
            reads[i].append((required ^ bits[i],size))
    states = {(0,()):(0,None)}
    expanded = 0
    for tick in range(horizon+1):
        new = {}
        for (done,running),(peak,chain) in states.items():
            expanded += 1
            if done == mask:
                starts = [None]*m
                while chain:
                    old,time,picked = chain
                    for i in picked:
                        starts[i] = time
                    chain = old
                audited,finish = verify_schedule(tasks,objects,starts,horizon,capacity)
                assert audited == peak
                return dict(peak=peak,finish=finish,starts=starts),expanded
            if tick == horizon:
                continue
            running_bits = sum(bits[i] for i,_ in running)
            started = done | running_bits
            if any(not started & bits[i] and tick>ls[i] for i in range(m)):
                continue
            busy = {tasks[i].resource for i,_ in running}
            choices = []
            for port,indices in by_port.items():
                if port in busy:
                    continue
                candidates = [i for i in indices if not started & bits[i] and es[i]<=tick<=ls[i]
                              and done & deps[i] == deps[i]]
                if not candidates:
                    choices.append([None])
                    continue
                def net(i):
                    return births[i]-sum(size for required,size in reads[i] if done & required == required)
                selected = {min(candidates,key=lambda i:(ls[i],net(i),i)),
                            min(candidates,key=lambda i:(net(i),ls[i],i)), min(candidates)}
                choices.append([*sorted(selected),None])
            for actions in product(*choices):
                picked = tuple(i for i in actions if i is not None)
                now = sum(bits[i] for i in picked)
                if any(ls[i]==tick and not (started | now) & bits[i] for i in range(m)):
                    continue
                live = occupancy(converted,started | now,done,tick)
                if live > capacity:
                    continue
                pending = (*running,*((i,tasks[i].ticks) for i in picked))
                completed = done | sum(bits[i] for i,left in pending if left==1)
                waiting = tuple(sorted((i,left-1) for i,left in pending if left>1))
                key = completed,waiting
                next_peak = max(peak,live)
                old = new.get(key)
                if old is None or next_peak<old[0]:
                    new[key] = (next_peak,(chain,tick,picked))
        def priority(item):
            (done,running),(peak,_) = item
            have = done | sum(bits[i] for i,_ in running)
            urgency = sum(tasks[i].ticks/max(1,ls[i]-tick) for i in range(m) if not have & bits[i])
            return urgency,-have.bit_count(),peak
        states = dict(sorted(new.items(),key=priority)[:width])
    return None,expanded

def witnessed(tasks, objects):
    slots = run_calendar(tasks)
    span = []
    for edge,anchor,parents,size in objects:
        born = anchor if edge == "time" else slots[anchor][int(edge == "end")]
        dead = max(slots[i][1] for i in parents)
        span.append((born,dead,size))
    return max(e for _,e in slots),high_water(span)


def controls():
    n = 0
    for a,d,minimum in product(range(4),range(2,8),range(4)):
        for b,c in product(range(a,7),range(d+1)):
            pairs = [(birth, death) for birth in range(a,b+1) for death in range(c,d+1)
                     if death-birth >= minimum]
            if not pairs:
                continue
            item = Window(a,b,c,d,minimum,1)
            for left,right in combinations(range(8),2):
                assert compulsory(item,left,right) == min(overlap(left,right,birth,death) for birth,death in pairs)
                n += 1
    tasks = [Task("matrix",1,0,(),0),Task("vector",1,4,(0,),0),Task("matrix",1,2,(),1)]
    objects = [("time",0,(0,),1),("start",0,(1,),8),("time",2,(2,),6)]
    finish,peak = witnessed(tasks,objects)
    optimal,checked = exact(tasks,objects,finish)
    assert (finish,peak,optimal) == (5,14,9)
    scheduled,_ = constructive(tasks,objects,5,9,16)
    assert scheduled is not None and scheduled["peak"] == 9
    tasks = [Task("matrix",1,0,(),0),Task("matrix",1,0,(),0),Task("vector",1,1,(),0)]
    objects = [("time",0,(0,),8),("time",0,(1,),8),("time",1,(2,),12)]
    low = bound(tasks,objects,2,True)
    optimum,_ = exact(tasks,objects,2)
    assert (low["forced"],low["area"],low["minimum"],optimum) == (16,16,20,20)
    tasks = [Task("matrix",1,0,(),0),Task("matrix",1,0,(),0),Task("vector",1,4,(0,),0),
             Task("vector",1,4,(1,),0),Task("vector",1,3,(),0),Task("matrix",1,4,(),0),Task("matrix",1,5,(),0)]
    objects = [("start",0,(2,),8),("start",1,(3,),8),("time",3,(4,),12)]
    bound_pressure = bound(tasks,objects,6,True,True)
    optimum,_ = exact(tasks,objects,6)
    assert (bound_pressure["area"],bound_pressure["completion"][0],bound_pressure["minimum"],optimum) == (16,16,28,28)
    return dict(extreme_overlap_checks=n, idle_witness=(finish,peak,optimal), idle_states=checked,
                shared_port_witness=low, launch_pressure_witness=bound_pressure)


def read_case_file(path):
    with ZipFile(ROOT/path) as bundle:
        return json.loads(gzip.decompress(bundle.read("cases.json.gz")))


def fragments(source, count):
    for path in ("im2col","winograd"):
        witness = source["witnesses"][f"{path}/coallocated"]
        wide = witness["wide"]["issued"]
        chosen = witness["compact"]["issued"]
        first = next(i for i in range(len(chosen)-count+1)
                     if any(c[2] for c in chosen[i:i+count]) and not all(c[2] for c in chosen[i:i+count]))
        upper_ready = [min(a[0],b[0]) for a,b in zip(wide[first:first+count],chosen[first:first+count],strict=True)]
        offset = min(upper_ready)
        ready = [u-offset for u in upper_ready]
        permitted = [(c[2],c[0]-offset) for c in chosen[first:first+count]]
        yield path,witness["label"],first,ready,permitted


def conv_graph(path, ready, permitted, debt, chosen):
    tasks,objects = [],[]
    previous, first = None,None

    def enqueue(port,tick=1,release=0,parents=()):
        tasks.append(Task(port,tick,release,tuple(i for i in parents if i is not None),0))
        return len(tasks)-1

    for r,(narrow,published) in zip(ready,permitted,strict=True):
        if narrow and chosen:
            release = max(r,published+debt)
            encode = enqueue("vector",release=release)
            matrix = enqueue("matrix",parents=(encode,previous))
            objects.extend([("time",r,(encode,),512),("time",release,(encode,),64),("end",encode,(matrix,),256)])
        else:
            matrix = enqueue("matrix",tick=2,release=r,parents=(previous,))
            objects.append(("time",r,(matrix,),512))
        if first is None:
            first = matrix
        previous = matrix
    back = enqueue("return",tick=2 if path=="winograd" else 1,parents=(previous,))
    end = enqueue("vector",tick=2 if path=="winograd" else 1,parents=(back,))
    objects.append(("start",first,(end,),512))
    return tasks,objects


def short_graphs(spec, affine):
    for groups,early,gap,lag,scope,desc in product((1,2),range(3),(1,3),(0,3),
                                                   ("group","whole"),("resident","shared_return")):
        if groups == 1 and scope == "group" or early == 0 and desc == "shared_return":
            continue
        tasks,objects,*_ = calendar_graph(256,256,groups,1,gap,lag,1,early,scope,affine,desc)
        yield dict(family="affine",groups=groups,early=early,gap=gap,lag=lag,scope=scope,descriptor=desc),tasks,objects
    banked = read_case_file(spec["banked_evidence"])
    for path,label,first,ready,permitted in fragments(banked,spec["short_conv_packets"]):
        for chosen,debt in ((False,0),(True,0),(True,2)):
            tasks,objects = conv_graph(path,ready,permitted,debt,chosen)
            yield dict(family=path,label=label,offset=first,ready=ready,permitted=permitted,compact=chosen,debt=debt),tasks,objects


def small_audit(spec, affine):
    result = []
    for identity,tasks,objects in short_graphs(spec,affine):
        finish,peak = witnessed(tasks,objects)
        deadlines = []
        for h in range(max(1,finish-4),finish+spec["short_deadline_extension"]+1):
            lower = bound(tasks,objects,h,True,True)
            optimum,states = exact(tasks,objects,h)
            if optimum is not None:
                assert lower["feasible_ports"] and lower["minimum"] <= optimum
            if h >= finish:
                assert optimum is not None and optimum <= peak
            deadlines.append(dict(horizon=h,optimum=optimum,states=states,bound=lower))
        result.append(dict(**identity,finish=finish,peak=peak,deadlines=deadlines))
    return result


def large_audit(spec, affine):
    baseline = read_case_file(spec["affine_evidence"])
    results = []
    searched = 0
    for bank in baseline["banks"]:
        k,n = bank["k"],bank["n"]
        for group in bank["entries"]:
            g = group["groups"]
            for row in group["schedules"]:
                common = k,n,g,row["cohort"],row["gap"],row["lag"],row["epilogue"]
                verified = [calendar(*common,i,row["scope"],affine,row["descriptor"])
                            for i in range(len(row["paths"]))]
                assert verified == row["paths"]
                if any(row[key] != value for key,value in spec["whole_profiles"].items()):
                    continue
                target = row["paths"][0]["finish"]-1
                results_row = []
                for i,witness in enumerate(verified):
                    tasks,objects,*_ = calendar_graph(*common,i,row["scope"],affine,row["descriptor"])
                    pressure = row["descriptor"] == "shared_return" and row["lag"] == 4
                    at_witness = bound(tasks,objects,witness["finish"],pressure=pressure)
                    assert at_witness["feasible_ports"] and at_witness["minimum"] <= witness["peak"]
                    test = bound(tasks,objects,target,pressure=pressure)
                    if witness["finish"] <= target:
                        assert test["feasible_ports"] and test["minimum"] <= witness["peak"]
                    record = dict(witness=witness,at_witness=at_witness,target_bound=test)
                    cap = spec["constructive_capacity"]
                    if (n>k and g>1 and i>0 and searched<spec["constructive_limit"] and test["feasible_ports"]
                        and test["minimum"]<=cap and (witness["peak"]>cap or witness["finish"]>target)):
                        valid,expansions = constructive(tasks,objects,target,cap,spec["constructive_beam"])
                        record["constructive"] = dict(capacity=cap,expansions=expansions,witness=valid)
                        searched += 1
                    results_row.append(record)
                results.append(dict(bank=bank["name"],groups=g,**{j:row[j] for j in row if j!="paths"},
                                    target=target,placements=results_row))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    affine = json.loads((ROOT/spec["affine_protocol"]).read_bytes())
    examples = controls()
    small = small_audit(spec,affine)
    print(dict(controls=examples,short_graphs=len(small),short_deadlines=sum(len(row["deadlines"]) for row in small)),flush=True)
    whole = large_audit(spec,affine)
    print(dict(whole_profiles=len(whole),placements=sum(len(row["placements"]) for row in whole)),flush=True)
    output.mkdir(parents=True,exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),controls=examples,small=small,whole=whole)
    (output/"cases.json.gz").write_bytes(gzip.compress(json.dumps(report,separators=(",",":")).encode(),mtime=0))


if __name__ == "__main__":
    main()
