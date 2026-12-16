"""Check pair receivers by independent spatial and planar constructions."""

import argparse
from collections import Counter
import gzip
from itertools import combinations, product
import json
from math import isqrt
from pathlib import Path

from audit_conv_receiver_energy import TAPS, actual_blocks, shared_blocks
from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_receiver_schedule import verify_receiver_storage
from conv_receiver_energy import inputs
from conv_receiver_schedule import compile_program


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/conv-monotone-pair-20261216/protocol.json"
LINK = ROOT / "data/conv-arbitrated-link-20261216/protocol.json"
JOINS = ("contrast", "sum")


def change(x,y,zx,zy,sign):
    return max(0, 2*zx+x) - max(0, 2*zx) + sign*(max(0, 2*zy+y) - max(0, 2*zy))


def arrangement(zx,zy,radii,join,both=False):
    a,b,d,s = radii
    sign = -1 if join == "contrast" else 1
    constraints = [(1,0,a),(-1,0,a),(0,1,b),(0,-1,b)]
    if sign == -1 or both:
        constraints += [(1,-1,d),(-1,1,d)]
    if sign == 1 or both:
        constraints += [(1,1,s),(-1,-1,s)]
    boundaries = [*constraints,(1,0,-zx),(0,1,-zy)]
    best = 0
    for (a0,a1,p),(b0,b1,q) in combinations(boundaries, 2):
        det = a0*b1-a1*b0
        if not det:
            continue
        x,y = 2*(p*b1-a1*q)//det, 2*(a0*q-p*b0)//det
        if all(u*x+v*y <= 2*c for u,v,c in constraints):
            best = max(best,abs(change(x,y,zx,zy,sign)))
    return best


def edge_extremum(zx,zy,generators,join):
    a,b,c,d = generators
    sign = -1 if join == "contrast" else 1
    candidates = []
    for side in (-1,1):
        if sign == -1:
            x,y,slope,extent = side*(a+d),-side*(b+d),1,c
        else:
            x,y,slope,extent = side*(a+c),side*(b+c),-1,d
        for position in (-extent,extent, -zx-x, slope*(-zy-y)):
            if -extent <= position <= extent:
                candidates.append(abs(change(2*(x+position),2*(y+slope*position),zx,zy,sign)))
    return max(candidates)


def ceil_root(value):
    floor = isqrt(value)
    return floor + (floor*floor != value)


def independent_atom(left,right,energy,structured):
    aa, bb = [sum(x*x for x in row) for row in (left,right)]
    if structured:
        if not bb:
            return [ceil_root(energy*aa),0,0,0]
        if not aa:
            return [0,ceil_root(energy*bb),0,0]
        moment = sum(a*b for a,b in zip(left,right,strict=True))
        assert aa == bb and abs(moment) == aa
        spread = ceil_root(energy*aa)
        return [0,0,spread if moment > 0 else 0,spread if moment < 0 else 0]
    ab = sum(a*b for a,b in zip(left,right,strict=True))
    return [ceil_root(energy*norm) for norm in (aa,bb,aa+bb-2*ab,aa+bb+2*ab)]


def box_bound(zx,zy,a,b,join):
    sign = -1 if join == "contrast" else 1
    return max(abs(change(2*hand*a,2*hand*sign*b,zx,zy,sign)) for hand in (-1,1))


def audit_one(path, prepared, result, reference, cfg, counts):
    structured = path != "shared"
    size = len(reference)//2
    projections, exact = [], []
    for matrix,error,_ in prepared:
        energy = sum(x*x for x in error)
        projections.append([independent_atom(matrix[j],matrix[j+1],energy,structured)
                            for j in range(0,len(reference),2)])
        exact.append([sum(x*y for x,y in zip(row,error,strict=True)) for row in matrix])
    elapsed = [[0]*4 for _ in range(size)]
    stage_values = [0]*len(reference)
    for position, packet in enumerate([None,*result["order"][path]]):
        if packet is not None:
            elapsed = [[a+b for a,b in zip(old,new,strict=True)]
                       for old,new in zip(elapsed,projections[packet],strict=True)]
            stage_values = [a+b for a,b in zip(stage_values,exact[packet],strict=True)]
        for bias,join in product(("relu","threshold"),JOINS):
            case = f"{bias}/{join}"
            values = [0,0,0]
            for i, projection in enumerate(elapsed):
                x,y = reference[2*i:2*i+2]
                if bias == "threshold":
                    anchor = reference[4*(i//2)+1]
                    x -= anchor
                    y -= anchor
                e,f = stage_values[2*i:2*i+2]
                if structured:
                    a,b,c,d = projection
                    simple = box_bound(x,y,a+c+d,b+c+d,join)
                    coupled = edge_extremum(x,y,projection,join)
                else:
                    a,b,_,_ = projection
                    simple = box_bound(x,y,a,b,join)
                    coupled = arrangement(x,y,projection,join)
                actual = abs(change(2*e,2*f,x,y,-1 if join=="contrast" else 1))
                assert actual <= coupled <= simple
                values = [max(a,b) for a,b in zip(values,[simple,coupled,actual],strict=True)]
                counts["coordinate_checks"] += 1
            assert values == result["stages"][path][position][case]
            if values[1] < values[0]:
                counts[f"{result['bits']}/{path}/{case}/tighter"] += 1
            counts[f"{result['bits']}/{path}/{case}/prefixes"] += 1

    selected = {}
    stages = result["stages"][path]
    for view,k in product(stages[0],cfg["denominators"]):
        options = [max(i for i,stage in enumerate(stages) if stage[view][j]*k <= 2*result["amplitude"])
                   for j in range(3)]
        selected[f"{view}/{k}"] = options
        label = f"{result['bits']}/{path}/{view}/{k}"
        counts[label+"/expanded"] += options[1] > options[0]
        counts[label+"/box_prefixes"] += options[0]
        counts[label+"/strip_prefixes"] += options[1]
        counts[label+"/realized_prefixes"] += options[2]
    assert selected == result["selection"][path]


def costs(result,spec,totals,samples):
    for (label,direct),denominator in product(result["selection"]["im2col"].items(),("external","local","raw")):
        wino = result["selection"]["winograd"][label]
        returns_direct, returns_wino = (4,16) if denominator=="external" else (4,4)
        scores = []
        for j in range(3):
            di, wi = 72-direct[j],32-wino[j]
            if denominator=="raw":
                dd, ww = 768*di,768*wi
            else:
                dd, ww = 256*di+512*returns_direct,256*wi+512*returns_wino
            scores.append(dd-ww)
        scope = f"{result['bits']}/{label}/{denominator}"
        for i,name in enumerate(("box","strip","realized")):
            winner = "im2col" if scores[i]<0 else "winograd" if scores[i]>0 else "tie"
            totals[f"{scope}/{name}/{winner}"] += 1
        if scores[0]*scores[1] < 0:
            totals[f"{scope}/strict_crossover"] += 1
            samples.setdefault(scope,dict(key=result["key"], family=result["family"], bits=result["bits"],
                                          direct=direct, winograd=wino, differences=scores))


def weaker_bound(program, ticks):
    ready = {}
    work = 0
    for i, event in enumerate(program.events):
        service = event.duration
        if event.kind in ("F", "R"):
            service = ticks
            work += service
        ready[i] = service + max([ready[j] + lag for j, lag in event.parents] or [0])
    return max(work, max(ready.values()))


def timing(data,cfg,counts,samples):
    targets = {}
    for case in data["cases"]:
        if case["bits"] == 8:
            scope = "relu/contrast/32"
            a,b = [case["selection"][path][scope] for path in ("im2col","winograd")]
            if (a[0]-b[0]-16)*(a[1]-b[1]-16) < 0:
                targets[tuple(case["key"]),case["family"]] = case
    settings = cfg["timing"]
    link = json.loads(LINK.read_bytes())
    found = set()
    outcomes = {}
    for record in data["timed"]:
        key = tuple(record["key"]),record["family"]
        row = targets[key]
        mode, policy, rate = record["mode"], record["policy"], record["rate"]
        assert mode in ("direct","external","local") and policy in ("box","strip") and rate in settings["rates"]
        scenario = key,mode,policy,tuple(rate)
        assert scenario not in found
        found.add(scenario)
        arch = "im2col" if mode == "direct" else "winograd"
        count = row["selection"][arch]["relu/contrast/32"][int(policy=="strip")]
        mask = row["order"][arch][:count]
        assert mask == record["mask"]
        setup = dict(mode=mode, policy=policy, receiver="relu_then_contrast",
                     rate=rate, result_bytes=settings["result_bytes"])
        p, leases, _ = compile_program(setup,[row],settings,link,masks=[mask])
        assert len(leases) == settings["tile_count"]
        assert sum(event.kind=="consumer" for event in p.events) == 2*settings["tile_count"]
        assert sum(event.kind=="matrix" for event in p.events) == settings["tile_count"]*((72 if mode=="direct" else 32)-count)
        assert record["lower"] == weaker_bound(p,settings["token_ticks"])
        assert set(record["results"]) == set(settings["calendars"])
        for calendar, end in record["results"].items():
            timeline, _, _ = replay(p,calendar,settings["token_ticks"],True)
            assert record["lower"] <= end == timeline[p.faces[-1][-1]]
            check_storage(p,timeline,settings["result_bytes"],link["raw_slots"])
            verify_receiver_storage(p,timeline,leases,settings["downstream_reservations"])
            counts["timing/witnesses"] += 1
            outcomes[key,tuple(rate),calendar,mode,policy] = end,record["lower"]
    assert found == set(product(targets,("direct","external","local"),("box","strip"),
                                map(tuple,settings["rates"])))
    for key,rate,calendar in product(targets,map(tuple,settings["rates"]),settings["calendars"]):
        for mode in ("external","local"):
            values = [outcomes[key,rate,calendar,path,policy]
                      for policy,path in product(("box","strip"),("direct",mode))]
            (a,al),(b,bl),(c,cl),(d,dl) = values
            assert (a,al) == (c,cl)
            if d<b:
                counts[f"timing/{mode}/strip_improves"] += 1
            if (a-b)*(c-d)<0:
                counts[f"timing/{mode}/calendar_crossover"] += 1
                if (a<bl and d<cl) or (b<al and c<dl):
                    counts[f"timing/{mode}/certified_crossover"] += 1
                samples.setdefault(f"timing/{mode}",dict(key=key,rate=rate,calendar=calendar,values=values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    data = json.loads(gzip.decompress((target/"summary.json.gz").read_bytes()))
    cfg = json.loads(DATA.read_bytes())
    _, source, prior, captures = inputs()
    old = {(tuple(row["key"]),row["family"],row["bits"],row["path"]): row for row in prior}
    counts, totals, samples = Counter(), Counter(), {}
    seen = set()
    for case in data["cases"]:
        key,family,bits = tuple(case["key"]),case["family"],case["bits"]
        assert (key,family,bits) not in seen
        seen.add((key,family,bits))
        direct = old[key,family,bits,"im2col"]
        wino = old[key,family,bits,"winograd"]
        reference = direct["reference"]
        assert reference == wino["reference"] and direct["amplitude"] == case["amplitude"]
        assert case["order"] == {"im2col":direct["order"],"winograd":wino["order"],
                                 "shared":list(dict.fromkeys(TAPS[i] for i in direct["order"]))}
        prepared = {mode: actual_blocks(captures[key],source["active_outputs"],family,mode,bits)
                    for mode in ("im2col","winograd")}
        prepared["shared"] = shared_blocks(prepared["im2col"],prepared["winograd"])
        for path,blocks in prepared.items():
            audit_one(path,blocks,case,reference,cfg,counts)
        costs(case,cfg,totals,samples)
        counts["cases"] += 1
    assert 2*len(seen) == len(old)
    fixture_grid = product(product(cfg["fixture_radii"],repeat=4),
                           product(cfg["fixture_levels"],repeat=2),JOINS)
    for ((a,b,c,d),(x,y),join), fixture in zip(fixture_grid,data["fixtures"],strict=True):
        rx,ry = a+c+d,b+c+d
        radii = [rx,ry,a+b+2*d,a+b+2*c]
        true = arrangement(x,y,radii,join,both=True)
        assert fixture == [a,b,c,d,x,y,join,true]
        assert arrangement(x,y,radii,join) == true == edge_extremum(x,y,(a,b,c,d),join)
        counts["fixture_checks"] += 1
    timing(data,cfg,counts,samples)
    payload = dict(counts=counts,totals=totals,samples=samples)
    (target/"audit.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    print(json.dumps({key:counts[key] for key in ("cases","fixture_checks","coordinate_checks")}),flush=True)


if __name__ == "__main__":
    main()
