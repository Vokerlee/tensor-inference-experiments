"""Preserve complete common-adverse-source witnesses, actions and plan scores."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import platform
import subprocess

from adaptive_adverse_sources import quantize, representative

ROOT = Path(__file__).resolve().parents[1]
FILES = ("scripts/adaptive_adverse_sources.py", "scripts/probe_common_adverse_sources.py",
         "scripts/audit_common_adverse_sources.py", "tests/test_common_adverse_sources.py",
         ".github/workflows/common-adverse-source.yml", "scripts/research_log_capsule.py")
BOXES = (
    ("fixed-values", ((F(1,2),F(1,2)),(F(7,8),F(7,8)),(F(64),F(64)))),
    ("mixed-widths", ((F(1,2),F(1,2)),(F(5,8),F(9,8)),(F(64),F(64)))),
    ("signed", ((-F(9,8),-F(5,8)),(-F(1,2),F(1,2)),(F(63),F(65)))),
    ("all-small", ((-F(1,8),F(1,8)),(F(0),F(1,4)),(F(1,8),F(3,8)))),
    ("separated", ((F(6),F(13,2)),(F(7),F(113,16)),(F(127,2),F(129,2)))),
    ("threshold-crossings", ((F(13,2),F(15,2)),(F(125,2),F(129,2)),(F(127),F(128)))),
    ("unequal-radii", ((F(7),F(7)),(F(6),F(7)),(F(0),F(1,16)))),
    ("scale-spread", ((F(0),F(0)),(F(1,128),F(3,128)),(F(63),F(65)))),
)


def encode(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    return value


def plans(options, start=0):
    if start == len(options):
        return [()]
    return [((start,length,q),)+tail for length,q in options[start] for tail in plans(options,start+length)]


def plan_table(tilings, flags, prices):
    return [dict(actions=p, cost=sum(prices[q] for _,_,q in p),
                 eligible=all(not q or flags[start,length,q] for start,length,q in p)) for p in tilings]


def best(rows):
    return min(r["cost"] for r in rows if r["eligible"])


def positive():
    representatives, actions, resources = [], [], []
    for name, intervals in BOXES:
        for epsilon in (F(1,8),F(1,4)):
            identifier = f"{name}/eps{epsilon.numerator}-{epsilon.denominator}"
            coordinates = [representative(interval,epsilon) for interval in intervals]
            source = tuple(c["selected"] for c in coordinates)
            representatives.append(dict(id=identifier,intervals=intervals,epsilon=epsilon,
                                        formats=(1,7,127),coordinates=coordinates,source=source))
            flags = {}
            for length in range(1,4):
                for subset in combinations(range(3),length):
                    for q in (1,7,127):
                        actual = quantize([source[i] for i in subset],q)
                        safe = actual["error"] <= epsilon
                        actions.append(dict(case=identifier,subset=subset,q=q,actual=actual,
                                            proposed_universal=safe))
                        if subset == tuple(range(subset[0],subset[0]+length)):
                            flags[subset[0],length,q] = safe
            options = [[(1,0)]+[(length,q) for length in range(1,4-start) for q in (1,7,127)]
                       for start in range(3)]
            tilings = plans(options)
            for schedule,prices in (("unit",{0:1,1:1,7:1,127:1}),("unequal",{0:5,1:1,7:2,127:4})):
                table = plan_table(tilings,flags,prices)
                resources.append(dict(case=identifier,schedule=schedule,prices={str(q):p for q,p in prices.items()},
                                      plans=table,universal_optimum=best(table),source_optimum=best(table)))
    return representatives, actions, resources


def arrangement(kind):
    signed = kind == "signed-int8"
    cuts = (F(509,8),F(255,4),F(64),F(513,8)) if signed else (F(5,8),F(3,4),F(1),F(9,8))
    cells = []
    for index,low in enumerate(cuts):
        cells.append((low,low,False,False,low))
        if index+1<len(cuts):
            high=cuts[index+1]
            cells.append((low,high,True,True,(low+high)/2))
    states=[]
    for low,high,lo_open,hi_open,z in cells:
        source = (F(1,2),-z if signed else z,F(64))
        a = quantize(source[:2],127,128) if signed else quantize(source[:2],2)
        b = quantize(source[1:],127,128) if signed else quantize(source[1:],127)
        mask = [a["error"] <= F(1,4),b["error"] <= F(1,4)]
        states.append(dict(low=low,high=high,low_open=lo_open,high_open=hi_open,z=z,
                           source=source,actual=[a,b],eligible=mask,
                           plans=[dict(actions=["A","fallback2"],cost=2,eligible=mask[0]),
                                  dict(actions=["fallback0","B"],cost=2,eligible=mask[1]),
                                  dict(actions=["fallback0","fallback1","fallback2"],cost=3,eligible=True)],
                           optimum=2 if any(mask) else 3))
    guaranteed = [all(s["eligible"][i] for s in states) for i in range(2)]
    return dict(kind=kind,epsilon=F(1,4),cuts=cuts,states=states,guaranteed=guaranteed,
                actual_minimum=min(s["optimum"] for s in states),actual_maximum=max(s["optimum"] for s in states),
                guaranteed_optimum=2 if any(guaranteed) else 3,common_adverse=any(not any(s["eligible"]) for s in states))


def controls():
    source_states = ((F(64),F(64),F(64),F(1,2)),(F(64),F(1,2),F(64),F(64)))
    inventory = [(start,length,127) for start in range(4) for length in range(1,min(2,4-start)+1)]
    options = [[(1,0)]+[(length,127) for length in range(1,min(2,4-start)+1)] for start in range(4)]
    tilings=plans(options)
    rows=[]
    flags=[]
    for source in source_states:
        actual = [quantize(source[start:start+length],q) for start,length,q in inventory]
        safe = [x["error"]<=F(1,4) for x in actual]
        mapping=dict(zip(inventory,safe,strict=True))
        table=plan_table(tilings,mapping,{0:1,127:1})
        rows.append(dict(source=source,actual=actual,eligible=safe,plans=table,optimum=best(table)))
        flags.append(safe)
    possible=[any(s[i] for s in flags) for i in range(len(inventory))]
    guaranteed=[all(s[i] for s in flags) for i in range(len(inventory))]
    pp=plan_table(tilings,dict(zip(inventory,possible,strict=True)),{0:1,127:1})
    gp=plan_table(tilings,dict(zip(inventory,guaranteed,strict=True)),{0:1,127:1})
    correlated=dict(inventory=inventory,states=rows,possible=possible,guaranteed=guaranteed,
                    possible_plans=pp,guaranteed_plans=gp,possible_optimum=best(pp),guaranteed_optimum=best(gp),
                    common_adverse=any(row["eligible"]==guaranteed for row in rows))
    return dict(even=arrangement("even-q"),signed=arrangement("signed-int8"),correlated=correlated,
                varying_price=dict(states=["u","v"],actions=["A","B"],eligible=[[True,True],[True,True]],
                                   costs=[[0,1],[1,0]],worst_adaptive=0,best_fixed_worst=1))


def run(output):
    output=output.resolve()
    output.relative_to(ROOT/"results")
    if subprocess.check_output(["git","-c","index.threads=1","-c","core.preloadIndex=false","status","--porcelain"],cwd=ROOT):
        raise ValueError("commit the frozen sources before execution")
    output.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",python=platform.python_version(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                sources={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES},
                claims=dict(novelty=False,general_theorem_executed=False,hardware_energy=False,hardware_cycles=False,
                            neural_quality=False,finite_source_extrema=False))
    try:
        representatives,actions,resources=positive()
        tables={"representatives.json":representatives,"actions.json":actions,"plans.json":resources,"controls.json":controls()}
        for name,value in tables.items():
            (output/name).write_text(json.dumps(encode(value),separators=(",",":"))+"\n")
        report.update(status="complete",counts=dict(boxes=len(representatives),coordinates=sum(len(r["coordinates"]) for r in representatives),
                      positive_actions=len(actions),resource_cases=len(resources),negative_arrangement_cells=14,
                      correlated_states=2,price_states=2,resource_plans=sum(len(r["plans"]) for r in resources)))
    except Exception as error:
        report.update(status="failed",error_type=type(error).__name__,error=str(error))
        raise
    finally:
        report["files"]={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p.read_bytes()).hexdigest())
                         for p in sorted(output.glob("*.json")) if p.name!="report.json"}
        (output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args().output)
