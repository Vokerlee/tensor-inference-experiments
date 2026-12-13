"""Preserve a finite-source counterfamily and its paired real relaxation."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import platform
import subprocess

from adaptive_adverse_sources import ceiling, power, quantize

ROOT=Path(__file__).resolve().parents[1]
FILES=("scripts/probe_finite_source_composition.py","scripts/audit_finite_source_composition.py",
       "tests/test_finite_source_composition.py",".github/workflows/finite-source-composition.yml",
       "scripts/adaptive_adverse_sources.py","scripts/research_log_capsule.py")
SUBSETS=tuple(subset for length in range(1,4) for subset in combinations(range(3),length))


def encode(value):
    if isinstance(value,F):
        return [value.numerator,value.denominator]
    if isinstance(value,dict):
        return {key:encode(item) for key,item in value.items()}
    if isinstance(value,(tuple,list)):
        return [encode(item) for item in value]
    return value


def normalized(value,precision):
    if type(precision) is not int or precision<2:
        raise ValueError("a source precision of at least two bits is required")
    value=F(value)
    if not value:
        return dict(sign=0,significand=F(0),exponent=0,exact=True)
    magnitude=abs(value)
    binade=ceiling(magnitude)
    if power(binade)>magnitude:
        binade-=1
    exponent=binade-precision+1
    significand=magnitude/power(exponent)
    return dict(sign=1 if value>0 else -1,significand=significand,exponent=exponent,
                exact=significand.denominator==1 and 2**(precision-1)<=significand<2**precision)


def neighbors(value,precision):
    record=normalized(value,precision)
    if value<=0 or not record["exact"]:
        raise ValueError("neighbor queries require a positive source member")
    m,e=record["significand"],record["exponent"]
    previous=(2**precision-1)*power(e-1) if m==2**(precision-1) else (m-1)*power(e)
    following=2**(precision-1)*power(e+1) if m==2**precision-1 else (m+1)*power(e)
    return previous,following


def models():
    result=[]
    for p in (4,8,11,24):
        for q in (3,7,127):
            if q>=2**p:
                continue
            for exponent in (-8,0,8):
                step=power(exponent)
                threshold=q*step/2
                anchor=(q+1)*step/2
                gap=step*power(q.bit_length()-p-1)
                values=(threshold-gap,threshold,threshold+gap)
                records=[]
                states=[]
                for z in values:
                    source=(step/2,z,anchor)
                    actual=[quantize(tuple(source[i] for i in subset),q) for subset in SUBSETS]
                    states.append(dict(source=source,actual=actual))
                for x in (step/2,*values,anchor):
                    records.append(dict(value=x,normalized=normalized(x,p),neighbors=neighbors(x,p)))
                result.append(dict(id=f"p{p}/q{q}/a{exponent}",precision=p,q=q,step_exponent=exponent,
                                   step=step,threshold=threshold,anchor=anchor,gap=gap,lower_tolerance=step/2-gap,
                                   intervals=((step/2,step/2),(values[0],values[-1]),(anchor,anchor)),
                                   admissible=values,brackets=(neighbors(values[0],p)[0],neighbors(values[-1],p)[1]),
                                   source_records=records,subsets=SUBSETS,states=states))
    return result


def masks(actual,epsilon):
    return [item["error"]<=epsilon for item in actual]


def all_plans(start=0):
    if start==3:
        return [()]
    choices=[(1,0)]+[(length,1) for length in range(1,min(2,3-start)+1)]
    return [((start,length,mode),)+tail for length,mode in choices for tail in all_plans(start+length)]


def plan_table(flags):
    lookup=dict(zip(SUBSETS,flags,strict=True))
    return [dict(actions=plan,cost=len(plan),eligible=all(not mode or lookup[tuple(range(start,start+length))]
                 for start,length,mode in plan)) for plan in all_plans()]


def optimum(table):
    return min(row["cost"] for row in table if row["eligible"])


def queries_and_witnesses(source_models):
    queries,witnesses,plans=[],[],[]
    for model in source_models:
        step,gap,d=model["step"],model["gap"],model["lower_tolerance"]
        for label,epsilon in (("below",d-gap/4),("lower",d),("interior",(d+step/2)/2),("upper",step/2)):
            identifier=model["id"]+"/"+label
            flags=[masks(state["actual"],epsilon) for state in model["states"]]
            possible=[any(row[i] for row in flags) for i in range(7)]
            guaranteed=[all(row[i] for row in flags) for i in range(7)]
            tables=[plan_table(row) for row in flags]
            pp,gp=plan_table(possible),plan_table(guaranteed)
            optima=[optimum(table) for table in tables]
            queries.append(dict(id=identifier,model=model["id"],label=label,epsilon=epsilon,state_flags=flags,
                                possible=possible,guaranteed=guaranteed,
                                common_adverse_states=[i for i,row in enumerate(flags) if row==guaranteed],
                                state_optima=optima,finite_minimum=min(optima),finite_maximum=max(optima),
                                possible_optimum=optimum(pp),guaranteed_optimum=optimum(gp)))
            if label in ("lower","interior"):
                z=model["threshold"]+(step/2-epsilon)/2
            elif label=="below":
                z=model["admissible"][-1]
            else:
                z=model["threshold"]
            source=(step/2,z,model["anchor"])
            actual=[quantize(tuple(source[i] for i in subset),model["q"]) for subset in SUBSETS]
            real_flags=masks(actual,epsilon)
            real_table=plan_table(real_flags)
            witnesses.append(dict(case=identifier,source=source,middle_membership=normalized(z,model["precision"]),
                                  distances=[abs(z-x) for x in model["admissible"]],actual=actual,flags=real_flags,
                                  optimum=optimum(real_table),source_model="continuous real interval"))
            plans.append(dict(case=identifier,unit_price=1,states=tables,possible=pp,guaranteed=gp,real_witness=real_table))
    return queries,witnesses,plans


def run(output):
    output=output.resolve(); output.relative_to(ROOT/"results")
    if subprocess.check_output(["git","-c","index.threads=1","-c","core.preloadIndex=false","status","--porcelain"],cwd=ROOT):
        raise ValueError("commit the frozen sources before execution")
    output.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",python=platform.python_version(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                sources={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES},
                claims=dict(novelty=False,general_theorem_executed=False,hardware_energy=False,hardware_cycles=False,
                            neural_quality=False,full_floating_domain_enumerated=False))
    try:
        source_models=models()
        queries,witnesses,plans=queries_and_witnesses(source_models)
        sources=dict(models=source_models,bf16_example=dict(model="p8/q127/a0",case="p8/q127/a0/interior",
                     middle_words=[0x427D,0x427E,0x427F],brackets=[0x427C,0x4280],fixed_words=[0x3F00,0x4280]))
        for name,value in {"sources.json":sources,"queries.json":queries,"witnesses.json":witnesses,"plans.json":plans}.items():
            (output/name).write_text(json.dumps(encode(value),separators=(",",":"))+"\n")
        report.update(status="complete",counts=dict(models=len(source_models),admissible_states=3*len(source_models),
                      numerical_actions=21*len(source_models),query_cases=len(queries),finite_query_flags=21*len(queries),
                      real_witnesses=len(witnesses),plan_identities=len(all_plans()),
                      retained_plan_rows=sum(sum(len(t) for t in r["states"])+len(r["possible"])+len(r["guaranteed"])+len(r["real_witness"]) for r in plans)))
    except Exception as error:
        report.update(status="failed",error_type=type(error).__name__,error=str(error)); raise
    finally:
        report["files"]={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p.read_bytes()).hexdigest())
                         for p in sorted(output.glob("*.json")) if p.name!="report.json"}
        (output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args().output)
