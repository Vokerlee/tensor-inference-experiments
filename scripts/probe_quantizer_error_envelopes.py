"""Preserve the frozen continuous-envelope and source-model controls."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

from guarded_dyadic_profiles import (
    actual_error, decode, envelope, finite_identity_error, minimum_witness, summarize,
)

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/guarded_dyadic_profiles.py", "scripts/dyadic_error_profiles.py",
    "scripts/probe_quantizer_error_envelopes.py", "scripts/audit_quantizer_error_envelopes.py",
    "scripts/research_log_capsule.py", "tests/test_quantizer_error_envelopes.py",
    ".github/workflows/quantizer-error-envelope.yml",
)
REFERENCES = (
    ("zeros", [0, 0]), ("one", [0x3F80]), ("fraction", [0x3FF0]),
    ("high-half", [0x42FF]), ("basic", [0x40E0, 0x40D0]),
    ("parent", [0x40D0, 0x40E1]),
    ("collision-safe", [0x40E1, 0x40E0, 0x40C0, 0x4080, 0]),
    ("collision-unsafe", [0x40E1, 0x40E0, 0x40C0, 0x4080, 0x40D0]),
    ("signed", [0xC0E0, 0x40D0, 0]), ("mixed", [0x4280, 0x3F00, 0x3F90]),
    ("tiny", [0x0080, 0x0081]), ("different-scales", [0x4280, 0x3F80, 0x3E00, 0x3F90]),
)
RADII = (F(0), F(1,64), F(1,16), F(1,4), F(5,8), F(8))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    return value


def prediction(words, radius, q):
    profile = summarize(words, q)
    result = envelope(profile, radius)
    witness = minimum_witness(words, radius, q)
    error = actual_error(witness, q)
    need(error == result["best"], "minimum witness failed")
    need(all(abs(decode(w)-v) <= radius for w,v in zip(words,witness,strict=True)), "witness outside box")
    try:
        ordinary = dict(status="supported", **envelope(profile, radius, unguarded=True))
    except ValueError:
        ordinary = dict(status="unsupported")
    if q == 127:
        need(ordinary["status"] == "supported" and ordinary["best"] == result["best"], "q127 control failed")
    return dict(envelope=result, witness=witness, witness_error=error, ordinary=ordinary,
                finite_identity=finite_identity_error(profile, radius))


def profiles_and_cases():
    profiles, cases = [], []
    for name, words in REFERENCES:
        for q in (7, 127):
            profile = summarize(words, q)
            profiles.append(dict(key=f"{name}/q{q}", reference=name, q=q, source_words=words,
                                 profile=profile.as_dict(),
                                 logical_fields=dict(base_errors=len(profile.base.errors),
                                                     guard_errors=int(profile.guard is not None), source_gap=1)))
            for radius in RADII:
                identifier = f"{name}/q{q}/d{radius.numerator}-{radius.denominator}"
                cases.append(dict(id=identifier, profile_key=f"{name}/q{q}", source_words=words,
                                  q=q, radius=radius, **prediction(words,radius,q)))
    for name, words, q, radius in [("even-control", [0x3FF0], 2, F(5,8)),
                                    ("q1-supremum", [0x3F80], 1, F(1,16))]:
        profiles.append(dict(key=name, reference=name, q=q, source_words=words,
                             profile=summarize(words,q).as_dict(),
                             logical_fields=dict(base_errors=len(summarize(words,q).base.errors),
                                                 guard_errors=1,source_gap=1)))
        cases.append(dict(id=name,profile_key=name,source_words=words,q=q,radius=radius,
                          **prediction(words,radius,q)))
    return profiles, cases


def plans(options, start=0):
    if start == len(options):
        return [()]
    return [((start,length,q),)+tail for length,q in options[start]
            for tail in plans(options,start+length)]


def actual_options(values, q=127, capacity=2, tolerance=F(1,4)):
    options = []
    for start in range(len(values)):
        row = [(1,0)]
        for length in range(1,min(capacity,len(values)-start)+1):
            if actual_error(values[start:start+length],q) <= tolerance:
                row.append((length,q))
        options.append(sorted(row))
    return options


def controls():
    finite = dict(source_words=[0x42FF],radius=F(1,4),q=127,
                  brackets=[0x42FE,0x42FF,0x4300],admissible=[0x42FF],
                  errors=[actual_error([decode(0x42FF)],127)],
                  continuous=prediction([0x42FF],F(1,4),127))
    heterogeneous = []
    for source, first, low, high in [([0x40E0,0x40D0],0x40E0,0x40C0,0x40E0),
                                    ([0x40D0,0x40E0],0x40D0,0x40D0,0x40F0)]:
        states = [dict(source_words=[first,word],error=actual_error([decode(first),decode(word)],7))
                  for word in range(low,high+1)]
        heterogeneous.append(dict(source_words=source,radii=[F(0),F(1,2)],q=7,
                                  profile=summarize(source,7).as_dict(),brackets=[low-1,high+1],
                                  states=states,best=min(row["error"] for row in states),
                                  worst=max(row["error"] for row in states),
                                  uniform_relaxation=prediction(source,F(1,2),7)))
    states = []
    for words in ([0x4280,0x4280,0x4280,0x3F00],[0x4280,0x3F00,0x4280,0x4280]):
        values = [decode(word) for word in words]
        options = actual_options(values)
        tilings = plans(options)
        states.append(dict(source_words=words,options=options,plans=tilings,optimum=min(map(len,tilings))))
    possible = [sorted(set(map(tuple,states[0]["options"][i])) | set(map(tuple,states[1]["options"][i])))
                for i in range(4)]
    guaranteed = [sorted(set(map(tuple,states[0]["options"][i])) & set(map(tuple,states[1]["options"][i])))
                  for i in range(4)]
    pp, gp = plans(possible), plans(guaranteed)
    correlated = dict(q=127,capacity=2,tolerance=F(1,4),states=states,
                      possible=possible,guaranteed=guaranteed,possible_plans=pp,guaranteed_plans=gp,
                      possible_optimum=min(map(len,pp)),guaranteed_optimum=min(map(len,gp)),
                      actual_minimum=min(row["optimum"] for row in states),
                      actual_maximum=max(row["optimum"] for row in states),packet_lhs_bytes=256)
    need((correlated["possible_optimum"],correlated["actual_minimum"],correlated["actual_maximum"],
          correlated["guaranteed_optimum"]) == (2,3,3,4), "correlation control failed")
    return dict(finite=finite,heterogeneous=heterogeneous,correlated=correlated)


def resources():
    result = []
    for name, words in [("half",[0x4280,0x3F00,0x4280,0x3F00]),
                         ("eighth",[0x4280,0x3E00,0x4280,0x3E00])]:
        for radius in (F(0),F(1,16),F(1,4),F(8)):
            local, possible, guaranteed = [], [], []
            lookup = {}
            for start in range(4):
                pr, gr = [(1,0)], [(1,0)]
                for q,cap in ((127,2),(7,4)):
                    for length in range(1,min(cap,4-start)+1):
                        item = dict(start=start,length=length,q=q,
                                    **prediction(words[start:start+length],radius,q))
                        local.append(item)
                        lookup[start,length,q] = item
                        if item["envelope"]["best"] <= F(1,4):
                            pr.append((length,q))
                        if item["envelope"]["upper"] <= F(1,4):
                            gr.append((length,q))
                possible.append(sorted(pr))
                guaranteed.append(sorted(gr))
            pp, gp = plans(possible), plans(guaranteed)
            selected = min(pp,key=lambda p:(len(p),p))
            glued = [decode(w) for w in words]
            for start,length,q in selected:
                if q:
                    glued[start:start+length] = lookup[start,length,q]["witness"]
            actual = []
            for start in range(4):
                row = [(1,0)]
                for q,cap in ((127,2),(7,4)):
                    for length in range(1,min(cap,4-start)+1):
                        if actual_error(glued[start:start+length],q) <= F(1,4):
                            row.append((length,q))
                actual.append(sorted(row))
            ap = plans(actual)
            need(min(map(len,ap)) == len(selected), "glued optimum did not realize the possible bound")
            result.append(dict(name=name,source_words=words,radius=radius,tolerance=F(1,4),
                               local=local,possible=possible,guaranteed=guaranteed,
                               possible_plans=pp,guaranteed_plans=gp,selected=selected,
                               glued_source=glued,actual=actual,actual_plans=ap,
                               lower_count=min(map(len,pp)),upper_count=min(map(len,gp)),
                               glued_count=min(map(len,ap)),packet_lhs_bytes=256))
    return result


def run(output):
    output = output.resolve()
    output.relative_to(ROOT / "results")
    need(not subprocess.check_output(["git","-c","index.threads=1","-c","core.preloadIndex=false",
                                     "status","--porcelain"],cwd=ROOT),"commit source first")
    output.mkdir(parents=True,exist_ok=False)
    report = dict(status="running",python=platform.python_version(),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  sources={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES},
                  claims=dict(general_proof_executed=False,novelty=False,target_energy=False,
                              target_cycles=False,neural_quality=False,finite_extrema_exact=False))
    try:
        profiles,cases = profiles_and_cases()
        control = controls()
        resource = resources()
        for name,value in {"profiles.json":profiles,"predictions.json":cases,
                           "controls.json":control,"resource.json":resource}.items():
            (output/name).write_text(json.dumps(encode(value),separators=(",",":"))+"\n")
        report.update(status="complete",counts=dict(main_cases=144,continuous_cases=len(cases),
                      profiles=len(profiles),finite_counter_states=1,heterogeneous_states=66,
                      correlated_states=2,resource_cases=len(resource),
                      resource_packet_cases=sum(len(row["local"]) for row in resource)))
    except Exception as error:
        report.update(status="failed",error_type=type(error).__name__,error=str(error))
        raise
    finally:
        report["files"] = {p.name:dict(bytes=p.stat().st_size,sha256=sha256(p.read_bytes()).hexdigest())
                           for p in sorted(output.glob("*.json")) if p.name!="report.json"}
        (output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args().output)
