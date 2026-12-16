"""Audit RMSNorm quality with exact squared comparisons and independent service."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_budgeted_issues import block_inputs, filter_value, integer, round_independently
from audit_conv_release_overhead_budgets import EMPTY
from audit_conv_shared_join import coefficients, original_view, project, replay_residuals
from audit_streamed_receiver_admission import graph_advance, reserve
from conv_shared_join import cohort_inputs
from streamed_rms_receiver import PROTOCOL, CONTROLS


SEED = 16


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def exact_pairs(original,changed,eps,k):
    r = eps+dot(original,original)
    s = eps+dot(changed,changed)
    inner = dot(original,changed)
    # Test the RMS distance of the visible coordinates exactly.
    threshold = Fraction(2)-Fraction(eps,r)-Fraction(eps,s)-Fraction(1,k*k)
    if threshold <= 0 <= inner:
        return True
    if inner < 0 <= threshold:
        return False
    a = threshold.numerator**2*r*s
    b = 4*inner**2*threshold.denominator**2
    return a<=b if threshold>=0 else a>=b


def conv(menu,capture,original,traces,family,channels,outputs,lanes):
    full,extrema = coefficients(channels,outputs,family,lanes)
    native = {mode:[row for row,_,_ in block_inputs(capture,outputs,family,mode)]
              for mode in ("im2col","winograd")}
    source = original_view(native["im2col"])
    ref = project(source,extrema,lanes)
    reference = tuple(2*dot(row,k) for k in full for row in source)
    assert list(reference)==original["reference"]
    encoded = {mode:[round_independently(row,8)[1] for row in values] for mode,values in native.items()}
    errors,bounds = [],[]
    for item in menu:
        mode = item["path"]
        trace = traces[mode]
        chosen = set(trace["order"][:item["prefix"]])
        empty = (0,)*channels
        raw = replay_residuals(mode,[e if j in chosen else empty for j,e in enumerate(encoded[mode])])
        actual = [2*dot(row,k) for k in full for row in raw]
        assert actual == [sum(trace["records"][i]["error"][j] for i in chosen) for j in range(len(ref))]
        bounds.append(project(raw,extrema,lanes))
        errors.append(actual)
    return dict(plans=[row["plan"] for row in menu],wide=[i for i,row in enumerate(menu) if row["prefix"]==0],
                center=reference,reference=ref,bounds=bounds,actual=errors)


def linear(capture,family,channels,outputs,lanes,positions,bits=8):
    def word(c,p):
        side,location = divmod(p,8)
        return integer(capture[8*c+location][side])<<17

    rows = [[word(c,p) for c in range(channels)] for p in positions]
    full = [[filter_value(c,o,1,1,family) for c in range(channels)] for o in range(outputs)]
    extrema = [[(min(k[i:i+lanes]),max(k[i:i+lanes])) for i in range(0,len(k),lanes)] for k in full]
    ref = project(rows,extrema,lanes)
    reference = [2*dot(row,k) for k in full for row in rows]
    raw = [round_independently(row,bits)[1] for row in rows]
    bounds = project(raw,extrema,lanes)
    actual = [2*dot(row,k) for k in full for row in raw]
    order = sorted(range(4),key=lambda j:max(max(-lo,hi) for lo,hi in bounds[j::4]))
    plans,outputs_box,outputs_real = [],[],[]
    for n in range(5):
        used = order[:n]
        plans.append(["gemm",[2-int(i in used) for i in range(4)],sorted(used),[0,1,2,3]])
        outputs_box.append([q if j%4 in used else (0,0) for j,q in enumerate(bounds)])
        outputs_real.append([q if j%4 in used else 0 for j,q in enumerate(actual)])
    return dict(plans=plans,wide=[0],center=reference,reference=ref,bounds=outputs_box,actual=outputs_real)


def residual_inputs(capture,outputs,positions,multiplier):
    bias = []
    for o in range(outputs):
        for p in positions:
            side,location = divmod(p,8)
            bias.append(multiplier*(integer(capture[8*o+location][side])<<18))
    return bias


def residual_branch(tile,bias):
    return dict(tile,center=[x+b for x,b in zip(tile["center"],bias,strict=True)],
                reference=[(lo+b,hi+b) for (lo,hi),b in zip(tile["reference"],bias,strict=True)])


def numerics(tile,index):
    error = cross = 0
    for (r0,r1),(e0,e1),z,e in zip(tile["reference"],tile["bounds"][index],tile["center"],
                                    tile["actual"][index],strict=True):
        assert r0<=z<=r1 and e0<=e<=e1
        error += max(e0*e0,e1*e1)
        cross += min(x*y for x in (r0,r1) for y in (e0,e1))
    return error,cross


def accepted(e,c,r,k,method):
    budget = Fraction(1,k*k)*(1-Fraction(1,4*k*k))
    if Fraction(e,r)<=budget:
        return True
    return method=="aligned" and c>=0 and Fraction(e,r+2*c+e)<=budget


def audit_policy(rows,record,limits,service,read,k,method,fee,eps,counts):
    state = (SEED,*EMPTY[1:])
    choices = [rows[0]["plans"][i] for i in rows[0]["wide"]]
    assert all([t["plans"][i] for i in t["wide"]]==choices for t in rows)
    ceiling = reserve(state,choices,len(rows),limits,service,read)
    assert record["wide"] == ceiling-SEED
    observed_energy = eps
    supplied_energy = eps+sum(dot(t["center"],t["center"]) for t in rows)
    error = cross = 0
    actual = []
    for i,(tile,chosen) in enumerate(zip(rows,record["trace"],strict=True)):
        remaining = len(rows)-i-1
        wide = [graph_advance(state,tile["plans"][j],limits,service,read,fee) for j in tile["wide"]]
        observe = any(reserve(s,choices,remaining,limits,service,read)<=ceiling for s in wide)
        if observe:
            observed_energy += sum((min(abs(lo),abs(hi)) if lo*hi>0 else 0)**2
                                   for lo,hi in tile["reference"])
        reference = supplied_energy if method=="energy" else eps if method=="floor" else observed_energy
        assert eps<=reference<=supplied_energy
        candidates = []
        for j in (range(len(tile["plans"])) if observe else tile["wide"]):
            extra,align = numerics(tile,j) if observe else (0,0)
            e,c = error+extra,cross+align
            if accepted(e,c,reference,k,method):
                after = graph_advance(state,tile["plans"][j],limits,service,read,fee if observe else 0)
                final = reserve(after,choices,remaining,limits,service,read)
                counts["candidate_reserves"] += 1
                if final<=ceiling:
                    candidates.append((final,e,j,c,after))
        ceiling,error,index,cross,state = min(candidates,key=lambda row:row[:3])
        actual.extend(e+z for z,e in zip(tile["center"],tile["actual"][index],strict=True))
        assert chosen==dict(action=index,observe=observe,energy=reference,error=error,cross=cross,reserve=ceiling-SEED)
        counts["tile_steps"] += 1
    original = [z for tile in rows for z in tile["center"]]
    assert ceiling-SEED==record["last"]<=record["wide"]
    assert sum((a-b)**2 for a,b in zip(actual,original,strict=True))<=error
    assert exact_pairs(original,actual,eps,k)
    counts["post_normalization_checks"] += 1
    return sum(chosen["action"] not in tile["wide"] for chosen,tile in zip(record["trace"],rows,strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    stats = {}
    witness = {}
    counts = Counter()
    for current,data in zip(report["cohorts"],cohort_inputs(spec),strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = data
        assert current["keys"]==cohort["keys"] and current["family"]==cohort["family"]
        family = cohort["family"]
        shape = numeric["channels_per_band"],numeric["active_outputs"]
        conv_rows = [conv(m,c,x,t,family,*shape,spec["range_lanes"])
                     for m,c,x,t in zip(cohort["menu"],captures,exact,traces,strict=True)]
        gemm_rows = [linear(c,family,*shape,spec["range_lanes"],spec["gemm_positions"]) for c in captures]
        bias = [residual_inputs(c,shape[1],spec["gemm_positions"],spec["residual_multiplier"]) for c in captures]
        limits = parent["result_budget_bytes"],parent["input_slots"]
        for op,base,read in (("conv",conv_rows,spec["conv_read_slots"]),("gemm",gemm_rows,spec["gemm_read_slots"])):
            variants = {"rms":base,"residual":[residual_branch(t,b) for t,b in zip(base,bias,strict=True)]}
            for name,rows in variants.items():
                eps = sum(len(t["center"]) for t in rows)*(1<<(302+spec["rms_epsilon_power"]))
                for service,setting in zip(vector["rates"],current["result"][op][name],strict=True):
                    for k in spec["tolerances"]:
                        metrics = stats.setdefault(f"{op}/{name}/{k}",Counter())
                        metrics["settings"] += 1
                        for kind,fee in CONTROLS:
                            key = f"{kind}/{fee}"
                            record = setting[str(k)][key]
                            narrowed = audit_policy(rows,record,limits,service,read,k,kind,fee,eps,counts)
                            gain = record["wide"]-record["last"]
                            metrics[f"{key}/faster"] += gain>0
                            metrics[f"{key}/observed"] += sum(row["observe"] for row in record["trace"])
                            metrics[f"{key}/narrow"] += narrowed
                            label = f"{op}/{name}/{k}/{key}"
                            if gain>witness.get(label,{"gain":0})["gain"]:
                                witness[label] = dict(gain=gain,record=record,keys=cohort["keys"],family=family,rate=service)
                        baseline = setting[str(k)]
                        for stronger,weaker in (("aligned/8","prefix/8"),("energy/8","prefix/8")):
                            metrics[f"{stronger}_vs_{weaker}/earlier"] += baseline[stronger]["last"]<baseline[weaker]["last"]
                            metrics[f"{stronger}_vs_{weaker}/later"] += baseline[stronger]["last"]>baseline[weaker]["last"]
        counts["cohorts"] += 1
    summary = dict(counts=dict(counts),totals=stats,witnesses=witness)
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({key:summary[key] for key in ("counts","totals")}),flush=True)


if __name__ == "__main__":
    main()
