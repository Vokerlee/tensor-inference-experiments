"""Audit guarded deadline policies and verify sampled joint-frontier optima exactly."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from audit_conv_release_overhead_budgets import EMPTY
from audit_streamed_receiver_admission import graph_advance, reserve
from audit_streamed_rms_receiver import accepted, conv, dot, exact_pairs, linear, numerics, residual_branch, residual_inputs
from conv_shared_join import cohort_inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/rms-deadline-reserve-20261216/protocol.json"
SEED = 16


def initial(tiles,limits,service,read,eps):
    choices = [tiles[0]["plans"][i] for i in tiles[0]["wide"]]
    assert all([t["plans"][i] for i in t["wide"]]==choices for t in tiles)
    root = (SEED,*EMPTY[1:])
    deadline = reserve(root,choices,len(tiles),limits,service,read)
    known = eps+sum(dot(t["center"],t["center"]) for t in tiles)
    stats = [(
        sum(min(abs(a),abs(b))**2 for a,b in tile["reference"] if a*b>0),
        [numerics(tile,j)[0] for j in range(len(tile["plans"]))])
        for tile in tiles]
    return root,deadline,known,choices,stats


def read_options(state,tile,wide,length,limits,service,read,deadline,fee):
    wide_cost = [(j,graph_advance(state,tile["plans"][j],limits,service,read,fee)) for j in tile["wide"]]
    new = any(reserve(p,wide,length,limits,service,read)<=deadline for _,p in wide_cost)
    cheap = [(j,graph_advance(state,tile["plans"][j],limits,service,read,0)) for j in tile["wide"]]
    if new:
        costly = [(j,graph_advance(state,p,limits,service,read,fee)) for j,p in enumerate(tile["plans"])]
    else:
        costly = []
    return cheap,costly


def validate(tiles,record,limits,service,read,k,method,fee,eps,variant,config,counters):
    state,deadline,known,wide,stats = config
    assert record["wide"]==deadline-SEED
    cap = deadline
    energy,error = eps,0
    original = []
    actual = []
    for i,(tile,row) in enumerate(zip(tiles,record["trace"],strict=True)):
        remaining = len(tiles)-i-1
        skip,observe = read_options(state,tile,wide,remaining,limits,service,read,cap,fee)
        effect = variants(skip,observe,stats[i],energy,error,known,method,k,wide,remaining,
                          limits,service,read,cap)
        if variant != "oracle":
            paid = [candidate for candidate in effect if candidate[3]]
            expected = min(paid or effect,key=lambda item:item[:3])
        else:
            expected, = [item for item in effect if item[2]==row["action"] and item[3]==row["observe"]]
        finish,error,index,acquired,energy,reference,state = expected
        assert row==dict(action=index,observe=acquired,energy=reference,error=error,
                         reserve=finish-SEED,deadline=cap-SEED)
        if variant not in ("oracle","None"):
            cap = min(cap,finish+int(variant))
        original.extend(tile["center"])
        actual.extend(x+e for x,e in zip(tile["center"],tile["actual"][index],strict=True))
        counters["validated_decisions"] += 1
    assert state[6]-SEED==record["last"]<=record["wide"]
    assert exact_pairs(original,actual,eps,k)


def variants(skip,observe,stats,energy,error,known,method,k,wide,remaining,limits,service,read,deadline):
    lower,loss = stats
    result = []
    for active,options in ((False,skip),(True,observe)):
        new_energy = energy+int(active)*lower
        reference = known if method=="energy" else new_energy
        for index,state in options:
            extra = error+int(active)*loss[index]
            if accepted(extra,0,reference,k,method):
                finish = reserve(state,wide,remaining,limits,service,read)
                if finish<=deadline:
                    result.append((finish,extra,index,active,new_energy,reference,state))
    return result


def exhaustive(tiles,limits,service,read,k,method,fee,eps,config,incumbent,counters):
    # Independent depth-first search with only an elapsed-time bound.
    # No dominance relation from the experiment compiler is used.
    root,deadline,known,wide,stats = config
    best = incumbent
    n = len(tiles)

    def visit(i,state,energy,error):
        nonlocal best
        if state[6]>=best:
            return
        if i==n:
            best=state[6]
            return
        tile = tiles[i]
        remaining = n-i-1
        skip,observe = read_options(state,tile,wide,remaining,limits,service,read,deadline,fee)
        for _,e,_,_,en,_,next_state in variants(skip,observe,stats[i],energy,error,known,method,k,
                                                 wide,remaining,limits,service,read,deadline):
            counters["exhaustive_search_edges"] += 1
            visit(i+1,next_state,en,e)

    visit(0,root,eps,0)
    return best-SEED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"]==sha256(protocol).hexdigest()
    prior = archive_json(checked(spec,"rms_evidence"),"summary.json.gz")
    assert prior["protocol_sha256"]==sha256(checked(spec,"rms_protocol").read_bytes()).hexdigest()
    counts = Counter()
    stats = {}
    witness = {}
    seen = set()
    k,fee = spec["test_tolerance"],spec["test_fee"]
    for row,old,data in zip(report["cohorts"],prior["cohorts"],cohort_inputs(spec),strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = data
        assert row["keys"]==old["keys"]==cohort["keys"] and row["family"]==old["family"]==cohort["family"]
        family = cohort["family"]
        shape = numeric["channels_per_band"],numeric["active_outputs"]
        menu = cohort["menu"]
        conv_rows = [conv(m,c,x,t,family,*shape,spec["range_lanes"])
                     for m,c,x,t in zip(menu,captures,exact,traces,strict=True)]
        gemm_rows = [linear(c,family,*shape,spec["range_lanes"],spec["gemm_positions"]) for c in captures]
        bias = [residual_inputs(c,shape[1],spec["gemm_positions"],spec["residual_multiplier"]) for c in captures]
        limits = parent["result_budget_bytes"],parent["input_slots"]
        network = cohort["keys"][0][0]
        for op,base,read in (("conv",conv_rows,16),("gemm",gemm_rows,2)):
            receivers = {"rms":base,"residual":[residual_branch(t,b) for t,b in zip(base,bias,strict=True)]}
            for name,tiles in receivers.items():
                group = stats.setdefault(op+"/"+name,Counter())
                eps = sum(len(t["center"]) for t in tiles)*(1<<(302+spec["rms_epsilon_power"]))
                for i,(service,setting) in enumerate(zip(vector["rates"],row["result"][op][name],strict=True)):
                    config = initial(tiles,limits,service,read,eps)
                    group["cases"] += 1
                    for method,controls in setting.items():
                        oracle = controls["oracle"]
                        paired = controls["pair"]
                        assert paired["last"]==oracle["last"]
                        variants_here = controls["variants"]
                        base_time = variants_here["0"]["last"]
                        assert base_time==old["result"][op][name][i][str(k)][f"{method}/{fee}"]["last"]
                        validate(tiles,oracle,limits,service,read,k,method,fee,eps,"oracle",config,counts)
                        counts["oracle_pruned"] += oracle["pruned"]
                        counts["oracle_expanded"] += sum(a for a,b in oracle["layers"])
                        counts["pair_expanded"] += sum(a for a,b in paired["layers"])
                        if paired!=oracle:
                            validate(tiles,paired,limits,service,read,k,method,fee,eps,"oracle",config,counts)
                        control = op,network,method
                        if network in spec["exact_control_networks"] and control not in seen and name=="rms" and i==0:
                            optimum = exhaustive(tiles,limits,service,read,k,method,fee,eps,config,oracle["last"]+SEED,counts)
                            assert optimum==oracle["last"],(control,optimum,oracle["last"])
                            counts["exhaustive_controls"] += 1
                            seen.add(control)
                        prefix = method+"/"
                        group[prefix+"oracle_over_shrinking"] += oracle["last"]<base_time
                        group[prefix+"oracle_over_fixed"] += oracle["last"]<variants_here["None"]["last"]
                        group[prefix+"oracle_over_wide"] += oracle["last"]<oracle["wide"]
                        group[prefix+"credit_expanded"] += sum(a for a,b in oracle["layers"])
                        group[prefix+"pair_expanded"] += sum(a for a,b in paired["layers"])
                        for slack,entry in variants_here.items():
                            validate(tiles,entry,limits,service,read,k,method,fee,eps,slack,config,counts)
                            assert oracle["last"]<=entry["last"]<=entry["wide"]
                            group[prefix+slack+"/earlier"] += entry["last"]<base_time
                            group[prefix+slack+"/later"] += entry["last"]>base_time
                            group[prefix+slack+"/matches_oracle"] += entry["last"]==oracle["last"]
                            label = op+"/"+name+"/"+prefix+slack
                            gain = base_time-entry["last"]
                            if gain>witness.get(label,{"gain":0})["gain"]:
                                witness[label] = dict(gain=gain,baseline=base_time,after=entry["last"],
                                                      oracle=oracle["last"],network=network,family=family,rate=service)
                    for slack in setting["prefix"]["variants"]:
                        time1 = setting["prefix"]["variants"][slack]["last"]
                        time2 = setting["energy"]["variants"][slack]["last"]
                        group["more_information_slower/"+slack] += time2>time1
                    assert setting["energy"]["oracle"]["last"]<=setting["prefix"]["oracle"]["last"]
        counts["cohorts"] += 1
    summary = dict(counts=dict(counts),totals=stats,witnesses=witness)
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({key:summary[key] for key in ("counts","totals")}),flush=True)


if __name__ == "__main__":
    main()
