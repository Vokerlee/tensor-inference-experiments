"""Compare RMS admission deadline policies and an offline joint-state frontier."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from conv_budgeted_issues import weights
from conv_result_release_granularity import space_at
from conv_shared_join import cohort_inputs
from streamed_receiver_admission import SEED, run_stage, start_state
from streamed_rms_receiver import certify, conv_tile, gemm_tile, observed_moments, receiver_tile, residual
from wide_suffix_transfer import compile_levels, plans_key, project


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/rms-deadline-reserve-20261216/protocol.json"


@dataclass(frozen=True)
class Prefix:
    state: tuple
    energy: int
    error: int
    trace: tuple
    deadline: int


def suffixes(tiles,limits,service,read):
    options = plans_key(tuple(tiles[0].plans[i] for i in tiles[0].wide))
    assert all(plans_key(tuple(t.plans[i] for i in t.wide))==options for t in tiles)
    return tuple(maps for _,maps in compile_levels(options,limits,tuple(service),read,len(tiles)))


def transitions(prefix,tile,levels,limits,service,read,fee,method,known,k,observations):
    remaining = len(levels)-2-len(prefix.trace)
    suffix = levels[remaining]

    def admit(index,observed,row,energy):
        error = prefix.error+row
        denom = known if method=="energy" else energy
        if not certify(error,0,denom,k,False):
            return None
        state = run_stage(prefix.state,tile.plans[index],limits,service,read,fee if observed else 0)
        time = project(state,suffix,limits)
        if time>prefix.deadline:
            return None
        point = dict(action=index,observe=observed,energy=denom,error=error,reserve=time-SEED,
                     deadline=prefix.deadline-SEED)
        return Prefix(state,energy,error,(*prefix.trace,point),prefix.deadline)

    for index in tile.wide:
        next_state = admit(index,False,0,prefix.energy)
        if next_state is not None:
            yield next_state
    safe_observe = any(project(run_stage(prefix.state,tile.plans[j],limits,service,read,fee),suffix,limits)
                       <= prefix.deadline for j in tile.wide)
    if safe_observe:
        bonus,alternatives = observations
        for index,(magnitude,_) in enumerate(alternatives):
            option = admit(index,True,magnitude,prefix.energy+bonus)
            if option is not None:
                yield option


def start(levels,limits,eps):
    state = start_state()
    return Prefix(state,eps,0,(),project(state,levels[-1],limits))


def greedy(tiles,levels,limits,service,read,k,method,fee,eps,slack):
    node = start(levels,limits,eps)
    wide = node.deadline-SEED
    known = eps+sum(x*x for tile in tiles for x in tile.reference)
    for tile in tiles:
        choices = tuple(transitions(node,tile,levels,limits,service,read,fee,method,known,k,observed_moments(tile)))
        observing = [item for item in choices if item.trace[-1]["observe"]]
        node = min(observing or choices,key=lambda a:(a.trace[-1]["reserve"],a.error,a.trace[-1]["action"]))
        if slack is not None:
            cap = min(node.deadline,node.trace[-1]["reserve"]+SEED+slack)
            node = Prefix(node.state,node.energy,node.error,node.trace,cap)
    return dict(wide=wide,last=node.state[6]-SEED,trace=node.trace)


def temporal_signature(state,limits,service,granule):
    bank,prep,launch,commits,matrix,link,vector,inputs,results = state
    slots,cap,_ = limits
    gap,credit = service[1:3]
    assert cap%granule==0 and all(size%granule==0 for _,size in results)
    when = launch+gap if launch>=0 else 0
    return (bank,prep,matrix,link,vector,when,
            *((0,)*credit+commits)[-credit:],*((SEED,)*slots+inputs)[-slots:],
            *(space_at(results,cap,amount) for amount in range(granule,cap+1,granule)))


def pareto(options,limits,service,granule,method,k,compressed):
    frontier = []
    removed = 0

    def dominates(a,b):
        at,ae,ax,_ = a
        bt,be,bx,_ = b
        return ae<=be and ax>=bx and all(x<=y for x,y in zip(at,bt,strict=True))

    for option in options:
        reference = option.energy if method=="prefix" else 0
        if compressed:
            # At fixed tolerance every future observation and action adds
            # the same integer increment to this remaining numerical credit.
            liability = 4*k**4*option.error-(4*k*k-1)*reference
            record = (temporal_signature(option.state,limits,service,granule),liability,0,option)
        else:
            record = (temporal_signature(option.state,limits,service,granule),option.error,reference,option)
        if any(dominates(item,record) for item in frontier):
            removed += 1
            continue
        after = [item for item in frontier if not dominates(record,item)]
        removed += len(frontier)-len(after)
        frontier = [*after,record]
    return [record[-1] for record in frontier],removed


def offline(tiles,levels,limits,service,read,k,method,fee,eps,granule,compressed):
    initial = start(levels,limits,eps)
    known = eps+sum(x*x for tile in tiles for x in tile.reference)
    frontier = [initial]
    layers = []
    removed = 0
    for i,tile in enumerate(tiles):
        measured = observed_moments(tile)
        candidates = [child for parent in frontier
                      for child in transitions(parent,tile,levels,limits,service,read,fee,method,known,k,measured)]
        if i+1<len(tiles):
            frontier,pruned = pareto(candidates,limits,service,granule,method,k,compressed)
            removed += pruned
        else:
            frontier = [min(candidates,key=lambda a:(a.state[6],a.error))]
        layers.append((len(candidates),len(frontier)))
    best = frontier[0]
    return dict(wide=initial.deadline-SEED,last=best.state[6]-SEED,trace=best.trace,layers=layers,pruned=removed)


def datasets(spec):
    verified = archive_json(checked(spec,"rms_evidence"),"summary.json.gz")
    assert verified["protocol_sha256"] == sha256(checked(spec,"rms_protocol").read_bytes()).hexdigest()
    for data,prior in zip(cohort_inputs(spec),verified["cohorts"],strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = data
        assert prior["keys"]==cohort["keys"] and prior["family"]==cohort["family"]
        channels,outputs = numeric["channels_per_band"],numeric["active_outputs"]
        filters = weights(channels,outputs,cohort["family"])
        kernels = tuple(tuple(filters[o*channels+c][tap] for tap in range(9) for c in range(channels))
                        for o in range(outputs))
        menu = cohort["menu"]
        conv = [conv_tile(m,x,y,t,filters,kernels,spec["range_lanes"])
                for m,x,y,t in zip(menu,captures,exact,traces,strict=True)]
        gemm = [gemm_tile(x,filters,outputs,spec["range_lanes"],spec["gemm_positions"]) for x in captures]
        bias = [residual(x,spec["gemm_positions"],outputs,spec["residual_multiplier"]) for x in captures]
        yield parent,vector,cohort,prior,((op,read,tiles,[receiver_tile(t,b) for t,b in zip(tiles,bias,strict=True)])
                                         for op,read,tiles in (("conv",16,conv),("gemm",2,gemm)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    k,fee = spec["test_tolerance"],spec["test_fee"]
    results = []
    for parent,vector,cohort,prior,datasets_here in datasets(spec):
        limits = parent["input_slots"],parent["result_budget_bytes"],spec["layout"]
        result = {}
        for op,read,base,addition in datasets_here:
            result[op] = {}
            plans = plans_key(tuple(base[0].plans[i] for i in base[0].wide))
            for name,tiles in (("rms",base),("residual",addition)):
                eps = sum(len(t.box) for t in tiles)*(1<<(302+spec["rms_epsilon_power"]))
                entries = []
                for index,service in enumerate(vector["rates"]):
                    levels = suffixes(tiles,limits,service,read)
                    policy = {}
                    for method in ("prefix","energy"):
                        variants = {str(slack):greedy(tiles,levels,limits,service,read,k,method,fee,eps,slack)
                                    for slack in (*spec["deadline_slack"],None)}
                        oracle_args = (tiles,levels,limits,service,read,k,method,fee,eps,spec["allocation_granule"])
                        best = offline(*oracle_args,True)
                        pair = offline(*oracle_args,False) if method=="prefix" else best
                        assert best["last"]==pair["last"]<=min(row["last"] for row in variants.values())
                        expected = prior["result"][op][name][index][str(k)][f"{method}/{fee}"]
                        assert variants["0"]["last"]==expected["last"]
                        assert all({key:value for key,value in row.items() if key!="deadline"}==
                                   {key:value for key,value in old.items() if key!="cross"}
                                   for row,old in zip(variants["0"]["trace"],expected["trace"],strict=True))
                        policy[method] = dict(variants=variants,oracle=best,pair=pair)
                    entries.append(policy)
                result[op][name] = entries
        results.append(dict(keys=cohort["keys"],family=cohort["family"],result=result))
    args.output.mkdir(exist_ok=False,parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),cohorts=results)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed exact offline joint frontiers and streaming deadline controls",flush=True)


if __name__ == "__main__":
    main()
