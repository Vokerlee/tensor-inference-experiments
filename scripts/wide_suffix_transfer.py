"""Compile wide matrix completions into boundary-clock transfer functions."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from conv_budgeted_issues import weights
from conv_result_release_granularity import space_at
from conv_shared_join import cohort_inputs
from streamed_receiver_admission import SEED, conv_tile, gemm_tile, run_stage, start_state, wide_plans


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/wide-suffix-transfer-20261216/protocol.json"
ORDERED = {"input","credit"}


@dataclass(frozen=True)
class Boundary:
    bank: dict
    prep: dict
    matrix: dict
    link: dict
    vector: dict
    inputs: tuple
    releases: tuple
    last_commit: dict


def term(name,index=0):
    return {(name,index):0}


def join(*expressions):
    output = {}
    for value in expressions:
        for clock,offset in value.items():
            output[clock] = max(output.get(clock,offset),offset)
    return output


def plus(expression,time):
    return {clock:offset+time for clock,offset in expression.items()}


def credit_after(releases,capacity,need):
    """Test new releases; query old occupancy only if all new records fit."""
    total = need
    for done,amount in reversed(releases):
        if total+amount > capacity:
            return done
        total += amount
    return term("credit",total)


def boundary(input_slots):
    return Boundary(term("bank"),term("prep"),term("matrix"),term("link"),term("vector"),
                    tuple(term("input",j) for j in range(input_slots)),(),term("commit"))


def wide_step(before,plan,limits,service,read):
    input_slots,capacity,layout = limits
    _,_,_,matrix_time,prepare,inverse = service
    mode,durations,deadlines,targets = plan
    assert not deadlines
    assert layout == "both"
    bank = plus(join(before.bank,before.inputs[0]),read)
    prep = plus(join(bank,before.prep),prepare) if mode == "winograd" else before.prep
    ready = prep if mode == "winograd" else bank
    matrix,link,vector = before.matrix,before.link,before.vector
    releases = list(before.releases)
    need = 10240 if mode == "winograd" else 512
    gates = {0} if mode == "winograd" else {0,*(end+1 for end in targets[:-1])}
    matrix = join(matrix,ready,before.last_commit)
    for cut,count in enumerate(durations):
        if cut in gates:
            matrix = join(matrix,credit_after(releases,capacity,need))
        matrix = plus(matrix,count*matrix_time)
        if cut in targets:
            link = plus(join(link,matrix),2)
            if mode != "winograd":
                vector = plus(join(link,vector),1)
                releases.append((vector,512))
    if mode == "winograd":
        convert = plus(join(link,vector),inverse)
        releases.append((convert,8192))
        releases.extend((plus(convert,i),512) for i in range(1,5))
        vector = plus(convert,4)
    return Boundary(bank,prep,matrix,link,vector,(*before.inputs,matrix)[-input_slots:],
                    tuple(releases),before.last_commit)


def term_leq(left,right):
    (family,i),value = left
    (other,j),new = right
    return family == other and (i == j or (family in ORDERED and i <= j)) and value <= new


def expression_leq(left,right):
    return all(any(term_leq(low,high) for high in right) for low in left)


def reduced(expression):
    entries = tuple(sorted(expression.items()))
    return tuple(entry for entry in entries if not any(term_leq(entry,other) for other in entries if entry != other))


def nondominated(expressions):
    kept = []
    for order,formula in sorted(expressions,key=lambda pair:pair[0]):
        if any(expression_leq(old,formula) for _,old in kept):
            continue
        kept = [(idx,old) for idx,old in kept if not expression_leq(formula,old)]
        kept.append((order,formula))
    return tuple(kept)


def plans_key(plans):
    return tuple((path,tuple(cuts),tuple(jobs),tuple(targets)) for path,cuts,jobs,targets in plans)


@lru_cache(maxsize=24)
def compile_levels(plans,limits,rate,read,length):
    live = [((),boundary(limits[0]))]
    levels = []
    for remaining in range(length+1):
        pool = tuple((order,reduced(state.vector)) for order,state in live)
        levels.append((len(pool),nondominated(pool)))
        if remaining < length:
            live = [((*order,i),wide_step(state,plan,limits,rate,read))
                    for order,state in live for i,plan in enumerate(plans)]
    return tuple(levels)


def read_clock(state,key,limits):
    family,i = key
    if family == "input":
        clocks = ((SEED,)*limits[0]+state[7])[-limits[0]:]
        return clocks[i]
    if family == "credit":
        return space_at(state[8],limits[1],i)
    if family == "commit":
        return state[3][-1] if state[3] else 0
    return state[{"bank":0,"prep":1,"matrix":4,"link":5,"vector":6}[family]]


def project(state,formulas,limits):
    needed = {key for _,formula in formulas for key,_ in formula}
    values = {key:read_clock(state,key,limits) for key in needed}
    return min(max(values[key]+offset for key,offset in expr) for _,expr in formulas)


def cases(spec):
    stream = archive_json(checked(spec,"stream_evidence"),"summary.json.gz")
    assert stream["protocol_sha256"] == sha256(checked(spec,"stream_protocol").read_bytes()).hexdigest()
    for data,prior in zip(cohort_inputs(spec),stream["cohorts"],strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = data
        assert prior["keys"] == cohort["keys"] and prior["family"] == cohort["family"]
        channels,outputs = numeric["channels_per_band"],numeric["active_outputs"]
        filters = weights(channels,outputs,cohort["family"])
        kernels = tuple(tuple(filters[o*channels+c][tap] for tap in range(9) for c in range(channels))
                        for o in range(outputs))
        lanes = spec["range_lanes"]
        conv = [conv_tile(m,x,y,t,filters,kernels,lanes)
                for m,x,y,t in zip(cohort["menu"],captures,exact,traces,strict=True)]
        gemm = [gemm_tile(x,filters,outputs,lanes,spec["gemm_positions"]) for x in captures]
        yield parent,vector,prior,(("conv",conv,spec["conv_read_slots"]),("gemm",gemm,spec["gemm_read_slots"]))


def evaluate_row(tiles,record,levels,limits,rate,read,fee):
    state = start_state()
    values = []
    work = []
    for i,(tile,chosen) in enumerate(zip(tiles,record["trace"],strict=True)):
        remaining = len(tiles)-i-1
        compiled = levels[remaining][1]
        fee_now = fee if chosen["observe"] else 0
        alternatives = tuple(project(run_stage(state,plan,limits,rate,read,fee_now),compiled,limits)
                             for plan in tile.plans)
        state = run_stage(state,tile.plans[chosen["action"]],limits,rate,read,fee_now)
        assert alternatives[chosen["action"]] == chosen["reserve"]+SEED
        values.append(alternatives)
        work.append((len(alternatives),len(compiled),sum(map(len,(formula for _,formula in compiled)))))
    return dict(values=values,work=work),state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    results,descriptors = [],{}
    for parent,vector,prior,families in cases(spec):
        limits = parent["input_slots"],parent["result_budget_bytes"],spec["layout"]
        report = {}
        for op,tiles,read in families:
            plans = plans_key(wide_plans(tiles))
            rows = []
            for rate,case in zip(vector["rates"],prior["result"][op],strict=True):
                key = op+"/"+",".join(map(str,rate))
                levels = compile_levels(plans,limits,tuple(rate),read,spec["stress_length"])
                start = project(start_state(),levels[len(tiles)][1],limits)
                assert start == case["wide"]+SEED
                computed = {}
                state = start_state()
                for name,settings in case["settings"].items():
                    computed[name] = {}
                    for level,record in settings.items():
                        fee = 0 if level == "supplied" else int(level)
                        computed[name][level],state = evaluate_row(tiles,record,levels,limits,rate,read,fee)
                if key not in descriptors:
                    assert len(levels)==spec["stress_length"]+1
                    descriptors[key] = dict(
                        levels=[dict(paths=count,retained=len(forms),
                                     terms=sum(len(formula) for _,formula in forms),
                                     credit_queries=len({term for _,formula in forms for term,_ in formula
                                                         if term[0]=="credit"}))
                                for count,forms in levels],
                        stress=[project(old,levels[-1][1],limits) for old in (start_state(),state)],
                    )
                rows.append(dict(wide=start,computed=computed))
            report[op] = rows
        results.append(dict(keys=prior["keys"],family=prior["family"],result=report))
    args.output.mkdir(exist_ok=False,parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),cohorts=results,descriptors=descriptors)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed wide suffix projections for",len(results),"cohorts",flush=True)


if __name__ == "__main__":
    main()
