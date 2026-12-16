"""Incrementally prune full wide boundary transfers without a scalar prefix shortcut."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from streamed_receiver_admission import SEED, run_stage, start_state, wide_plans
from wide_suffix_transfer import boundary, cases, credit_after, expression_leq, join, nondominated, plans_key, plus, project, reduced, wide_step


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/wide-transition-closure-20261216/protocol.json"


@dataclass(frozen=True)
class Transition:
    order: tuple
    output: tuple


def coordinates(slots,capacity,granule):
    assert capacity%granule == 0
    return (("vector",0),("matrix",0),("bank",0),("link",0),("prep",0),("commit",0),
            *(("input",j) for j in range(slots)),
            *(("credit",b) for b in range(granule,capacity+1,granule)))


def stage_transfers(choices,limits,service,read,granule,fields):
    slots,capacity,_ = limits
    base = boundary(slots)
    demands = range(granule,capacity+1,granule)
    result = []
    for plan in choices:
        wide = wide_step(base,plan,limits,service,read)
        expressions = (wide.vector,wide.matrix,wide.bank,wide.link,wide.prep,wide.last_commit,*wide.inputs,
                       *(credit_after(wide.releases,capacity,b) for b in demands))
        mapped = tuple(reduced(expr) for expr in expressions)
        assert len(mapped)==len(fields)
        assert all(key in fields for expr in mapped for key,_ in expr)
        result.append(mapped)
    return tuple(result)


def compose(state,one_step,fields,mode):
    known = dict(zip(fields,state.output,strict=True))
    terms = tuple(reduced(join(*(plus(dict(known[key]),offset) for key,offset in expr)))
                  for expr in one_step)
    return Transition((*state.order,mode),terms)


@lru_cache(maxsize=16384)
def expression_order(a,b):
    return expression_leq(a,b)


def full_leq(a,b):
    return all(x==y or expression_order(x,y) for x,y in zip(a.output,b.output,strict=True))


def prune(rows, budget):
    kept = []
    proofs = []
    comparisons = 0

    def dominates(a,b):
        nonlocal comparisons
        comparisons += 1
        return full_leq(a,b)

    for candidate in rows:
        witness = next((state for state in kept if dominates(state,candidate)),None)
        if witness is not None:
            proofs.append((candidate.order,witness.order))
        else:
            survivors = []
            for state in kept:
                if dominates(candidate,state):
                    proofs.append((state.order,candidate.order))
                else:
                    survivors.append(state)
            kept = [*survivors,candidate]
        if comparisons > budget:
            return None,(),comparisons
    return tuple(kept),tuple(proofs),comparisons


def close(choices,limits,service,read,spec):
    fields = coordinates(*limits[:2],spec["allocation_granule"])
    maps = stage_transfers(choices,limits,service,read,spec["allocation_granule"],fields)
    root = Transition((),tuple(((key,0),) for key in fields))
    layers = [(root,)]
    receipts = [dict(generated=1,survived=1,comparisons=0,proofs=())]
    remaining = spec["comparison_cap"]
    stopping = None
    for level in range(1,spec["closure_depth"]+1):
        active = layers[-1]
        rows = [compose(state,one,fields,mode) for state in active for mode,one in enumerate(maps)]
        kept,proofs,comparisons = prune(rows,remaining)
        if kept is None:
            stopping = dict(depth=level,reason="comparison_cap",attempts=comparisons)
            break
        layers.append(kept)
        receipts.append(dict(generated=len(rows),survived=len(kept),comparisons=comparisons,proofs=proofs))
        remaining -= comparisons
        if len(kept)>spec["frontier_cap"]:
            stopping = dict(depth=level+1,reason="frontier_cap",survived=len(kept))
            break
    return layers,receipts,stopping


def execute(state,choices,order,limits,rate,read):
    for i in order:
        state = run_stage(state,choices[i],limits,rate,read,0)
    return state


def order_reversal(states,choices,limits,rate,read):
    if len(choices)<2:
        return None
    prefix_orders = [tuple(x) for depth in (1,2,3) for x in product(range(len(choices)),repeat=depth)]
    for index,state in enumerate(states):
        prefixes = {order:execute(state,choices,order,limits,rate,read) for order in prefix_orders}
        for depth in (1,2,3):
            members = [x for x in prefix_orders if len(x)==depth]
            for a,b in product(members,repeat=2):
                after_a,after_b = prefixes[a],prefixes[b]
                if after_a[6]>=after_b[6]:
                    continue
                for c in ((0,),(1,),(0,0),(1,1)):
                    late_a = execute(after_a,choices,c,limits,rate,read)[6]
                    late_b = execute(after_b,choices,c,limits,rate,read)[6]
                    if late_a>late_b:
                        return dict(state=index,first=a,second=b,tail=c,
                                    prefix=(after_a[6]-SEED,after_b[6]-SEED),
                                    complete=(late_a-SEED,late_b-SEED))
    return None


def samples(tiles,record,limits,rate,read):
    state = start_state()
    values = [state]
    for i,(tile,row) in enumerate(zip(tiles,record["trace"],strict=True)):
        if i>=3:
            break
        state = run_stage(state,tile.plans[row["action"]],limits,rate,read,8 if row["observe"] else 0)
        values.append(state)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    previous = archive_json(checked(spec,"transfer_evidence"),"summary.json.gz")
    assert previous["protocol_sha256"] == sha256(checked(spec,"transfer_protocol").read_bytes()).hexdigest()
    outputs = {}
    for parent,vector,source,operators in cases(spec):
        limits = parent["input_slots"],parent["result_budget_bytes"],spec["layout"]
        for op,tiles,read in operators:
            choices = plans_key(wide_plans(tiles))
            for rate,case in zip(vector["rates"],source["result"][op],strict=True):
                key = op+"/"+",".join(map(str,rate))
                if key in outputs:
                    continue
                states = samples(tiles,case["settings"]["sum"]["8"],limits,rate,read)
                layers,receipts,stopping = close(choices,limits,rate,read,spec)
                assert len(layers)>spec["stress_length"]
                for i,level in enumerate(previous["descriptors"][key]["levels"]):
                    assert len(layers[i])<=level["paths"]
                levels = []
                for candidates in layers:
                    scalar = nondominated(tuple((candidate.order,candidate.output[0]) for candidate in candidates))
                    levels.append(dict(forms=len(scalar),samples=[project(s,scalar,limits) for s in states],
                                       witnesses=[c.order for c in candidates]))
                outputs[key] = dict(levels=levels,closure=receipts,stop=stopping,
                                    reversal=order_reversal(states,choices,limits,rate,read))
    args.output.mkdir(exist_ok=False,parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),profiles=outputs)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed wide transition closures over",len(outputs),"profiles",flush=True)


if __name__ == "__main__":
    main()
