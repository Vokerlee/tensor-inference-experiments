"""Audit inductive transition certificates and compare exact wide horizons."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from pathlib import Path
import json

from audit_conv_release_overhead_budgets import EMPTY
from audit_streamed_receiver_admission import graph_advance
from audit_wide_suffix_transfer import evaluate, independent_cases
from wide_suffix_transfer import boundary, wide_step


PROTOCOL = Path(__file__).resolve().parents[1] / "data/wide-transition-closure-20261216/protocol.json"
SEED = 16


def old_credit(records,capacity,demand):
    """Use cumulative forward releases rather than the compiler's suffix scan."""
    from wide_suffix_transfer import term

    remaining = sum(size for _,size in records)+demand-capacity
    if remaining <= 0:
        return term("credit",demand+sum(size for _,size in records))
    for release,size in records:
        remaining -= size
        if remaining <= 0:
            return release
    raise AssertionError("A legal reservation must become available")


def term_order(lower,upper):
    a,d = lower
    b,e = upper
    return d<=e and (a==b or (a[0]==b[0] and a[0] in ("input","credit") and a[1]<=b[1]))


def minimal(expression):
    entries = tuple(sorted(expression.items()))
    return tuple(e for e in entries if not any(term_order(e,f) for f in entries if e!=f))


def signature(state,capacity,granule):
    clocks = (state.vector,state.matrix,state.bank,state.link,state.prep,state.last_commit,*state.inputs)
    releases = tuple(old_credit(state.releases,capacity,d) for d in range(granule,capacity+1,granule))
    return tuple(map(minimal,(*clocks,*releases)))


def ordered(a,b):
    if a==b:
        return True
    return all(all(any(term_order(l,r) for r in target) for l in source)
               for source,target in zip(a,b,strict=True))


def prove_layers(profile,choices,rate,limits,read,granule,work):
    slots,capacity,_ = limits
    base = boundary(slots)
    states = {():base}
    vector_forms = []
    for depth,(level,receipt) in enumerate(zip(profile["levels"],profile["closure"],strict=True)):
        if depth:
            states = {(*order,i):wide_step(state,action,limits,rate,read)
                      for order,state in states.items() for i,action in enumerate(choices)}
        assert len(states)==receipt["generated"]
        wins = {tuple(seq) for seq in level["witnesses"]}
        edges = {tuple(a):tuple(b) for a,b in receipt["proofs"]}
        assert len(edges)==len(receipt["proofs"]) and len(wins)==receipt["survived"]
        assert wins.isdisjoint(edges) and set(states)==wins|edges.keys()
        if edges:
            forms = {order:signature(state,capacity,granule) for order,state in states.items()}
            for loser,winner in edges.items():
                assert loser!=winner and winner in forms
                assert ordered(forms[winner],forms[loser]),(depth,loser,winner)
                target = winner
                visited = {loser}
                while target in edges:
                    assert target not in visited
                    visited.add(target)
                    target = edges[target]
                assert target in wins
                work["dominance_certificates"] += 1
        states = {order:state for order,state in states.items() if order in wins}
        vector_forms.append({order:minimal(state.vector) for order,state in states.items()})
        work["generated_transitions"] += receipt["generated"]
    assert len(vector_forms) == len(profile["levels"])
    return vector_forms


def execute(state,choices,sequence,limits,rate,read):
    for i in sequence:
        state = graph_advance(state,choices[i],limits,rate,read,0)
    return state


def query(state,term,capacity,slots):
    family,i = term
    if family=="input":
        return ((SEED,)*slots+state[7])[-slots:][i]
    if family=="commit":
        return state[3][-1] if state[3] else 0
    if family=="credit":
        need = state[9][-1]+i
        if need<=capacity:
            return 0
        return next(t for t,x in zip(state[8],state[9][1:],strict=True) if need-x<=capacity)
    return state[{"bank":0,"prep":1,"matrix":4,"link":5,"vector":6}[family]]


def samples(tiles,record,limits,rate,read):
    state = (SEED,*EMPTY[1:])
    retained = [state]
    for tile,action in zip(tiles[:3],record["trace"][:3],strict=True):
        state = graph_advance(state,tile["plans"][action["action"]],limits,rate,read,8 if action["observe"] else 0)
        retained.append(state)
    return retained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    work = Counter()
    summaries = {}
    reversals = {}
    seen = set()
    for parent,vector,source,operators in independent_cases(spec):
        capacity,slots = parent["result_budget_bytes"],parent["input_slots"]
        numeric_limits = capacity,slots
        limits = slots,capacity,spec["layout"]
        for op,tiles,read in operators:
            choices = [tiles[0]["plans"][i] for i in tiles[0]["wide"]]
            assert all([t["plans"][i] for i in t["wide"]]==choices for t in tiles)
            for service,case in zip(vector["rates"],source["result"][op],strict=True):
                key = op+"/"+",".join(map(str,service))
                if key in seen:
                    continue
                seen.add(key)
                profile = report["profiles"][key]
                frames = samples(tiles,case["settings"]["sum"]["8"],numeric_limits,service,read)
                vector_forms = prove_layers(profile,choices,service,limits,read,spec["allocation_granule"],work)
                deep = len(vector_forms)-1
                for length,(layer,declared) in enumerate(zip(vector_forms,profile["levels"],strict=True)):
                    for state,value in zip(frames,declared["samples"],strict=True):
                        if length <= spec["exhaustive_depth"]:
                            assert value == evaluate(state,choices,length,numeric_limits,service,read,work)
                            work["exhaustive_horizons"] += 1
                        else:
                            best = min(max(query(state,k,capacity,slots)+c for k,c in expression)
                                       for expression in layer.values())
                            assert value == best
                            if length==deep:
                                numeric = min(execute(state,choices,order,numeric_limits,service,read)[6]
                                              for order in layer)
                                assert best == numeric
                                work["deep_witness_replays"] += len(layer)
                    work["layer_checks"] += 1
                reversal = profile["reversal"]
                if reversal:
                    base = frames[reversal["state"]]
                    a = execute(base,choices,reversal["first"],numeric_limits,service,read)
                    b = execute(base,choices,reversal["second"],numeric_limits,service,read)
                    a2 = execute(a,choices,reversal["tail"],numeric_limits,service,read)
                    b2 = execute(b,choices,reversal["tail"],numeric_limits,service,read)
                    assert reversal["prefix"] == [a[6]-SEED,b[6]-SEED]
                    assert reversal["complete"] == [a2[6]-SEED,b2[6]-SEED]
                    assert a[6]<b[6] and a2[6]>b2[6]
                    reversals[key] = reversal
                summaries[key] = dict(depth=deep,closure=[{k:v for k,v in receipt.items() if k!="proofs"}
                                                          for receipt in profile["closure"]],
                                      forms=[row["forms"] for row in profile["levels"]],stop=profile["stop"])
    assert seen == set(report["profiles"])
    summary = dict(counts=dict(work),totals=summaries,reversals=reversals)
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({key:summary[key] for key in ("counts","reversals")}),flush=True)


if __name__ == "__main__":
    main()
