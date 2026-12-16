"""Audit compiled wide suffix forecasts against a separate resource graph."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from audit_conv_release_overhead_budgets import EMPTY
from audit_streamed_receiver_admission import convolution, graph_advance, linear
from conv_shared_join import cohort_inputs
from wide_suffix_transfer import PROTOCOL, compile_levels, plans_key


SEED = 16


def independent_cases(spec):
    stream = archive_json(checked(spec,"stream_evidence"),"summary.json.gz")
    assert stream["protocol_sha256"] == sha256(checked(spec,"stream_protocol").read_bytes()).hexdigest()
    for data,prior in zip(cohort_inputs(spec),stream["cohorts"],strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = data
        assert prior["keys"] == cohort["keys"] and prior["family"] == cohort["family"]
        family = prior["family"]
        channels,outputs = numeric["channels_per_band"],numeric["active_outputs"]
        menu = cohort["menu"]
        conv = [convolution(m,x,r,t,family,numeric,spec["range_lanes"])
                for m,x,r,t in zip(menu,captures,exact,traces,strict=True)]
        gemm = [linear(x,family,channels,outputs,spec["range_lanes"],spec["gemm_positions"]) for x in captures]
        yield parent,vector,prior,(("conv",conv,spec["conv_read_slots"]),("gemm",gemm,spec["gemm_read_slots"]))


def evaluate(state,plans,remaining,limits,service,read,counts):
    if remaining == 0:
        counts["numeric_leaves"] += 1
        return state[6]
    counts["numeric_edges"] += len(plans)
    return min(evaluate(graph_advance(state,plan,limits,service,read,0),plans,remaining-1,
                        limits,service,read,counts) for plan in plans)


def audit_form(form,order,state,plans,capacity,service,read):
    """Check all retained affine terms at the independent state boundary."""
    slots,cap,_ = capacity
    old = state[8]
    credit = state[9]
    clock = {"bank":state[0],"prep":state[1],"matrix":state[4],"link":state[5],"vector":state[6],
             "commit":state[3][-1] if state[3] else 0}
    history = ((SEED,)*slots+state[7])[-slots:]

    def value(key):
        name,i = key
        if name == "input":
            return history[i]
        if name == "credit":
            total = credit[-1]+i
            if total <= cap:
                return 0
            return next(t for t,x in zip(old,credit[1:],strict=True) if total-x <= cap)
        return clock[name]

    answer = max(value(key)+offset for key,offset in form)
    after = state
    for i in order:
        after = graph_advance(after,plans[i],(cap,slots),service,read,0)
    assert answer == after[6]
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    counts = Counter()
    workload = {}
    seen = set()
    for row,(parent,vector,prior,operators) in zip(report["cohorts"],independent_cases(spec),strict=True):
        assert row["keys"] == prior["keys"] and row["family"] == prior["family"]
        limits = parent["result_budget_bytes"],parent["input_slots"]
        compiled_limits = limits[1],limits[0],spec["layout"]
        for op,tiles,read in operators:
            plans = [tiles[0]["plans"][i] for i in tiles[0]["wide"]]
            assert all([t["plans"][i] for i in t["wide"]]==plans for t in tiles)
            for service,observed,record in zip(vector["rates"],row["result"][op],prior["result"][op],strict=True):
                key = op+"/"+",".join(map(str,service))
                desc = report["descriptors"][key]
                detail = workload.setdefault(op,Counter())
                levels = compile_levels(plans_key(plans),compiled_limits,tuple(service),read,spec["stress_length"])
                start = (SEED,*EMPTY[1:])
                initial = evaluate(start,plans,len(tiles),limits,service,read,counts)
                assert observed["wide"] == initial == record["wide"]+SEED
                sample = start
                for name,settings in record["settings"].items():
                    for fee_key,trace in settings.items():
                        state = start
                        fee = 0 if fee_key == "supplied" else int(fee_key)
                        expected = observed["computed"][name][fee_key]
                        observations = []
                        for i,(tile,chosen) in enumerate(zip(tiles,trace["trace"],strict=True)):
                            duration = len(tiles)-i-1
                            detail["wide_paths_sum"] += len(tile["plans"])*desc["levels"][duration]["paths"]
                            detail["kept_paths_sum"] += len(tile["plans"])*desc["levels"][duration]["retained"]
                            detail["compiled_terms_sum"] += len(tile["plans"])*desc["levels"][duration]["terms"]
                            early_fee = fee if chosen["observe"] else 0
                            after = [graph_advance(state,plan,limits,service,read,early_fee) for plan in tile["plans"]]
                            results = [evaluate(a,plans,duration,limits,service,read,counts) for a in after]
                            assert results == expected["values"][i]
                            state = after[chosen["action"]]
                            assert results[chosen["action"]] == chosen["reserve"]+SEED
                            assert expected["work"][i] == [len(after),desc["levels"][duration]["retained"],
                                                           desc["levels"][duration]["terms"]]
                            detail["candidate_queries"] += len(results)
                            sample = state
                            observations.extend(after[:1])
                        # Check each retained function individually at diverse live
                        # boundaries, including after an admitted narrow tile.
                        if key not in seen:
                            for boundary in observations:
                                for count in (1,2,3):
                                    for suffix,formula in levels[count][1]:
                                        audit_form(formula,suffix,boundary,plans,compiled_limits,service,read)
                                        counts["individual_function_checks"] += 1
                if key not in seen:
                    seen.add(key)
                    for remaining,(count,maps) in enumerate(levels):
                        summary = desc["levels"][remaining]
                        assert count == len(plans)**remaining == summary["paths"]
                        assert len(maps)==summary["retained"]
                        assert sum(len(form) for _,form in maps)==summary["terms"]
                    values = []
                    for boundary in (start,sample):
                        scalar = evaluate(boundary,plans,spec["stress_length"],limits,service,read,counts)
                        compiled = min(audit_form(form,suffix,boundary,plans,compiled_limits,service,read)
                                       for suffix,form in levels[-1][1])
                        assert compiled == scalar
                        values.append(scalar)
                        counts["stress_frontiers"] += 1
                    assert values == desc["stress"]
        counts["cohorts"] += 1
    summary = dict(counts=dict(counts),totals=workload,descriptors=report["descriptors"])
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({key:summary[key] for key in ("counts","totals")}),flush=True)


if __name__ == "__main__":
    main()
