"""Screen a selective convolution observer with certified optimistic endpoint bounds."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from conv_budgeted_issues import weights
from conv_cohort_service import EMPTY
from conv_observed_scale_service import preload
from conv_relu_information import input_records
from conv_result_release_granularity import step
from conv_shared_join import box_rows, group_ranges, row_blocks, spatial_branches, spatial_rows
from conv_vector_join import readout_reference, relu_range, signed


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-selective-refinement-20261216/protocol.json"
FULL = 15
MASKS = tuple(sorted(range(16),key=lambda mask:(mask.bit_count(),mask)))


def projected_limits(kernels, coarse, fine):
    result = []
    for kernel in kernels:
        row = []
        for begin in range(0,len(kernel),coarse):
            children = [kernel[i:i+fine] for i in range(begin,begin+coarse,fine)]
            row.append((max(map(min,children)),min(map(max,children))))
        result.append(tuple(row))
    return result


def optimistic_reference(rows, limits, lanes):
    """Return an upper bound on the refined lower endpoint, and the converse."""
    boxes = [[] for _ in limits]
    for values in rows:
        masses = [(sum(max(0,x) for x in values[i:i+lanes]),sum(max(0,-x) for x in values[i:i+lanes]))
                  for i in range(0,len(values),lanes)]
        for box,coeffs in zip(boxes,limits,strict=True):
            left = right = 0
            for (p,n),(a,b) in zip(masses,coeffs,strict=True):
                left += 2*(a*p-b*n)
                right += 2*(b*p-a*n)
            box.append((left,right))
    return [edge for box in boxes for edge in box]


def action_boxes(menu, capture, original, traces, filters, kernels, spec):
    coarse_lanes,fine_lanes = spec["range_lanes"],spec["selective_lanes"]
    coarse_ranges = group_ranges(kernels,coarse_lanes)
    coarse,actions = spatial_branches(menu,capture,original,traces,filters,kernels,coarse_ranges,coarse_lanes)
    direct = row_blocks(capture,filters,len(kernels),"im2col")
    raw = spatial_rows("im2col",direct,range(36),36)
    fine = box_rows(raw,group_ranges(kernels,fine_lanes),fine_lanes)
    hope = optimistic_reference(raw,projected_limits(kernels,coarse_lanes,fine_lanes),coarse_lanes)
    bounds = []
    for action in actions:
        residuals = box_rows(action.rows,coarse_ranges,coarse_lanes)
        entries = []
        for (c0,c1),(f0,f1),(p0,p1),error,coarse_error,actual in zip(
            coarse,fine,hope,residuals,action.enclosed,action.exact,strict=True
        ):
            refined_reference = max(c0,f0),min(c1,f1)
            hopeful_reference = max(c0,p0),min(c1,p1)
            assert hopeful_reference[0] >= refined_reference[0] and hopeful_reference[1] <= refined_reference[1]
            f_lo,f_hi = relu_range(refined_reference,error)
            p_lo,p_hi = relu_range(hopeful_reference,error)
            new = max(coarse_error[0],f_lo),min(coarse_error[1],f_hi)
            hopeful = max(coarse_error[0],p_lo),min(coarse_error[1],p_hi)
            assert new[0] <= actual <= new[1]
            assert hopeful[0] >= new[0] and hopeful[1] <= new[1]
            entries.append((coarse_error,new,hopeful))
        bounds.append(tuple(entries))
    return coarse,bounds


def oriented_sum(a,b,s,t):
    left,right = signed(a,s),signed(b,t)
    return left[0]+right[0],left[1]+right[1]


def pair_menu(left,right,coeffs):
    return { (i,j): tuple(tuple(oriented_sum(a[u],b[v],*coeffs)
                                for u,v in product(range(3),repeat=2))
                          for a,b in zip(x,y,strict=True))
             for i,x in enumerate(left) for j,y in enumerate(right) }


def passes(left,right,reference,tolerance,mask,control):
    kinds = tuple(control if mask & (1<<i) else 0 for i in range(4))
    a,b = 3*kinds[0]+kinds[1],3*kinds[2]+kinds[3]
    for lrow,rrow,box in zip(left,right,reference,strict=True):
        l0,l1 = lrow[a]
        r0,r1 = rrow[b]
        low,high = relu_range(box,(l0+r0,l1+r1))
        if max(-low,high) > tolerance:
            return False
    return True


def schedule(menu, selection, mask, limits, rate, charge):
    state = EMPTY
    for i,(row,j) in enumerate(zip(menu,selection,strict=True)):
        before,raw = preload(state,limits,rate,0,charge if mask & (1<<i) else 0)
        after,_ = step(before,row[j]["plan"],limits,rate)
        state = (raw,*after[1:])
    return state[6]


def best_update(current,finish,mask,selection):
    candidate = (finish,mask.bit_count(),mask,selection)
    return candidate if current is None or candidate < current else current


def admitted_masks(sequence, pair, refs, counts, min_coarse):
    left,right = pair[0][sequence[:2]],pair[1][sequence[2:]]
    box,tol = refs
    if passes(left,right,box,tol,0,1):
        counts["coarse"] += 1
        min_coarse.append(sequence)
        return (0,),(0,)
    admits = [],[]
    for control,minimal in enumerate(admits,1):
        if passes(left,right,box,tol,FULL,control):
            for mask in MASKS[1:]:
                if any(old & mask == old for old in minimal):
                    continue
                if passes(left,right,box,tol,mask,control):
                    minimal.append(mask)
    assert all(any(value & mask == value for value in admits[1]) for mask in admits[0])
    counts["fine_full"] += bool(admits[0])
    counts["hope_full"] += bool(admits[1])
    return tuple(admits[0]),tuple(admits[1])


def solve(menu, pair, refs, rate, limits, charge):
    counts = dict(coarse=0,fine_full=0,hope_full=0)
    sequences = tuple(product(*(range(len(r)) for r in menu)))
    coarse = []
    possibilities = [admitted_masks(s,pair,refs,counts,coarse) for s in sequences]
    records = []
    for service in rate:
        times = {}

        def finish(selection,mask):
            key = selection,mask
            if key not in times:
                times[key] = schedule(menu,selection,mask,limits,service,charge)
            return times[key]

        base = min((finish(s,0),0,0,s) for s in coarse)
        actual = base
        frontier = {0:base}
        for seq,(fine,hope) in zip(sequences,possibilities,strict=True):
            if (fine or hope) and finish(seq,0) < base[0]:
                for mask in fine:
                    actual = best_update(actual,finish(seq,mask),mask,seq)
                for mask in hope:
                    frontier[mask] = best_update(frontier.get(mask),finish(seq,mask),mask,seq)
        ideal = min(frontier.values())
        assert ideal[0] <= actual[0] <= base[0]
        zero_headroom = [s for s in coarse if finish(s,0) == base[0]]
        guarded = min(witness for mask,witness in frontier.items()
                      if witness[0] < base[0] and any(finish(s,mask) == base[0] for s in zero_headroom)
                      or mask == 0)

        def after_observation(chosen):
            if chosen == 0:
                return base
            # The selected acquisition is sunk for every fallback.
            return min((finish(s,chosen),chosen.bit_count(),chosen,s)
                       for s,(fine,_) in zip(sequences,possibilities,strict=True)
                       if any(mask & chosen == mask for mask in fine))

        policy = after_observation(ideal[2])
        safe = after_observation(guarded[2])
        assert safe[0] <= base[0]
        full = min((finish(s,FULL),4,FULL,s) for s,(fine,_) in zip(sequences,possibilities,strict=True) if fine)
        records.append(dict(baseline=base,best=actual,optimistic=ideal,policy=policy,
                            guarded=safe,full=full))
    return counts,records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    previous = archive_json(checked(spec,"information_evidence"),"summary.json.gz")
    assert previous["protocol_sha256"] == sha256(checked(spec,"information_protocol").read_bytes()).hexdigest()
    results = []
    for ((data,_),prior) in zip(input_records(spec),previous["cohorts"],strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = data
        assert prior["keys"] == cohort["keys"] and prior["family"] == cohort["family"]
        channels,outputs = numeric["channels_per_band"],numeric["active_outputs"]
        filters = weights(channels,outputs,cohort["family"])
        kernels = tuple(tuple(filters[o*channels+c][tap] for tap in range(9) for c in range(channels))
                        for o in range(outputs))
        menu = cohort["menu"]
        hulls,options = zip(*(action_boxes(a,b,c,d,filters,kernels,spec)
                              for a,b,c,d in zip(menu,captures,exact,traces,strict=True)),strict=True)
        counts,settings = {},{}
        for name,signs in spec["readouts"].items():
            ref,_ = readout_reference(hulls,[x["reference"] for x in exact],signs)
            limit = vector["scales"][name]["exact"]//spec["denominator"]
            tables = [pair_menu(options[i],options[i+1],signs[i:i+2]) for i in (0,2)]
            service = parent["input_slots"],parent["result_budget_bytes"],spec["layout"]
            counts[name],settings[name] = solve(menu,tables,(ref,limit),vector["rates"],service,spec["charge_slots"])
            assert counts[name]["coarse"] == prior["counts"][name]["box"]
            assert counts[name]["coarse"]+counts[name]["fine_full"] == prior["counts"][name]["G2"]
            for row,old in zip(settings[name],prior["best"],strict=True):
                assert row["baseline"][0] == old[name]["box/0"]["last"]
                assert row["full"][0] == old[name]["G2/8"]["last"]
        results.append(dict(keys=cohort["keys"],family=cohort["family"],counts=counts,settings=settings))
    args.output.mkdir(exist_ok=False,parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),cohorts=results)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed selective observers for",len(results),"cohorts",flush=True)


if __name__ == "__main__":
    main()
