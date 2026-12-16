"""Stream certificate admission with an exact-width completion as a guard."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from conv_budgeted_issues import round_group, weights
from conv_cohort_service import EMPTY
from conv_lattice_promotion import raw_integer, source_arrays
from conv_result_release_granularity import step
from conv_shared_join import box_rows, cohort_inputs, group_ranges, spatial_branches
from conv_vector_join import relu_range, signed


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/streamed-receiver-admission-20261216/protocol.json"
SEED = 16
FLOOR = 1 << 153


@dataclass(frozen=True)
class Tile:
    plans: tuple
    envelopes: tuple
    refs: tuple
    exact: tuple
    errors: tuple
    wide: tuple


def conv_tile(menu, capture, original, traces, filters, kernels, lanes):
    ranges = group_ranges(kernels,lanes)
    reference,actions = spatial_branches(menu,capture,original,traces,filters,kernels,ranges,lanes)
    return Tile(tuple(tuple(row["plan"]) for row in menu),tuple(a.enclosed for a in actions),tuple(reference),
                tuple(original["reference"]),tuple(a.exact for a in actions),
                tuple(i for i,row in enumerate(menu) if row["prefix"]==0))


def gemm_tile(capture, filters, outputs, lanes, positions):
    # A standalone batched linear layer uses four spatial capture positions
    # as input rows. The central-tap coefficients define a fixed dense matrix.
    image = source_arrays(capture)
    rows = tuple(tuple(raw_integer(lane[p])<<17 for lane in image) for p in positions)
    channels = len(rows[0])
    kernel = tuple(tuple(filters[o*channels+c][4] for c in range(channels)) for o in range(outputs))
    ranges = group_ranges(kernel,lanes)
    ref = box_rows(rows,ranges,lanes)
    exact = tuple(2*sum(x*w for x,w in zip(row,k,strict=True)) for k in kernel for row in rows)
    residual = tuple(round_group(row,8)[1] for row in rows)
    bound = box_rows(residual,ranges,lanes)
    exact_e = tuple(2*sum(x*w for x,w in zip(row,k,strict=True)) for k in kernel for row in residual)
    order = sorted(range(4),key=lambda j:max(abs(x) for i in range(j,len(ref),4) for x in bound[i]))
    plans,envelopes,realized = [],[],[]
    for count in range(5):
        narrow = set(order[:count])
        plans.append(("gemm",tuple(1 if i in narrow else 2 for i in range(4)),tuple(sorted(narrow)),(0,1,2,3)))
        envelopes.append(tuple(relu_range(x,d) if j%4 in narrow else (0,0)
                               for j,(x,d) in enumerate(zip(ref,bound,strict=True))))
        realized.append(tuple(max(0,x+d)-max(0,x) if j%4 in narrow else 0
                              for j,(x,d) in enumerate(zip(exact,exact_e,strict=True))))
    assert all(lo <= err <= hi for row,e in zip(envelopes,realized,strict=True)
               for (lo,hi),err in zip(row,e,strict=True))
    return Tile(tuple(plans),tuple(envelopes),ref,exact,tuple(realized),(0,))


def start_state():
    return (SEED,*EMPTY[1:])


def run_stage(state, plan, limits, rate, source_slots, fee):
    bank, *rest = state
    inputs = rest[6]
    capacity = limits[0]
    raw = max(bank,inputs[-capacity] if len(inputs)>=capacity else SEED)+source_slots
    before = (raw+fee-16,*rest[:6],(),rest[7])
    after,_ = step(before,plan,limits,rate)
    assert after[0] == raw+fee
    # The virtual read used by the downstream clock never occupies the bank.
    return (raw,*after[1:7],(*inputs,after[4]),after[8])


def wide_plans(tiles):
    plans = tuple(tiles[0].plans[i] for i in tiles[0].wide)
    assert all(tuple(t.plans[i] for i in t.wide)==plans for t in tiles)
    return plans


def completion(state, choices, remaining, limits, rate, source_slots):
    if remaining == 0:
        return state[6]
    return min(completion(run_stage(state,plan,limits,rate,source_slots,0),choices,remaining-1,
                          limits,rate,source_slots) for plan in choices)


def exact_receiver_scale(tiles, signs):
    return max(FLOOR,max(sum(sign*max(0,x) for sign,x in zip(signs,values,strict=True))
                         for values in zip(*(t.exact for t in tiles),strict=True)))


def bound_update(intervals, branch, direction):
    return tuple((a+c,b+d) for (a,b),(c,d) in zip(intervals,(signed(row,direction) for row in branch),strict=True))


def score(intervals):
    return max(max(-lo,hi) for lo,hi in intervals)


def decision(state, tile, epoch, paid, intervals, lower, direction, limit, exact, wide, limits, rate, read, fee):
    incoming = tuple(max(0,lo) for lo,_ in tile.refs)
    target = tuple(a+b for a,b in zip(lower,incoming,strict=True)) if exact[0] else lower
    scale = exact[1] if exact[1] is not None else max(FLOOR,max(target))
    candidates = []
    for i,(plan,hull) in enumerate(zip(tile.plans,tile.envelopes,strict=True)):
        interval = bound_update(intervals,hull,direction)
        bound = score(interval)
        if bound*limit > scale:
            continue
        after = run_stage(state,plan,limits,rate,read,fee)
        horizon = completion(after,wide,epoch,limits,rate,read)
        if horizon <= paid:
            candidates.append((horizon,bound,i,after,interval))
    value,bound,index,after,interval = min(candidates,key=lambda row:row[:3])
    return value,bound,index,after,interval,target,scale


def causal(tiles, signs, limits, rate, read, fee, denominator, supplied_scale):
    state = start_state()
    choices = wide_plans(tiles)
    n = len(tiles)
    lower = tuple(0 for _ in tiles[0].refs)
    current = tuple((0,0) for _ in lower)
    best = completion(state,choices,n,limits,rate,read)
    trace = []
    for i,(tile,direction) in enumerate(zip(tiles,signs,strict=True)):
        remaining = n-i-1
        fallback = [(completion(after,choices,remaining,limits,rate,read),idx,after)
                    for idx in tile.wide for after in (run_stage(state,tile.plans[idx],limits,rate,read,fee),)]
        observe = min(fallback,key=lambda row:row[:2])[0] <= best
        if observe:
            best,bound,index,state,current,lower,scale = decision(
                state,tile,remaining,best,current,lower,direction,denominator,
                (all(x==1 for x in signs),supplied_scale),choices,limits,rate,read,fee)
        else:
            best,index,state = min((completion(after,choices,remaining,limits,rate,read),idx,after)
                                   for idx in tile.wide
                                   for after in (run_stage(state,tile.plans[idx],limits,rate,read,0),))
            bound,scale = score(current),supplied_scale or max(FLOOR,max(lower))
        trace.append(dict(action=index,observe=observe,bound=bound,scale=scale,reserve=best-SEED))
    assert best == state[6]
    return dict(last=best-SEED,trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    previous = archive_json(checked(spec,"comparison_evidence"),"summary.json.gz")
    assert previous["protocol_sha256"] == sha256(checked(spec,"comparison_protocol").read_bytes()).hexdigest()
    results = []
    for data,prior in zip(cohort_inputs(spec),previous["cohorts"],strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = data
        assert prior["keys"] == cohort["keys"] and prior["family"] == cohort["family"]
        channels,outputs = numeric["channels_per_band"],numeric["active_outputs"]
        filters = weights(channels,outputs,cohort["family"])
        kernels = tuple(tuple(filters[o*channels+c][tap] for tap in range(9) for c in range(channels))
                        for o in range(outputs))
        menu = cohort["menu"]
        conv = [conv_tile(m,x,y,t,filters,kernels,spec["range_lanes"])
                for m,x,y,t in zip(menu,captures,exact,traces,strict=True)]
        gemm = [gemm_tile(x,filters,outputs,spec["range_lanes"],spec["gemm_positions"]) for x in captures]
        limits = parent["input_slots"],parent["result_budget_bytes"],spec["layout"]
        result = {}
        for op,tiles,read in (("conv",conv,spec["conv_read_slots"]),("gemm",gemm,spec["gemm_read_slots"])):
            wide = wide_plans(tiles)
            entries = []
            for rate in vector["rates"]:
                control = completion(start_state(),wide,len(tiles),limits,rate,read)-SEED
                cfg = {}
                for name,signs in spec["readouts"].items():
                    scale = exact_receiver_scale(tiles,signs)
                    cfg[name] = {str(fee):causal(tiles,signs,limits,rate,read,fee,spec["denominator"],None)
                                 for fee in spec["observation_slots"]}
                    cfg[name]["supplied"] = causal(tiles,signs,limits,rate,read,0,spec["denominator"],scale)
                entries.append(dict(wide=control,settings=cfg))
            result[op] = entries
        results.append(dict(keys=cohort["keys"],family=cohort["family"],result=result))
    args.output.mkdir(exist_ok=False,parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),cohorts=results)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed convolution and GEMM streamed receiver policies over",len(results),"cohorts",flush=True)


if __name__ == "__main__":
    main()
