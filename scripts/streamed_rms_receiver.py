"""Certify a streamed precision decision for an RMSNorm with a recomputed scale."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from conv_budgeted_issues import round_group, weights
from conv_lattice_promotion import raw_integer, source_arrays
from conv_shared_join import box_rows, cohort_inputs, group_ranges, row_blocks, spatial_rows
from streamed_receiver_admission import SEED, run_stage, start_state
from wide_suffix_transfer import compile_levels, plans_key, project


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/streamed-rms-receiver-20261216/protocol.json"
CONTROLS = (("floor",8),("prefix",0),("prefix",8),("aligned",8),("energy",8))


@dataclass(frozen=True)
class Tile:
    plans: tuple
    wide: tuple
    reference: tuple
    box: tuple
    errors: tuple
    actual: tuple


def conv_tile(menu, capture, original, traces, filters, kernels, lanes):
    out = len(kernels)
    ranges = group_ranges(kernels,lanes)
    direct = row_blocks(capture,filters,out,"im2col")
    r = spatial_rows("im2col",direct,range(36),36)
    reference = box_rows(r,ranges,lanes)
    basis = {path:[round_group(row,8)[1] for row in row_blocks(capture,filters,out,path)]
             for path in traces}
    errors,actual = [],[]
    for item in menu:
        path,prefix = item["path"],item["prefix"]
        trace = traces[path]
        active = trace["order"][:prefix]
        residuals = spatial_rows(path,basis[path],trace["order"],prefix)
        box = box_rows(residuals,ranges,lanes)
        realized = tuple(sum(trace["records"][i]["error"][j] for i in active)
                         for j in range(len(reference)))
        assert all(lo<=e<=hi for (lo,hi),e in zip(box,realized,strict=True))
        errors.append(box)
        actual.append(realized)
    return Tile(tuple(tuple(row["plan"]) for row in menu),
                tuple(i for i,item in enumerate(menu) if item["prefix"]==0),
                tuple(original["reference"]),reference,tuple(errors),tuple(actual))


def gemm_tile(capture, filters, outputs, lanes, positions, bits=8):
    source = source_arrays(capture)
    rows = tuple(tuple(raw_integer(lane[p])<<17 for lane in source) for p in positions)
    channels = len(rows[0])
    kernel = tuple(tuple(filters[o*channels+c][4] for c in range(channels)) for o in range(outputs))
    ranges = group_ranges(kernel,lanes)
    reference = box_rows(rows,ranges,lanes)
    values = tuple(2*sum(x*w for x,w in zip(row,k,strict=True)) for k in kernel for row in rows)
    residual = tuple(round_group(row,bits)[1] for row in rows)
    ranges_e = box_rows(residual,ranges,lanes)
    values_e = tuple(2*sum(x*w for x,w in zip(row,k,strict=True)) for k in kernel for row in residual)
    order = sorted(range(4),key=lambda j:max(abs(x) for i in range(j,len(reference),4) for x in ranges_e[i]))
    plans,bounds,actual = [],[],[]
    for count in range(5):
        used = set(order[:count])
        plans.append(("gemm",tuple(1 if i in used else 2 for i in range(4)),tuple(sorted(used)),(0,1,2,3)))
        bounds.append(tuple(x if j%4 in used else (0,0) for j,x in enumerate(ranges_e)))
        actual.append(tuple(x if j%4 in used else 0 for j,x in enumerate(values_e)))
    return Tile(tuple(plans),(0,),values,reference,tuple(bounds),tuple(actual))


def residual(capture, positions, outputs, multiple):
    source = source_arrays(capture)
    return tuple(multiple*(raw_integer(source[o][p])<<18) for o in range(outputs) for p in positions)


def receiver_tile(tile, bias):
    return Tile(tile.plans,tile.wide,tuple(x+b for x,b in zip(tile.reference,bias,strict=True)),
                tuple((lo+b,hi+b) for (lo,hi),b in zip(tile.box,bias,strict=True)),tile.errors,tile.actual)


def observed_moments(tile):
    energy = sum(max(lo,-hi,0)**2 for lo,hi in tile.box)
    alternatives = []
    for action in tile.errors:
        magnitude = sum(max(-lo,hi)**2 for lo,hi in action)
        cross = sum(min(a*c,a*d,b*c,b*d)
                    for (a,b),(c,d) in zip(tile.box,action,strict=True))
        alternatives.append((magnitude,cross))
    return energy,alternatives


def certify(error,cross,denominator,k,alignment):
    # Tangent cone on (x,sqrt(n*epsilon)) using exact integer arithmetic.
    divisor = 4*k**4
    sine2 = 4*k*k-1
    if divisor*error <= sine2*denominator:
        return True
    # Positive guaranteed alignment improves the sine bound via
    # (1-alpha) E <= alpha (R^2+2 C), dropping the helpful C^2 term.
    return alignment and cross>=0 and (divisor-sine2)*error <= sine2*(denominator+2*cross)


def solve(tiles,limits,service,read,k,method,fee,exact_eps):
    plans = plans_key(tuple(tiles[0].plans[i] for i in tiles[0].wide))
    assert all(plans_key(tuple(t.plans[i] for i in t.wide))==plans for t in tiles)
    levels = compile_levels(plans,limits,tuple(service),read,len(tiles))
    state = start_state()
    reserve = project(state,levels[len(tiles)][1],limits)
    result = dict(wide=reserve-SEED,trace=[])
    energy,error,cross = exact_eps,0,0
    known = exact_eps+sum(x*x for t in tiles for x in t.reference) if method == "energy" else None
    for i,tile in enumerate(tiles):
        continuation = levels[len(tiles)-i-1][1]
        wide = [run_stage(state,tile.plans[j],limits,service,read,fee) for j in tile.wide]
        observe = any(project(after,continuation,limits)<=reserve for after in wide)
        if observe:
            increment,moments = observed_moments(tile)
            energy += increment
            choices = tuple(enumerate(moments))
        else:
            choices = tuple((j,(0,0)) for j in tile.wide)
        denominator = known if known is not None else exact_eps if method=="floor" else energy
        valid = []
        for j,(extra,align) in choices:
            e,c = error+extra,cross+align
            if certify(e,c,denominator,k,method=="aligned"):
                after = run_stage(state,tile.plans[j],limits,service,read,fee if observe else 0)
                time = project(after,continuation,limits)
                if time<=reserve:
                    valid.append((time,e,j,c,after))
        reserve,error,j,cross,state = min(valid,key=lambda row:row[:3])
        result["trace"].append(dict(action=j,observe=observe,energy=denominator,error=error,
                                    cross=cross,reserve=reserve-SEED))
    result["last"] = state[6]-SEED
    assert reserve==state[6] and result["last"]<=result["wide"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    previous = archive_json(checked(spec,"transfer_evidence"),"summary.json.gz")
    assert previous["protocol_sha256"] == sha256(checked(spec,"transfer_protocol").read_bytes()).hexdigest()
    results = []
    for parent,numeric,cohort,vector,traces,captures,exact in cohort_inputs(spec):
        channels,outputs = numeric["channels_per_band"],numeric["active_outputs"]
        filters = weights(channels,outputs,cohort["family"])
        kernels = tuple(tuple(filters[o*channels+c][tap] for tap in range(9) for c in range(channels))
                        for o in range(outputs))
        menu = cohort["menu"]
        conv = [conv_tile(m,x,y,t,filters,kernels,spec["range_lanes"])
                for m,x,y,t in zip(menu,captures,exact,traces,strict=True)]
        gemm = [gemm_tile(x,filters,outputs,spec["range_lanes"],spec["gemm_positions"]) for x in captures]
        unchanged = [residual(x,spec["gemm_positions"],outputs,spec["residual_multiplier"]) for x in captures]
        limits = parent["input_slots"],parent["result_budget_bytes"],spec["layout"]
        result = {}
        for op,tiles,read in (("conv",conv,spec["conv_read_slots"]),("gemm",gemm,spec["gemm_read_slots"])):
            result[op] = {}
            n = sum(len(t.box) for t in tiles)
            eps = n*(1<<(302+spec["rms_epsilon_power"]))
            for name,rows in (("rms",tiles),("residual",[receiver_tile(t,bias) for t,bias in zip(tiles,unchanged,strict=True)])):
                result[op][name] = [{str(k):{f"{mode}/{fee}":solve(rows,limits,rate,read,k,mode,fee,eps)
                                           for mode,fee in CONTROLS}
                                    for k in spec["tolerances"]} for rate in vector["rates"]]
        results.append(dict(keys=cohort["keys"],family=cohort["family"],result=result))
    args.output.mkdir(exist_ok=False,parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),cohorts=results)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed streamed RMS certificates for",len(results),"cohorts",flush=True)


if __name__ == "__main__":
    main()
