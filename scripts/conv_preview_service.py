"""Price coarse multi-tile lookahead and raw-patch residence in hardware convolution."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked
from conv_budgeted_issues import weights
from conv_cohort_service import EMPTY
from conv_result_release_granularity import step
from conv_selective_refinement import action_boxes, admitted_masks, pair_menu
from conv_relu_information import input_records
from conv_vector_join import readout_reference, timings


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-preview-service-20261216/protocol.json"
FULL = 15
POLICIES = ("baseline","full","best","policy","guarded")
LAYOUTS = {"reread":(2,0),"first":(2,1),"edges":(2,9),"resident":(4,15)}


def can_preview(slots, keep):
    held = 0
    for i in range(4):
        if held == slots:
            return False
        held += int(bool(keep & (1<<i)))
    return True


def schedule(menu, selection, observe, retention, capacity, limits, rate, spec):
    """Retained raw tiles enter after the gate without a second bank read."""
    assert can_preview(capacity,retention)
    state = EMPTY
    read = spec["preview_read_slots"]
    bank = gate = 4*read
    occupied = {i:None for i in range(4) if retention & (1<<i)}
    timeline = []
    for i,j in enumerate(selection):
        reused = i in occupied
        if reused:
            raw = gate
        else:
            bank = max(bank,gate)
            occupied = {tile:end for tile,end in occupied.items() if end is None or end > bank}
            if len(occupied) >= capacity:
                release = min(end for end in occupied.values() if end is not None)
                bank = max(bank,release)
                occupied = {tile:end for tile,end in occupied.items() if end is None or end > bank}
            assert len(occupied) < capacity
            bank += read
            raw = bank
        eligible = raw+(spec["charge_slots"] if observe & (1<<i) else 0)
        virtual = (eligible-16,*state[1:7],(),state[8])
        state,_ = step(virtual,menu[i][j]["plan"],limits,rate)
        occupied[i] = state[4]
        timeline.append((raw,eligible,state[4],state[6]))
    return state[6],tuple(timeline)


def readout_options(menu, options, reference, tolerance, signs):
    tables = [pair_menu(options[i],options[i+1],signs[i:i+2]) for i in (0,2)]
    coarse = []
    counts = dict(coarse=0,fine_full=0,hope_full=0)
    fine = []
    for selection in product(*(range(len(row)) for row in menu)):
        admitted,_ = admitted_masks(selection,tables,(reference,tolerance),counts,coarse)
        if admitted:
            fine.append((selection,admitted))
    return coarse,fine


def physical_frontier(menu, lists, limits, rate, spec):
    # The all-resident view removes bank rereads and input waits after
    # the common gate. It lower-bounds the time for the matching plans
    # under reduced raw residency and identical charged fine observation.
    def finish(selection,mask):
        return schedule(menu,selection,mask,FULL,4,limits,rate,spec)[0]

    coarse,fine = lists
    best_coarse = min((finish(seq,0),0,seq) for seq in coarse)
    best = best_coarse
    for seq,masks in fine:
        if masks == (0,) or finish(seq,0) >= best[0]:
            continue
        for mask in masks:
            best = min(best,(finish(seq,mask),mask,seq))
    return dict(coarse=best_coarse,selective=best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    previous = archive_json(checked(spec,"selection_evidence"),"summary.json.gz")
    assert previous["protocol_sha256"] == sha256(checked(spec,"selection_protocol").read_bytes()).hexdigest()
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
        limits = parent["input_slots"],parent["result_budget_bytes"],spec["layout"]
        controls = [tuple(i for i,plan in enumerate(row) if plan["prefix"]==0) for row in menu]
        wide = [min((timings(menu,sequence,limits,rate),sequence) for sequence in product(*controls))
                for rate in vector["rates"]]
        settings = {}
        for reading,signs in spec["readouts"].items():
            ref,_ = readout_reference(hulls,[x["reference"] for x in exact],signs)
            tolerance = vector["scales"][reading]["exact"]//spec["denominator"]
            choices = readout_options(menu,options,ref,tolerance,signs)
            settings[reading] = []
            for rate,old,control in zip(vector["rates"],prior["settings"][reading],wide,strict=True):
                best = physical_frontier(menu,choices,limits,rate,spec)
                replays = {}
                for name,(capacity,retention) in LAYOUTS.items():
                    replays[name] = {label:schedule(menu,old[label][3],old[label][2],
                                                    retention,capacity,limits,rate,spec)
                                     for label in POLICIES}
                settings[reading].append(dict(wide=control,frontier=best,physical=replays))
        results.append(dict(keys=cohort["keys"],family=cohort["family"],settings=settings))
    args.output.mkdir(exist_ok=False,parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(),cohorts=results)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report,separators=(",",":")).encode()+b"\n",mtime=0))
    print("Computed priced preview schedules for",len(results),"cohorts",flush=True)


if __name__ == "__main__":
    main()
