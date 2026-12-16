"""Audit preview buffer ownership and the all-resident timing envelope."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_observed_scale_service import archive_json, checked, numeric_service
from audit_conv_release_overhead_budgets import EMPTY, graph_tile
from audit_conv_selective_refinement import leaf_options, numeric_masks, tables
from audit_conv_vector_join import join_reference
from conv_preview_service import LAYOUTS, POLICIES, PROTOCOL
from conv_relu_information import input_records


def preview_capture(slots, retention, read):
    reservations = {}
    free = set(range(slots))
    bank = 0
    for tile in range(4):
        slot = min(free)
        bank += read
        if retention & (1<<tile):
            reservations[tile] = slot
            free.remove(slot)
    assert len(set(reservations.values())) == len(reservations)
    return bank,reservations


def walk(menu, sequence, observe, layout, limits, rate, spec):
    slots,retain = layout
    cap,_ = limits
    read = spec["preview_read_slots"]
    bank,stored = preview_capture(slots,retain,read)
    gate = bank
    state = EMPTY
    release = [0]*slots
    input_use = []
    timeline = []
    for tile,index in enumerate(sequence):
        if tile in stored:
            slot = stored.pop(tile)
            raw = gate
        else:
            free = {slot for slot in range(slots) if slot not in stored.values()}
            slot = min(free,key=lambda k:(release[k],k))
            begin = max(gate,bank,release[slot])
            bank = begin+read
            raw = bank
            input_use.append((begin,slot,tile))
        mode,cuts,jobs,targets = menu[tile][index]["plan"]
        delay = spec["charge_slots"] if observe & (1<<tile) else 0
        ready = raw+delay
        virtual = (ready-16,*state[1:7],(),*state[8:])
        candidate = dict(duration=cuts,jobs=[[at] for at in jobs],targets=targets)
        state = graph_tile(virtual,mode,candidate,True,cap,slots,rate,0,0)
        assert state[0] == ready
        release[slot] = state[4]
        timeline.append((raw,ready,release[slot],state[6]))
    assert len(input_use) == 4-retain.bit_count() and not stored
    return state[6],tuple(timeline)


def exhaustive(menu, masks, limits, rate, spec, work):
    checked = {}

    def time(seq,mask):
        key = seq,mask
        if key not in checked:
            checked[key] = walk(menu,seq,mask,LAYOUTS["resident"],limits,rate,spec)[0]
        return checked[key]

    coarse = min((time(seq,0),0,seq) for seq,(admitted,_) in masks.items() if admitted & 1)
    best = coarse
    for seq,(admitted,_) in masks.items():
        if not admitted or admitted & 1 or time(seq,0) >= best[0]:
            continue
        for observe in range(1,16):
            if admitted >> observe & 1:
                best = min(best,(time(seq,observe),observe,seq))
    work["resident_timing_checks"] += len(checked)
    return dict(coarse=coarse,selective=best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory/"summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    prior = archive_json(checked(spec,"selection_evidence"),"summary.json.gz")
    assert prior["protocol_sha256"] == sha256(checked(spec,"selection_protocol").read_bytes()).hexdigest()
    work = Counter()
    totals = {}
    witnesses = {}
    for trial,((data,_),old) in zip(report["cohorts"],zip(input_records(spec),prior["cohorts"],strict=True),strict=True):
        parent,numeric,cohort,vector,traces,captures,exact = data
        assert trial["keys"] == cohort["keys"] == old["keys"] and trial["family"] == cohort["family"] == old["family"]
        family = cohort["family"]
        menu = cohort["menu"]
        limits = parent["result_budget_bytes"],parent["input_slots"]
        hulls,options = zip(*(leaf_options(a,b,c,d,family,numeric,spec)
                             for a,b,c,d in zip(menu,captures,exact,traces,strict=True)),strict=True)
        allowed = [tuple(i for i,plan in enumerate(row) if plan["prefix"]==0) for row in menu]
        for name,signs in spec["readouts"].items():
            _,refs = join_reference([x["reference"] for x in exact],hulls,signs)
            tolerance = vector["scales"][name]["exact"]//spec["denominator"]
            matrices = [tables(options[i],options[i+1],signs[i:i+2]) for i in (0,2)]
            masks = numeric_masks(menu,matrices,refs,tolerance)
            work["choice_sequences"] += len(masks)
            assert sum(bool(a&1) for a,b in masks.values()) == old["counts"][name]["coarse"]
            stat = totals.setdefault(name,Counter())
            for current,record,rate in zip(trial["settings"][name],old["settings"][name],vector["rates"],strict=True):
                wide = min((numeric_service(s,menu,limits,rate,0,0),s) for s in product(*allowed))
                assert json.dumps(wide) == json.dumps(current["wide"])
                best = exhaustive(menu,masks,limits,rate,spec,work)
                assert json.dumps(best,sort_keys=True) == json.dumps(current["frontier"],sort_keys=True)
                denom = wide[0]
                stat["cases"] += 1
                stat["free_preview_guarded_beats_wide"] += record["guarded"][0] < denom
                for endpoint,answer in best.items():
                    stat[f"resident_optimal_{endpoint}_beats_wide"] += answer[0] < denom
                    stat[f"resident_optimal_{endpoint}_matches_wide"] += answer[0] == denom
                stat["resident_selective_over_coarse"] += best["selective"][0] < best["coarse"][0]
                for label in POLICIES:
                    _,_,observed,sequence = record[label]
                    assert masks[tuple(sequence)][0] >> observed & 1
                    timings = {}
                    for layout,resource in LAYOUTS.items():
                        expected = walk(menu,sequence,observed,resource,limits,rate,spec)
                        assert json.dumps(expected) == json.dumps(current["physical"][layout][label])
                        timings[layout] = expected[0]
                        work["frozen_timing_checks"] += 1
                        if label == "guarded":
                            stat[f"{layout}_guarded_beats_wide"] += expected[0] < denom
                            key = f"{layout}_guarded"
                            prior_gap = witnesses.get(name+"/"+key,{"gain":0})["gain"]
                            if denom-expected[0] > prior_gap:
                                witnesses[name+"/"+key] = dict(gain=denom-expected[0],wide=denom,
                                    timings=timings|{layout:expected[0]},record=current,
                                    keys=cohort["keys"],family=family,rate=rate)
                    assert timings["resident"] <= min(timings.values())
                for layout in LAYOUTS:
                    row = current["physical"][layout]
                    stat[f"{layout}_guarded_beats_coarse"] += row["guarded"][0] < row["baseline"][0]
                    stat[f"{layout}_guarded_loses_to_coarse"] += row["guarded"][0] > row["baseline"][0]
        work["cohorts"] += 1
    summary = dict(counts=dict(work),totals=totals,witnesses=witnesses)
    (args.directory/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({key:summary[key] for key in ("counts","totals")}),flush=True)


if __name__ == "__main__":
    main()
