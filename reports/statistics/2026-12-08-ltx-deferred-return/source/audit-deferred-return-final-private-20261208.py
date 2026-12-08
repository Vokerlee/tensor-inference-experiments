"""Audit all aggregate programs, explicit packet tags and sampled FIFO traces."""

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import runpy

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from deferred_return_metadata_private_20261208 import program, simulate


def trace_audit(inputs, output, capacity, offered, updates, header_bytes, control_bytes):
    fifo, pending, cursor, progress = [], [], 0, 0
    received = []
    for tick, record in enumerate(output["trace"]):
        sent = []
        if fifo:
            progress = max(0, (header_bytes if progress == 0 else progress) - control_bytes)
            if progress == 0:
                sent = [fifo.pop(0)]
        assert record["tick"] == tick and record["header_remaining"] == progress
        assert sent == record["sent"]
        received.extend(sent)
        for index in record["accepted"]:
            assert index == cursor
            pending.extend(inputs[index][2])
            cursor += 1
        assert len(record["accepted"]) <= offered
        active = [inputs[index][0] for index in record["accepted"] if inputs[index][1]]
        assert len(active) == len(set(active)) <= updates
        for item in record["enqueued"]:
            assert pending and item == pending.pop(0)
            fifo.append(item)
            assert len(fifo) <= capacity
        assert len(fifo) == record["queued"] and len(pending) == record["pending"]
    assert cursor == len(inputs) and not fifo and not pending
    assert received == [item for _, _, packets in inputs for item in packets]


def main():
    root, ops = Path.cwd(), Path(__file__).resolve().parent
    output = root / "results/ltx-deferred-return-final-audit-private-20261208"
    output.mkdir(exist_ok=False)
    paths = [root / "results" / name / "report.json" for name in (
        "ltx-deferred-prefix-controls-private-20261208", "ltx-deferred-return-queue-private-20261208", "ltx-deferred-return-metadata-v3-private-20261208")]
    numerical, old, tagged = [json.loads(path.read_text()) for path in paths]
    assert all(report["status"] == "complete" for report in (numerical, old, tagged))
    for key, counts in old["totals"].items():
        assert all(tagged["totals"][key + "/control8"][name] == value for name,value in counts.items())
    programs = {}
    for row in numerical["calls"]:
        if row["cohort"] != 1 or row["shift_limit"] not in (4,8,None):
            continue
        rows, groups, columns = row["shape"]
        options = [("fp32-compact" if row["shift_limit"] is None else f"integer-shift{row['shift_limit']}",
                    "fp32-compact" if row["shift_limit"] is None else "integer", row["prefix_lengths"])]
        if row["shift_limit"] == 8:
            options += [("raw","raw",[[0]*(columns//128) for _ in range(rows)]),
                        ("fp32-full","fp32-full",[[groups]*(columns//128) for _ in range(rows)])]
        for label,mode,lengths in options:
            inputs = program(lengths,groups,mode)
            packets = [packet for _,_,outputs in inputs for packet in outputs]
            covered = {}
            for panel,row_id,first,stop in packets:
                assert first == covered.get((panel,row_id),0) and first < stop <= groups
                covered[panel,row_id] = stop
            assert len(covered) == rows*(columns//128) and all(stop == groups for stop in covered.values())
            identity = hashlib.sha256()
            for packet in packets:
                identity.update(json.dumps(packet,separators=(",",":")).encode()+b"\n")
            programs[row["call"],row["rounding"],label] = (len(inputs),len(packets),sum(item[1] for item in inputs),identity.hexdigest())
    checked = 0
    for report in (old,tagged):
        aggregate = {}
        for row in report["cases"]:
            received,returned,updated,sha = programs[row["call"],row["rounding"],row["label"]]
            result = row["result"]
            assert (result["received"],result["returns"],result["update_events"],result["output_order_sha256"]) == (received,returned,updated,sha)
            assert result["maximum_fifo"] <= row["fifo"] and result["maximum_pending"] <= 2
            assert result["opportunities"] >= max(returned,(received+row["offered"]-1)//row["offered"],(updated+row["updates"]-1)//row["updates"])
            if "control_bytes" in row:
                header = 0 if row["label"] in ("raw","fp32-full") else 8
                assert result["header_bytes_per_packet"] == header
                assert result["opportunities"] >= returned * max(1,(header+row["control_bytes"]-1)//row["control_bytes"])
            assert row["reserved_bytes"] == sum(row["inventory"].values())
            key = f"{row['label']}/offered{row['offered']}/updates{row['updates']}/fifo{row['fifo']}"
            if "control_bytes" in row:
                key += f"/control{row['control_bytes']}"
            names = tuple(report["totals"][key])
            aggregate.setdefault(key,Counter()).update({name:result[name] for name in names})
            checked += 1
        assert {key:dict(value) for key,value in aggregate.items()} == report["totals"]
    traces = 0
    mutation_source = None
    for lengths,groups,mode in (([[2],[4]],4,"integer"),([[2],[4]],4,"fp32-compact"),([[4],[4]],4,"fp32-full"),([[0],[0]],4,"raw")):
        inputs = program(lengths,groups,mode)
        for capacity in (1,2,4):
            for offered in (1,5):
                for updates in (1,2):
                    for control in (1,8):
                        header = 8 if mode in ("integer","fp32-compact") else 0
                        result = simulate(inputs,capacity=capacity,offered=offered,updates=updates,header_bytes=header,control_bytes=control,trace=True)
                        trace_audit(inputs,result,capacity,offered,updates,header,control)
                        traces += 1
                        if mode == "integer" and capacity==1 and offered==5 and updates==2 and control==1:
                            mutation_source = inputs,result
    inputs,result = mutation_source
    rejected = 0
    for field in ("sent","accepted","queued","header_remaining"):
        bad = copy.deepcopy(result)
        if field in ("sent","accepted"):
            record = next(row for row in bad["trace"] if row[field])
            record[field] = []
        else:
            bad["trace"][0][field] += 1
        try:
            trace_audit(inputs,bad,1,5,2,8,1)
        except AssertionError:
            rejected += 1
        else:
            raise AssertionError("mutated trace accepted")
    selected = {key: value for key,value in tagged["totals"].items() if "/offered5/updates4/fifo4/" in key}
    report = dict(status="complete", **source_provenance(root,["array_evidence_audit.py"]),
                  prototype_sha256=digest(Path(__file__)), parents=[dict(path=str(path.relative_to(root)),sha256=digest(path)) for path in paths],
                  checks=dict(real_programs=len(programs),real_profile_cases=checked,exact_tagged_traces=traces,
                              rejected_trace_mutations=rejected,old_zero_extra_latency_aggregates=len(old["totals"])),
                  representative_totals=selected)
    save_report(output / "report.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
