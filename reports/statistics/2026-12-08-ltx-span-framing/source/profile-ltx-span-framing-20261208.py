"""Compact static shape tags on unchanged saved LTX return programs."""

from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import sys

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from span_tag_private_20261208 import Shape, decode, encode


def read_payload(root, name):
    path = root / "reports/statistics/2026-12-08-ltx-deferred-return/results" / name / "report.json.gz"
    raw = gzip.decompress(path.read_bytes())
    document = json.loads(raw)
    assert document["status"] == "complete"
    return document, dict(path=str(path.relative_to(root)), archive_sha256=digest(path),
                          payload_sha256=hashlib.sha256(raw).hexdigest())


def main():
    root, ops = Path.cwd(), Path(__file__).resolve().parent
    previous_source = root / "reports/statistics/2026-12-08-ltx-deferred-return/source"
    sys.path.insert(0, str(previous_source))
    from deferred_return_metadata_private_20261208 import program, simulate

    numerical, numerical_id = read_payload(root, "ltx-deferred-prefix-controls-private-20261208")
    previous, previous_id = read_payload(root, "ltx-deferred-return-metadata-v3-private-20261208")
    old_cases = {(row["call"], row["rounding"], row["label"], row["offered"], row["updates"], row["fifo"], row["control_bytes"]): row for row in previous["cases"]}
    output = root / "results/ltx-span-framing-private-20261208"
    output.mkdir(exist_ok=False)
    report = dict(status="running", **source_provenance(root,["array_evidence_audit.py"]),
                  prototype_sha256=digest(Path(__file__)), tag_source_sha256=digest(ops/"span_tag_private_20261208.py"),
                  parents=[numerical_id,previous_id], reused_sources=[dict(path=str(path.relative_to(root)),sha256=digest(path)) for path in (
                      previous_source/"deferred_return_metadata_private_20261208.py",previous_source/"audit-deferred-return-final-private-20261208.py")],
                  programs=[],cases=[],scope=[
                      "One drained command epoch, statically known rows/N128 panels/Kgroups. Prefix/endminus1 and direct/group tags have bounded shape-derived fields and zero padding. Interleaved commands require an additional epoch contract.",
                      "Initial one-group direct partial canonicalizes to a prefix under the existing positive-zero FP32 start. Later independent prefixes are prohibited by per-context coverage validation. Packet values and original numeric decisions remain unchanged.",
                      "Reuse the published model and numeric payloads directly from gzip, without restoring raw replicas or recomputing tensors. Compact tags change only the header service argument. Existing8-byte sensitivity remains untouched.",
                      "Abstract opportunities, equal whole-update capacity, ideal input backpressure and queue storage retain the previous assumptions. No physical clock, energy, bank implementation, source bandwidth or end-task claim."])
    save_report(output/"report.json",report)
    totals, roundtrips = {}, 0
    for row in numerical["calls"]:
        if row["cohort"] != 1 or row["shift_limit"] not in (4,8,None):
            continue
        rows,groups,columns = row["shape"]
        shape = Shape(rows,columns//128,groups)
        choices = [("fp32-compact" if row["shift_limit"] is None else f"integer-shift{row['shift_limit']}",
                    "fp32-compact" if row["shift_limit"] is None else "integer",row["prefix_lengths"])]
        if row["shift_limit"] == 8:
            choices += [("raw","raw",[[0]*shape.panels for _ in range(rows)]),
                        ("fp32-full","fp32-full",[[groups]*shape.panels for _ in range(rows)])]
        for label,mode,lengths in choices:
            inputs = program(lengths,groups,mode)
            expected, frames, stream_hash, covered = 0, 0, hashlib.sha256(), {}
            for _,_,packets in inputs:
                for packet in packets:
                    expected += 1
                    payload = encode(shape,packet)
                    restored = decode(shape,payload)
                    assert restored == packet
                    panel,current,first,stop = restored
                    assert first == covered.get((panel,current),0)
                    covered[panel,current] = stop
                    if label not in ("raw","fp32-full"):
                        stream_hash.update(payload)
                        frames += len(payload)
                        roundtrips += 1
            assert len(covered) == shape.rows*shape.panels and all(value==groups for value in covered.values())
            report["programs"].append(dict(call=row["call"],rounding=row["rounding"],label=label,
                shape=asdict(shape),field_widths=shape.widths,used_bits=shape.bits,tag_bytes=shape.bytes,
                returns=expected,header_bytes=frames,header_sha256=stream_hash.hexdigest()))
            header = 0 if label in ("raw","fp32-full") else shape.bytes
            for offered in (1,5,10):
                for updates in (1,4):
                    for capacity in (1,4):
                        for control in (1,8):
                            result = simulate(inputs,offered=offered,updates=updates,capacity=capacity,header_bytes=header,control_bytes=control)
                            old = old_cases[row["call"],row["rounding"],label,offered,updates,capacity,control]
                            assert result["returns"] == expected and result["output_order_sha256"] == old["result"]["output_order_sha256"]
                            if control == 8:
                                assert all(result[field]==old["result"][field] for field in old["result"] if field!="header_bytes_per_packet")
                            item = dict(call=row["call"],rounding=row["rounding"],label=label,offered=offered,
                                        updates=updates,fifo=capacity,control_bytes=control,result=result,
                                        old_opportunities=old["result"]["opportunities"],inventory=old["inventory"],reserved_bytes=old["reserved_bytes"])
                            report["cases"].append(item)
                            key = f"{label}/offered{offered}/updates{updates}/fifo{capacity}/control{control}"
                            totals.setdefault(key,Counter()).update({name:result[name] for name in previous["totals"][key]})
        print("COMPACT_SPAN",row["call"],row["rounding"],row["shift_limit"],flush=True)
    report.update(status="complete",tagged_packet_roundtrips=roundtrips,totals={key:dict(value) for key,value in totals.items()})
    save_report(output/"report.json",report)
    print("REPRESENTATIVE",{key:value for key,value in report["totals"].items() if "/offered5/updates4/fifo4/" in key},flush=True)


if __name__ == "__main__":
    main()
