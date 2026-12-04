"""Independently recount fine staging, panel-weighted traffic and saved schedules.

Uses the separate packet auditor and persisted schedule checker, not the source
obligation producer. This audits a declared memory-edge contract, not bank
mapping, actual pipeline timing, population accuracy or total device energy.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from audit_spatial_source_packets import independent_cost
from experiment_evidence import save_report, source_provenance
from spatial_inverse_schedule import Contract
from spatial_inverse_schedule_audit import audit


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    path = path.resolve()
    path.relative_to(ROOT)
    document = json.loads(path.read_text())
    assert document["status"] == "complete" and not document["experiments"]["dirty"]
    return document


def direct_bytes(h, w, k, bits):
    total = 0
    for start in range(0, k, 256):
        length = min(256, k - start)
        strip = h * w * (2 + (length * bits + 7) // 8)
        total += (strip + 63) // 64 * 64
    return total


def check_case(row, parent):
    assert row["row_penalty_bytes"] == parent["settings"]["row_penalty_bytes"]
    case = next(c for c in parent["cases"] if c["case"] == row["case"])
    assert row["inputs"] == case["inputs_complete"]
    assert row["inherited_metrics"] == case["metrics"]
    assert len(row["calls"]) == len(case["calls"])
    array_path = ROOT / case["arrays"]
    array_path.resolve().relative_to(ROOT)
    assert digest(array_path) == case["arrays_sha256"]
    sums = dict.fromkeys(
        (
            "fine_stage_writes_bytes",
            "fine_stage_reads_bytes",
            "fine_stage_traffic_bytes",
            "bitstream_write_bytes",
            "bitstream_cached_reads_bytes",
            "bitstream_cached_traffic_bytes",
        ),
        0,
    )
    controls = {
        str(b): dict(
            encoded_write_bytes=0, encoded_read_bytes=0, encoded_edge_saving_bytes=0
        )
        for b in (5, 6)
    }
    with np.load(array_path, allow_pickle=False) as arrays:
        for saved, call in zip(row["calls"], case["calls"], strict=True):
            assert (saved["layer"], saved["input_index"], saved["shape"]) == (
                call["layer"],
                call["input_index"],
                call["shape"],
            )
            h, w, k, n = call["shape"]
            widths = arrays[call["trace_prefix"] + "-widths"]
            count, panels = (h // 4) * (w // 4) * 16, (n + 127) // 128
            retained = int(np.count_nonzero(widths))
            cost = independent_cost(call, widths, 4)
            writes, reads = count * k, retained * k
            metadata = cost["mode_header_bytes"] + cost["directory_bytes"]
            argument_reads = metadata + panels * (
                cost["coefficient_strip_bytes"] + cost["edge_stream_bytes"]
            )
            expected = dict(
                fine_stage_writes_bytes=writes,
                fine_stage_reads_bytes=reads,
                fine_stage_traffic_bytes=writes + reads,
                bitstream_write_bytes=cost["packed_source_bytes"],
                bitstream_cached_reads_bytes=argument_reads,
                bitstream_cached_traffic_bytes=cost["packed_source_bytes"]
                + argument_reads,
            )
            assert saved["N_panels"] == panels
            for key, value in expected.items():
                assert saved[key] == value, key
                sums[key] += value
            for bits in (5, 6):
                b = str(bits)
                dense = direct_bytes(h, w, k, bits)
                alternative = dict(
                    encoded_write_bytes=dense,
                    encoded_read_bytes=dense * panels,
                    encoded_edge_saving_bytes=dense * (1 + panels)
                    - expected["bitstream_cached_traffic_bytes"],
                )
                for key, value in alternative.items():
                    assert saved["fixed_controls"][b][key] == value
                    controls[b][key] += value
    for key, value in sums.items():
        assert row["totals"][key] == value
    for b, control in controls.items():
        for key, value in control.items():
            assert row["fixed_controls"][b][key] == value
        saving = control["encoded_edge_saving_bytes"]
        ratio = saving / sums["fine_stage_traffic_bytes"] if saving > 0 else None
        assert (
            row["fixed_controls"][b]["fine_to_argument_byte_energy_break_even"] == ratio
        )
    return len(case["calls"])


def check(ledger_path, receiver_paths, packet_audits):
    ledger = load(ledger_path)
    parents = {row["sha256"]: load(ROOT / row["report"]) for row in ledger["parents"]}
    for row in ledger["parents"]:
        assert digest(ROOT / row["report"]) == row["sha256"]
    receivers, proofs = {}, {}
    checked_witnesses = checked_packets = checked_operations = 0
    for path in receiver_paths:
        receiver = load(path)
        identity = receiver["parent_report_sha256"]
        assert identity in parents and identity not in receivers
        assert receiver["settings"]["source_energy_allocator"] == "joint"
        assert (
            receiver["settings"]["source_row_penalty_bytes"]
            == parents[identity]["settings"]["row_penalty_bytes"]
        )
        witness_path = ROOT / receiver["witness_file"]
        assert digest(witness_path) == receiver["witness_sha256"]
        for witness in json.loads(witness_path.read_text())["witnesses"]:
            checked = audit(
                witness["schedule"],
                Contract(**witness["contract"]),
                inverse=True,
                fold_normalization=True,
            )
            checked_witnesses += 1
            checked_packets += checked["checked_packets"]
            checked_operations += checked["checked_operations"]
        receivers[identity] = receiver
    for path in packet_audits:
        proof = load(path)
        packet = load(ROOT / proof["parent_report"])
        assert digest(ROOT / proof["parent_report"]) == proof["parent_report_sha256"]
        identity = packet["saved_mode_costs"]["parent_report_sha256"]
        assert identity in parents and identity not in proofs
        proofs[identity] = proof
    assert set(receivers) == set(proofs) == set(parents)
    calls, rows = 0, []
    for row in ledger["cases"]:
        identity = ledger["parents"][row["parent"]]["sha256"]
        parent = parents[identity]
        calls += check_case(row, parent)
        wire = next(c for c in proofs[identity]["cases"] if c["case"] == row["case"])
        assert (
            wire["totals"]["packed_source_bytes"]
            == row["totals"]["bitstream_write_bytes"]
        )
        receiver = receivers[identity]
        work = next(c for c in receiver["all_input_work"] if c["case"] == row["case"])
        assert work["inherited_metrics"] == row["inherited_metrics"]
        schedules = {}
        for schedule in receiver["selected_input_schedules"]:
            if schedule["case"] != row["case"]:
                continue
            lanes = str(schedule["contract"]["inverse_lanes"])
            entry = schedules.setdefault(lanes, dict(candidate=0, dense=0))
            for name, key in (
                ("candidate", "schedule_ticks"),
                ("dense", "dense_pipeline_ticks"),
            ):
                entry[name] += schedule[key] * schedule["N_panels"]
        rows.append(
            dict(
                case=row["case"],
                row_penalty_bytes=row["row_penalty_bytes"],
                inherited_metrics=row["inherited_metrics"],
                source_totals=row["totals"],
                fixed_controls=row["fixed_controls"],
                all_input_receiver_work=work["totals"],
                selected_input_schedules=schedules,
                packet_workspace_peak_bytes=row["packet_workspace_peak_bytes"],
            )
        )
    return dict(
        checked_calls=calls,
        checked_persisted_witnesses=checked_witnesses,
        checked_persisted_packets=checked_packets,
        checked_persisted_inverse_operations=checked_operations,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-ledger", type=Path, required=True)
    parser.add_argument("--receiver", type=Path, nargs="+", required=True)
    parser.add_argument("--packet-audit", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_spatial_source_packets.py",
            "spatial_joint_audit.py",
            "spatial_inverse_schedule_audit.py",
            "spatial_inverse_program.py",
            "spatial_inverse_schedule.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    result = check(args.source_ledger, args.receiver, args.packet_audit)
    paths = [args.source_ledger, *args.receiver, *args.packet_audit]
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            **result,
            parents=[
                dict(report=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
                for p in paths
            ],
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Recount declared fine-code staging and panel-weighted encoded traffic, not a physical bank/port/liveness proof",
                "Only four persisted receiver witnesses are rechecked here; the parent drivers checked all in-memory schedules before retaining compact summaries",
                "Other source/Haar/observer/cache/control/inverse costs remain additional; two-edge byte-energy ratios are not total energy",
                "No independent hidden activation reconstruction, new inference or target timing/energy",
            ]
        ),
    )
    print(
        result["checked_calls"],
        "call ledgers and",
        result["checked_persisted_witnesses"],
        "persisted witnesses checked",
        flush=True,
    )


if __name__ == "__main__":
    main()
