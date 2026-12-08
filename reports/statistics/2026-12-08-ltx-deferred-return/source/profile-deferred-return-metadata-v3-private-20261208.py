"""Finite FIFO sensitivity for actual saved prefix decisions and strong controls."""

from collections import Counter
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from deferred_return_metadata_private_20261208 import program, simulate


def main():
    root, ops = Path.cwd(), Path(__file__).resolve().parent
    source = root / "results/ltx-deferred-prefix-controls-private-20261208/report.json"
    parent = json.loads(source.read_text())
    assert parent["status"] == "complete"
    output = root / "results/ltx-deferred-return-metadata-v3-private-20261208"
    output.mkdir(exist_ok=False)
    report = dict(status="running", **source_provenance(root, ["array_evidence_audit.py"]),
                  prototype_sha256=digest(Path(__file__)), queue_helper_sha256=digest(ops / "deferred_return_metadata_private_20261208.py"),
                  parent_sha256=digest(source), cases=[], scope=[
                      "Actual four-row saved contexts, one N128 panel resident at a time; panel->Kgroup->row order. No new tensor products/model/capture.",
                      "Abstract offered raw rates1/5/10, complete update capacities1/4 and return FIFO1/4. One output packet per opportunity; no same-physical-row updates within a tick. Perfect producer backpressure and immutable full-payload queue copies are declared assumptions.",
                      "Integer first-failure flush may emit two packets; one pending raw input is held until both are queued. FP32+compact emits an updated prefix, including its failing addition. All packets preserve per-context K coverage.",
                      "One update opportunity includes the complete policy-specific update logic. Equal capacity is not proof of equal hardware area, achievable clock, pipeline latency or energy. No source/weight service, array fill/drain or physical-bank realization inferred.",
                      "Variable prefix/direct packets carry an explicit8-byte header on a declared independent1/8-byte-per-opportunity control link. Fixed raw/full-FP32 streams use implicit order and no added header. The last header cycle can also transfer the payload; no inter-packet header overlap. These are service assumptions, not an ISA specification.",
                      "State-byte inventory is a declared capacity model. INT24 packing/unpacking/bank layout, all normalization/guard stages, source/control transport and hardware implementation remain additional obligations.",
                  ])
    save_report(output / "report.json", report)
    totals = {}
    for row in parent["calls"]:
        if row["cohort"] != 1 or row["shift_limit"] not in (4, 8, None):
            continue
        rows, groups, columns = row["shape"]
        options = [("fp32-compact" if row["shift_limit"] is None else f"integer-shift{row['shift_limit']}",
                    "fp32-compact" if row["shift_limit"] is None else "integer", row["prefix_lengths"])]
        if row["shift_limit"] == 8:
            options += [("raw", "raw", [[0] * (columns // 128) for _ in range(rows)]),
                        ("fp32-full", "fp32-full", [[groups] * (columns // 128) for _ in range(rows)])]
        for label, mode, lengths in options:
            inputs = program(lengths, groups, mode)
            expected_returns = sum(len(item[2]) for item in inputs)
            if label == "raw":
                assert expected_returns == row["counts"]["raw_vectors"]
            elif label == "fp32-full":
                assert expected_returns == row["counts"]["contexts"]
            else:
                assert expected_returns == row["counts"]["candidate_returns"]
            for offered in (1, 5, 10):
                for updates in (1, 4):
                    for capacity in (1, 4):
                        for control in (1, 8):
                            header = 0 if label in ("raw", "fp32-full") else 8
                            result = simulate(inputs, offered=offered, updates=updates, capacity=capacity, header_bytes=header, control_bytes=control)
                            assert result["returns"] == expected_returns
                            assert result["opportunities"] >= expected_returns
                            state = 0 if label == "raw" else rows * 128 * (4 if label == "fp32-full" else 3)
                            state_control = 0 if label == "raw" else ((8 * rows + 63) // 64) * 64
                            inventory = dict(state_payload_bytes=state, aligned_state_control_bytes=state_control,
                                             fifo_payload_bytes=capacity*512, fifo_descriptor_reservation_bytes=capacity*16,
                                             producer_capture_register_bytes=offered*512,
                                             update_register_reservation_bytes=0 if label == "raw" else updates*1024)
                            record = dict(call=row["call"], rounding=row["rounding"], label=label,
                                          offered=offered, updates=updates, fifo=capacity, control_bytes=control, result=result,
                                          inventory=inventory, reserved_bytes=sum(inventory.values()))
                            report["cases"].append(record)
                            key = f"{label}/offered{offered}/updates{updates}/fifo{capacity}/control{control}"
                            totals.setdefault(key, Counter()).update({name: result[name] for name in (
                                "opportunities", "received", "returns", "update_events", "output_backpressure_ticks", "row_hazard_ticks", "update_capacity_ticks", "header_wait_opportunities")})
        print("RETURN_QUEUE", row["call"], row["rounding"], row["shift_limit"], flush=True)
    report.update(status="complete", totals={key:dict(value) for key,value in totals.items()})
    save_report(output / "report.json", report)
    print("TOTAL", report["totals"], flush=True)


if __name__ == "__main__":
    main()
