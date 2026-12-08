"""Complete current-header finite update/inverse replay for packed components.

No network is rerun. Unit-latency service slots are declared witnesses, not
chip cycles or joules. Reused identical programs are charged on every dispatch.
"""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

from array_evidence_audit import digest
from audit_coherent46_headers import audit as audit_headers
from audit_packed_component_service import audit as audit_trace
from coherent_update_service import Contract as UpdateContract, simulate as update
from column_inverse_service import Contract as InverseContract
from column_inverse_service import program as inverse_program, simulate as inverse
from complex_winograd import ORBITS
from experiment_evidence import save_report, source_provenance
from joint_column_storage import JointColumnContract
from ordered_column_inverse import COLUMNS, column_orbits
from packed_complex_storage import Modes, footprint
from profile_coherent_service import program
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ("coherent46-minus-fp16", "coherent46-components-fp16")
CONTRACTS = {
    "shared-conversion": (
        UpdateContract(arithmetic_vectors=4, conversion_vectors=None, queue_packets=32),
        InverseContract(
            engines=4,
            arithmetic=4,
            conversion=None,
            register_reads=4,
            register_writes=4,
        ),
    ),
    "separate-conversion": (
        UpdateContract(arithmetic_vectors=4, conversion_vectors=2, queue_packets=32),
        InverseContract(
            engines=4, arithmetic=4, conversion=2, register_reads=4, register_writes=4
        ),
    ),
}


class Programs:
    """Store compact verified programs, releasing full traces after each audit."""

    def __init__(self):
        self.updates, self.inverses = [], []
        self._updates, self._inverses = {}, {}

    def update(self, groups, outputs, layout, sign, contract):
        key = groups, outputs, layout, sign, contract
        if key not in self._updates:
            result = update(
                groups,
                outputs,
                "fp16",
                contract,
                trace=True,
                product_layout=layout,
                karatsuba_sign=sign,
            )
            checked = audit_trace(
                groups,
                outputs,
                "fp16",
                asdict(contract),
                result,
                product_layout=layout,
                karatsuba_sign=sign,
            )
            trace = result.pop("trace")
            identity = hashlib.sha256(
                json.dumps(trace, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            self._updates[key] = len(self.updates)
            self.updates.append(
                dict(
                    groups=groups,
                    outputs=outputs,
                    product_layout=layout,
                    karatsuba_sign=sign,
                    contract=asdict(contract),
                    schedule=result,
                    independent_trace_audit=checked,
                    trace_sha256=identity,
                )
            )
        return self._updates[key]

    def inverse(self, rows, column, contract):
        key = rows, column, contract
        if key not in self._inverses:
            self._inverses[key] = len(self.inverses)
            result = inverse(inverse_program(column, "fp16"), rows, contract)
            self.inverses.append(
                dict(
                    rows=rows, column=column, contract=asdict(contract), schedule=result
                )
            )
        return self._inverses[key]


def inventory(record, call, layout):
    channels, outputs = call["input_shape"][1], call["output_shape"][1]
    regions = len(record["locations_yx"])
    contract = JointColumnContract()
    if layout == "karatsuba":
        use = contract.footprint(channels, outputs, regions)
    else:
        selected = frozenset(
            (group["channel_start"], *orbit["coordinate"])
            for group in record["groups"]
            for orbit in group["orbits"]
            if orbit["product_layout"] == "packed-components"
        )
        use = footprint(
            Modes(channels, selected),
            outputs,
            regions,
            contract,
            direct_components=True,
        )
    if (
        use["argument_peak_bytes"] > contract.memory.argument_bytes
        or use["result_peak_bytes"] > contract.memory.result_bytes
    ):
        raise ValueError("recorded fixed cohort does not fit the complete joint budget")
    return use


def check_reservations(schedule, use):
    result = use["result"]
    for physical, reserved in (
        ("prefix_arena_bytes", "raw_prefix_bytes"),
        ("fifo_raw_bytes", "fixed_return_queue_bytes"),
        ("inflight_state_register_bytes", "inflight_state_register_reservation_bytes"),
        ("descriptor_reservation_bytes", "queue_descriptor_reservation_bytes"),
        ("state_payload_bytes", "coordinate_owned_bytes"),
    ):
        if schedule[physical] > result[reserved]:
            raise ValueError("finite update exceeds a joint storage reservation")
    if schedule.get("packed_mode_descriptor_bytes", 0) > use["argument"].get(
        "packed_mode_descriptor_bytes", 0
    ):
        raise ValueError("packed descriptors exceed the whole-orbit reservation")


def profile(source, labels=DEFAULT_CASES, *, progress=None):
    audited = audit_headers(source)
    with lines(source) as stream:
        campaign = json.load(stream)
    cases = {case["case"]: case for case in campaign["cases"] if case["case"] in labels}
    if len(cases) != len(labels) or len(set(labels)) != len(labels):
        raise ValueError("unique complete cases required")
    for case in cases.values():
        if (
            case.get("coordinate_state_format") != "fp16"
            or case.get("coordinate_inverse_layout") != "ordered-column-rows"
        ):
            raise ValueError("executed FP16 single-row inverse required")
    calls = {
        label: {call["layer"]: call for call in case["calls"]}
        for label, case in cases.items()
    }
    programs = Programs()
    entries, inventories, inventory_ids = [], [], {}
    totals = {label: {name: Counter() for name in CONTRACTS} for label in cases}
    seen_headers = Counter()
    rank = {(i, j): index for index, (i, j, _) in enumerate(ORBITS)}
    with lines(source.parent / campaign["headers"]) as stream:
        for line in stream:
            record = json.loads(line)
            label = record["case"]
            if label not in cases:
                continue
            case, call = cases[label], calls[label][record["layer"]]
            layout = case.get("complex_product_layout", "karatsuba")
            sign = case.get("complex_karatsuba_sign", 1)
            rows = len(record["locations_yx"])
            key = label, record["layer"], rows
            if key not in inventory_ids:
                inventory_ids[key] = len(inventories)
                inventories.append(
                    dict(
                        case=label,
                        layer=record["layer"],
                        rows=rows,
                        inventory=inventory(record, call, layout),
                    )
                )
            use = inventories[inventory_ids[key]]["inventory"]
            seen_headers[label] += 1
            header_sha256 = hashlib.sha256(
                json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            for panel in range(0, call["output_shape"][1], 128):
                groups = program(record, panel)
                outputs = min(128, call["output_shape"][1] - panel)
                entry = dict(
                    case=label,
                    layer=record["layer"],
                    batch_start=record["batch_start"],
                    panel_start=panel,
                    header_record_sha256=header_sha256,
                    inventory=inventory_ids[key],
                    contracts={},
                )
                expected_returns = sum(
                    sum(piece) for group in groups for orbit in group for piece in orbit
                )
                for name, (update_contract, inverse_contract) in CONTRACTS.items():
                    column_runs, count = [], Counter()
                    for column in COLUMNS:
                        indices = [rank[i, j] for i, j, _ in column_orbits(column)]
                        current = tuple(
                            tuple(group[index] for index in indices) for group in groups
                        )
                        update_id = programs.update(
                            current, outputs, layout, sign, update_contract
                        )
                        inverse_id = programs.inverse(rows, column, inverse_contract)
                        received = programs.updates[update_id]["schedule"]
                        transformed = programs.inverses[inverse_id]["schedule"]
                        check_reservations(received, use)
                        column_runs.append(
                            dict(column=column, update=update_id, inverse=inverse_id)
                        )
                        for field in (
                            "array_vectors",
                            "fixed_fp32_return_bytes",
                            "logical_packet_opportunities",
                            "initialization_slots",
                            "coordinate_schedule_slots",
                            "prefix_read_bytes",
                            "prefix_write_bytes",
                            "state_update_read_bytes",
                            "state_update_write_bytes",
                            "update_arithmetic_vector_operations",
                            "update_conversion_vector_operations",
                        ):
                            count[field] += received[field]
                        count["inverse_slots"] += transformed["slots"]
                    if count["array_vectors"] != expected_returns:
                        raise ValueError(
                            "column permutation changed recorded ordinary returns"
                        )
                    count["strict_phase_slots"] = (
                        count["initialization_slots"]
                        + count["coordinate_schedule_slots"]
                        + count["inverse_slots"]
                    )
                    totals[label][name].update(count)
                    entry["contracts"][name] = dict(
                        columns=column_runs, totals=dict(count)
                    )
                entries.append(entry)
            if progress is not None and sum(seen_headers.values()) % 64 == 0:
                progress(
                    dict(
                        headers=sum(seen_headers.values()),
                        unique_update_traces=len(programs.updates),
                    )
                )
    for label, case in cases.items():
        expected = sum(call["work"]["issued_vectors"] for call in case["calls"])
        if any(total["array_vectors"] != expected for total in totals[label].values()):
            raise ValueError("full recorded issue coverage differs")
    return dict(
        current_header_audit=audited,
        settings=dict(
            cases=list(labels),
            format="fp16",
            row_engines=4,
            queue_packets=32,
            initialization="explicit-zero",
            contracts={
                name: dict(update=asdict(u), inverse=asdict(i))
                for name, (u, i) in CONTRACTS.items()
            },
        ),
        coverage=dict(
            headers=dict(seen_headers),
            panel_dispatches=len(entries),
            unique_update_traces=len(programs.updates),
            update_program_instances=len(entries) * len(CONTRACTS) * len(COLUMNS),
        ),
        totals={
            label: {name: dict(value) for name, value in conditions.items()}
            for label, conditions in totals.items()
        },
        inventories=inventories,
        update_programs=programs.updates,
        inverse_programs=programs.inverses,
        dispatches=entries,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = {Path(__file__).name}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path is not None and Path(path).resolve().parent == ROOT / "scripts":
            names.add(Path(path).name)
    provenance = source_provenance(ROOT, sorted(names))
    result = profile(
        args.source,
        args.cases,
        progress=lambda value: print("PACKED_SERVICE_PROGRESS", value, flush=True),
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_report_sha256=digest(args.source),
            **result,
            limitations=[
                "Complete existing fixed-cohort current headers, not a new inference or a retiled R97 forward. Inherited same-word numerical quality remains separate from finite service.",
                "Unit-latency vector-service opportunities, oldest-ready update and finite inverse witnesses; strict column phases, no overlap or optimality claim. Slots are not target clocks or energy.",
                "Declared independent1R1W ports and same-slot tag/state forwarding are assumptions. Common full128-lane queues/registers/control, explicit initialization, zeros, mode descriptors and fallback prefixes are charged. Physical banks, tag circuits, transforms/observer/encoder, source and weight delivery, final bias/retirement and energy are additional.",
                "All instantiated update programs are independently trace-audited. Exact identical programs reuse the verified compact result and are charged again on every dispatch. Complete trace hashes and program inputs are stored; large traces and all tensors are not archived.",
                "Existing inverse stage mapping is reused unchanged with its established numerical checks, not a new independent full inverse trace audit. Whole joint inventory remains a projection, not host-array SRAM fitting.",
            ],
        ),
    )
    print("PACKED_SERVICE_COMPLETE", result["coverage"], result["totals"], flush=True)


if __name__ == "__main__":
    main()
