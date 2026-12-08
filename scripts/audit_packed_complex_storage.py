"""Independent fixed-contract audit of packed-source inventories and events.

Does not import the selector, context projection, storage planner or native dots.
Only the declared FP16 row-wise/one-slot contract is covered, not arbitrary RTL.
"""

import argparse
import hashlib
import json
from pathlib import Path

from statistical_jsonl import lines
from experiment_evidence import source_provenance


def align(value):
    return ((value + 63) // 64) * 64


def inventory(channels, outputs, regions, settings, modes, packed, remove):
    memory = settings["memory"]
    service = settings["service"]
    engines = settings["row_engines"]
    if (
        settings["format"] != "fp16"
        or settings["inverse_layout"] != "ordered-column-rows"
        or settings["rhs_slots"] != 1
    ):
        raise ValueError(
            "auditor covers only the declared FP16 row-wise one-slot contract"
        )
    groups = (channels + 255) // 256
    n = min(outputs, 128)
    queue = memory["queue_vectors"]
    old_width = 46 * (256 * groups if memory["padded_source"] else channels)
    code = old_width
    if packed:
        for start, _, _ in modes:
            k = min(256, channels - start)
            code -= 3 * (256 if memory["padded_source"] else k)
            code += 256 if memory["padded_source"] else 2 * k
    argument = dict(
        source_code_bytes=align(code * regions),
        source_scale_bytes=align(26 * regions * groups * 4),
        source_support_bytes=align(46 * regions * groups),
        source_row_directory_bytes=align(8 * regions),
        weight_cache_bytes=align(32768 + 512 + 64),
        encoder_workspace_bytes=memory["encoder_workspace_bytes"],
    )
    if packed:
        argument.update(
            packed_mode_descriptor_bytes=align(16 * len(modes)),
            packed_input_scratch_bytes=256 * bool(modes),
        )
    # All groups contain ten complex pairs. Only complete direct-component
    # replacement lets this control remove every old raw prefix reservation.
    no_prefix = packed and remove and len(modes) == 10 * groups
    result = dict(
        coordinate_owned_bytes=28 * regions * n,
        inverse_workspace_bytes=64 * regions * n + 4096 * engines,
        output_copy_bytes=64 * regions * n,
        raw_prefix_bytes=0 if no_prefix else 1024 * regions,
        state_version_reservation_bytes=align(
            36 * regions * service["version_tag_bytes_per_vector"]
        ),
        prefix_tag_reservation_bytes=0
        if no_prefix
        else align(2 * regions * service["prefix_tag_bytes_per_vector"]),
        metadata_bytes=align(64 * regions),
        receiver_workspace_bytes=memory["receiver_workspace_bytes"],
        fixed_return_queue_bytes=queue * 512,
        inflight_state_register_reservation_bytes=queue
        * service["inflight_state_bytes_per_packet"],
        queue_descriptor_reservation_bytes=align(
            queue * service["descriptor_bytes_per_packet"]
        ),
        inverse_input_register_capacity_bytes=512 * engines,
        inverse_engine_control_reservation_bytes=64 * engines,
    )
    return argument, result


def audit(case, records, calls):
    layers = [row["layer"] for row in case["layers"]]
    if len(layers) != len(set(layers)) or set(layers) != set(calls):
        raise ValueError("complete unique layer coverage required")
    settings = case["contract"]
    modes = {}
    banks = {name: dict() for name in calls}
    for record in records:
        layer = record["layer"]
        for group in record["groups"]:
            k = group["source_identity"]["shape"][-1]
            for index, orbit in enumerate(group["orbits"]):
                coordinate = tuple(orbit["coordinate"])
                key = (group["channel_start"], *coordinate)
                active = (
                    k <= 128
                    and len(orbit["code_support"]) == 3
                    and all(
                        all(panel["orbits"][index]["weight_support"])
                        for panel in group["panels"]
                    )
                )
                if layer not in modes:
                    modes[layer] = set()
                if active:
                    modes[layer].add(key)
    for record in records:
        layer = record["layer"]
        call = calls[layer]
        total = call["input_shape"][-1] * call["input_shape"][-2] // 16
        first = record["batch_start"]
        for group in record["groups"]:
            k = group["source_identity"]["shape"][-1]
            for panel in group["panels"]:
                order = 0
                n = min(128, call["output_shape"][1] - panel["panel_start"])
                for orbit, weight in zip(group["orbits"], panel["orbits"], strict=True):
                    coordinate = tuple(orbit["coordinate"])
                    enabled = (group["channel_start"], *coordinate) in modes[layer]
                    support = orbit["code_support"]
                    column = 3 if coordinate[1] in (3, 4) else coordinate[1]
                    for mode in (
                        "baseline",
                        "packed-keep-prefix",
                        "packed-direct-components",
                    ):
                        if mode != "baseline" and enabled:
                            union = [
                                a or b
                                for a, b in zip(support[0], support[1], strict=True)
                            ]
                            pieces = [union, union]
                            width = 2 * k
                        else:
                            pieces = [
                                [bool(a and w) for a in row]
                                for row, w in zip(
                                    support, weight["weight_support"], strict=True
                                )
                            ]
                            width = k
                        for piece, row in enumerate(pieces):
                            key = (
                                mode,
                                panel["panel_start"],
                                group["channel_start"],
                                order + piece,
                            )
                            if key not in banks[layer]:
                                banks[layer][key] = dict(
                                    width=width, n=n, column=column, rows=[0] * total
                                )
                            banks[layer][key]["rows"][first : first + len(row)] = row
                    order += len(support)
    totals = {
        mode: {}
        for mode in ("baseline", "packed-keep-prefix", "packed-direct-components")
    }
    for row in case["layers"]:
        if set(row["cases"]) != {
            "baseline",
            "packed-keep-prefix",
            "packed-direct-components",
        }:
            raise ValueError("all three matched comparison modes required")
        layer = row["layer"]
        call = calls[layer]
        channels = call["input_shape"][1]
        outputs = call["output_shape"][1]
        total = call["input_shape"][-1] * call["input_shape"][-2] // 16
        if set(map(tuple, row["selected_orbits"])) != modes[layer]:
            raise ValueError(
                "static prepared source modes disagree with original headers"
            )
        for mode, summary in row["cases"].items():
            cohort = summary["regions_per_batch"]
            if not 1 <= cohort <= min(total, settings["region_limit"]):
                raise ValueError("cohort exceeds complete coverage or software limit")
            packed = mode != "baseline"
            remove = mode == "packed-direct-components"
            args, result = inventory(
                channels, outputs, cohort, settings, modes[layer], packed, remove
            )
            use = summary["inventory"]
            if args != use["argument"] or result != use["result"]:
                raise ValueError("complete independent inventory mismatch")
            if (
                sum(args.values()) != use["argument_peak_bytes"]
                or sum(result.values()) != use["result_peak_bytes"]
            ):
                raise ValueError("inventory peak mismatch")
            memory = settings["memory"]
            if (
                sum(args.values()) > memory["argument_bytes"]
                or sum(result.values()) > memory["result_bytes"]
            ):
                raise ValueError("admitted cohort exceeds a memory budget")
            if cohort < min(total, settings["region_limit"]):
                a, b = inventory(
                    channels,
                    outputs,
                    cohort + 1,
                    settings,
                    modes[layer],
                    packed,
                    remove,
                )
                if (
                    sum(a.values()) <= memory["argument_bytes"]
                    and sum(b.values()) <= memory["result_bytes"]
                ):
                    raise ValueError("cohort is not maximal under the stated contract")
            current = {
                key: value for key, value in banks[layer].items() if key[0] == mode
            }
            order = sorted(
                current,
                key=lambda key: (key[1], current[key]["column"], key[2], key[3]),
            )
            references = [
                key
                for start in range(0, total, cohort)
                for key in order
                if any(current[key]["rows"][start : start + cohort])
            ]
            programs = [
                key
                for index, key in enumerate(references)
                if index == 0 or key != references[index - 1]
            ]
            arrays = sum(sum(c["rows"]) for c in current.values())
            valid = sum(sum(c["rows"]) * c["width"] * c["n"] for c in current.values())
            useful = sum(current[key]["width"] * current[key]["n"] for key in programs)
            scales = sum(4 * current[key]["n"] for key in programs)
            expected = dict(
                cohort_context_visits=len(references),
                pe_program_events=len(programs),
                pe_program_useful_code_bytes=useful,
                pe_program_padded_code_bytes=32768 * len(programs),
                context_scale_delivery_bytes=scales,
                backing_fetch_events=len(programs),
                backing_fetch_useful_code_bytes=useful,
                backing_fetch_scale_bytes=scales,
                backing_fetch_descriptor_bytes=64 * len(programs),
                backing_fill_padded_slot_bytes=align(32768 + 512 + 64) * len(programs),
                array_vectors=arrays,
                valid_macs=valid,
                fixed_argument_capacity_bytes=256 * arrays,
                ordinary_fixed_return_capacity_bytes=512 * arrays,
                geometric_padding_product_slots=256 * 128 * arrays - valid,
            )
            if expected != summary["events"]:
                raise ValueError("independent source/weight event mismatch")
            if summary["prepared_code_bytes"] != sum(
                c["width"] * c["n"] for c in current.values()
            ):
                raise ValueError("prepared family code bytes mismatch")
            for key, value in expected.items():
                totals[mode][key] = totals[mode].get(key, 0) + value
    if totals != case["totals"]:
        raise ValueError("complete event aggregation mismatch")
    for mode, delta in case["deltas"].items():
        if delta != {
            key: value - totals["baseline"][key] for key, value in totals[mode].items()
        }:
            raise ValueError("cost delta mismatch")
    return dict(layers=len(case["layers"]), inventories=3 * len(case["layers"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    document = json.loads(args.profile.read_text())
    if document["status"] != "complete":
        raise ValueError("complete profile required")
    path = args.root / document["campaign"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != document["campaign_sha256"]:
        raise ValueError("original campaign identity changed")
    with lines(path) as stream:
        campaign = json.load(stream)
    calls = {
        call["layer"]: call
        for case in campaign["cases"]
        if case["case"] == document["label"]
        for call in case["calls"]
    }
    with lines(path.parent / campaign["headers"]) as stream:
        records = [
            record
            for line in stream
            if (record := json.loads(line))["case"] == document["label"]
        ]
    result = dict(
        status="complete",
        **source_provenance(
            args.root,
            [
                Path(__file__).name,
                "statistical_jsonl.py",
                "experiment_evidence.py",
                "array_evidence_audit.py",
            ],
        ),
        profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        cases=[audit(case, records, calls) for case in document["cases"]],
        limitations=[
            "Independent complete-count/inventory checks cover the stated FP16 row-wise one-slot projection, not a physical timing/energy or new whole-forward proof."
        ],
    )
    args.output.resolve().relative_to(args.root / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
