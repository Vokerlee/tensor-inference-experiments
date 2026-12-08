"""Normalize audited current convolution headers into immutable product contexts.

F2 windows are offset-major: all R top-left windows precede all R top-right
windows. Reconstruct region counts with modulo R, never integer division by4.
"""

import json

import numpy as np

from audit_bf16_control_headers import audit as audit_real
from compare_bf16_resource_controls import compare
from convolution_residency import Context, LAYOUTS, events
from statistical_jsonl import lines


CASES = {
    "coherent46-both-sum": "complex46",
    "int8-quadratic-f4": "quadratic49",
    "raw-scale-isolated-weight-fixed1": "f2-local",
    "bf16-f4": "bf16-f4",
}


def region_counts(support, factor, regions):
    support = np.asarray(support)
    if support.dtype != bool or support.shape != (factor * regions,):
        raise ValueError("typed complete offset-major window support required")
    return support.reshape(factor, regions).sum(axis=0).astype(np.uint8)


def read_campaign(path, labels):
    with lines(path) as stream:
        report = json.load(stream)
    if not labels or len(set(labels)) != len(labels) or not set(labels) <= CASES.keys():
        raise ValueError("unique declared comparison cases required")
    audited = (
        compare(path)
        if "raw-scale-isolated-weight-fixed1" in labels
        else audit_real(path)
    )
    cases = {c["case"]: c for c in report["cases"]}
    if not set(labels) <= cases.keys():
        raise ValueError("requested cases missing from campaign")
    calls = {label: {c["layer"]: c for c in cases[label]["calls"]} for label in labels}
    contexts = {label: {layer: {} for layer in calls[label]} for label in labels}
    seen = {label: set() for label in labels}
    with lines(path.parent / report["headers"]) as stream:
        for line in stream:
            record = json.loads(line)
            label = record["case"]
            if label not in contexts:
                continue
            layer, first = record["layer"], record["batch_start"]
            if (layer, first) in seen[label]:
                raise ValueError("duplicate region record")
            seen[label].add((layer, first))
            call = calls[label][layer]
            channels, outputs = call["input_shape"][1], call["output_shape"][1]
            total = call["input_shape"][-1] * call["input_shape"][-2] // 16
            r = len(record["locations_yx"])
            method = CASES[label]
            geometry = LAYOUTS[method]
            for group in record["groups"]:
                k = min(geometry.block, channels - group["channel_start"])
                if method == "complex46":
                    support = [
                        np.asarray(o["code_support"], bool) for o in group["orbits"]
                    ]
                    panels = group["panels"]
                else:
                    support = [
                        row[None, :]
                        for row in np.asarray(
                            group["source_coordinate_active"]
                            if method == "bf16-f4"
                            else group["code_coordinate_active"],
                            bool,
                        )
                    ]
                    panels = (
                        group["pre_return_panels"]
                        if method == "f2-local"
                        else group["panels"]
                    )
                for panel in panels:
                    n = min(128, outputs - panel["panel_start"])
                    weights = (
                        [o["weight_support"] for o in panel["orbits"]]
                        if method == "complex46"
                        else [[v] for v in panel["weight_coordinate_active"]]
                    )
                    piece_order = 0
                    for plane, (source, weight) in enumerate(
                        zip(support, weights, strict=True)
                    ):
                        for rows, live_weight in zip(source, weight, strict=True):
                            # F2 executes columns first, then coordinates within
                            # each column. Other cases preserve recorded order.
                            order = (
                                4 * (plane % 4) + plane // 4
                                if method == "f2-local"
                                else piece_order
                            )
                            key = (panel["panel_start"], group["channel_start"], order)
                            if key not in contexts[label][layer]:
                                contexts[label][layer][key] = Context(
                                    *key, k, n, np.zeros(total, np.uint8)
                                )
                            counts = region_counts(
                                rows & bool(live_weight),
                                4 if method == "f2-local" else 1,
                                r,
                            )
                            contexts[label][layer][key].region_rows[
                                first : first + r
                            ] = counts
                            piece_order += 1
    for label in labels:
        for layer, bank in contexts[label].items():
            observed = events(
                CASES[label],
                tuple(bank.values()),
                report["settings"]["regions_per_batch"],
                1,
                "lru",
            )
            baseline = (
                audited["summary"][label]["layers"][layer]
                if "summary" in audited
                else audited["cases"][label]["layers"][layer]
            )
            for key, old in (
                ("array_vectors", "array_vectors"),
                ("valid_macs", "valid_macs"),
                ("pe_program_useful_code_bytes", "weight_payload_bytes"),
            ):
                if observed[key] != baseline[old]:
                    raise ValueError(
                        "normalized contexts disagree with original cohort audit"
                    )
            for context in bank.values():
                context.region_rows.flags.writeable = False
            contexts[label][layer] = tuple(bank.values())
    return report, {
        label: dict(
            method=CASES[label],
            case=cases[label],
            calls=calls[label],
            contexts=contexts[label],
        )
        for label in labels
    }
