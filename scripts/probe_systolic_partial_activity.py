"""Replay conditional partial-forwarding activity for frozen adaptive A9/S8.

One plane/K/N128 context is materialized at a time; no hardware energy or target
cycle estimate is inferred. Existing captures and cached W8 weights are reused.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from carry_pattern_cache import row_order
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_activation_high_correction import encoded_weights
from systolic_partial_activity import prefix, stream
from winograd_error_observer import subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_systolic_partial_activity.py",
    "systolic_partial_activity.py",
    "carry_pattern_cache.py",
    "frozen_spatial_inputs.py",
    "probe_activation_high_correction.py",
    "one_sided_post_precision.py",
    "winograd_reference.py",
    "winograd_error_observer.py",
    "winograd_precision_control.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def configurations():
    for lanes, placement, order, schedule in product(
        (1, 2),
        ("front", "back"),
        ("subtile-major", "window-major"),
        ("low-only", "interleaved", "batched"),
    ):
        yield dict(lanes=lanes, placement=placement, order=order, schedule=schedule)


def add(totals, counters):
    for key, value in counters.items():
        if key in ("coalescing_partial_state_bytes", "coalescing_partial_tag_bytes"):
            totals[key] = max(totals.get(key, 0), value)
        else:
            totals[key] = totals.get(key, 0) + value


def measure(data, weights, control):
    coefficients = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
    configs = list(configurations())
    totals = [dict() for _ in configs]
    groups = []
    for g, (weight, _) in enumerate(weights):
        values = coefficients[:, :, g * 256 : (g + 1) * 256]
        coarse, fine = (encode(values, bits) for bits in (8, 9))
        fine_high = (fine.codes + 128) // 256
        degree = np.count_nonzero(fine_high, axis=-1)
        selected = (degree > 0) & (degree <= 8)
        codes = np.where(selected[:, :, None], fine.codes, coarse.codes).astype(
            np.int32
        )
        steps = np.where(selected, fine.steps, coarse.steps).astype(np.float32)
        old = control["groups"][g]
        assert array_identity(codes) == old["source_codes"]
        assert array_identity(steps) == old["source_steps"]
        high = ((codes + 128) // 256).astype(np.int8)
        low = (codes - 256 * high.astype(np.int32)).astype(np.int8)
        assert np.all(np.abs(high.astype(np.int32)) <= 1)
        masks = np.any(low != 0, axis=-1), np.any(high != 0, axis=-1)
        merged = np.zeros((codes.shape[0], codes.shape[1], weight.shape[-1]), np.int32)
        group_counts = dict(contexts=0, low_vectors=0, high_vectors=0, sparse_steps=0)
        for plane in range(codes.shape[0]):
            for start in range(0, weight.shape[-1], 128):
                w = weight[plane, :, start : start + 128]
                assert np.any(w)
                group_counts["contexts"] += 1
                group_counts["low_vectors"] += int(masks[0][plane].sum())
                group_counts["high_vectors"] += int(masks[1][plane].sum())
                group_counts["sparse_steps"] += int(np.count_nonzero(high[plane]))
                front_final = None
                for placement in ("front", "back"):
                    # Calculate one logical prefix then view either physical
                    # topology, avoiding duplicate K scans and saved traces.
                    lp, live_low = prefix(low[plane], w, lanes=1, placement=placement)
                    hp, live_high = prefix(high[plane], w, lanes=1, placement=placement)
                    actual = lp[:, -1].astype(np.int64) + 256 * hp[:, -1].astype(
                        np.int64
                    )
                    assert np.abs(actual).max(initial=0) < 2**24
                    if placement == "front":
                        front_final = actual
                    else:
                        np.testing.assert_array_equal(actual, front_final)
                    merged[plane, :, start : start + w.shape[1]] = actual[
                        :, : w.shape[1]
                    ]
                    for i, config in enumerate(configs):
                        if config["placement"] != placement:
                            continue
                        lanes = config["lanes"]
                        counts = stream(
                            lp[:, lanes - 1 :: lanes],
                            hp[:, lanes - 1 :: lanes],
                            masks[0][plane],
                            masks[1][plane],
                            order=row_order(codes.shape[1], config["order"]),
                            schedule=config["schedule"],
                        )
                        counts["live_nonzero_products"] = live_low + (
                            live_high if config["schedule"] != "low-only" else 0
                        )
                        counts["issued_logical_mac_slots"] = (
                            counts["tokens"] * 256 * 128
                        )
                        counts["high_live_nonzero_products"] = live_high
                        counts["vpu_padded_add_sub_components"] = (
                            128 * int(np.count_nonzero(high[plane]))
                            if config["schedule"] == "low-only"
                            else 0
                        )
                        counts["vpu_padded_weight_cast_components"] = counts[
                            "vpu_padded_add_sub_components"
                        ]
                        counts["vpu_padded_scale_adjustments"] = (
                            128 * int(masks[1][plane].sum())
                            if config["schedule"] == "low-only"
                            else 0
                        )
                        counts["vpu_weight_row_bytes"] = (
                            128 * int(np.count_nonzero(high[plane]))
                            if config["schedule"] == "low-only"
                            else 0
                        )
                        add(totals[i], counts)
        assert array_identity(merged) == old["integer_output_identity"]
        assert group_counts["low_vectors"] == old["matrix_low_vectors"]
        assert group_counts["high_vectors"] == old["sparse_correction_vectors"]
        assert group_counts["sparse_steps"] == old["padded_vector_correction_steps"]
        groups.append(
            dict(
                **group_counts,
                integer_output_identity=array_identity(merged),
                exact_historical_match=True,
            )
        )
    return [
        dict(configuration=c, counters=t) for c, t in zip(configs, totals, strict=True)
    ], groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    adaptive = json.loads(args.adaptive.read_text())
    audit = json.loads(args.audit.read_text())
    assert adaptive["status"] == audit["status"] == "complete"
    assert audit["adaptive_report_sha256"] == digest(args.adaptive)
    parent_path = ROOT / adaptive["source_report"]
    assert digest(parent_path) == adaptive["source_report_sha256"]
    parent = json.loads(parent_path.read_text())
    precision_path = ROOT / parent["precision_report"]
    assert digest(precision_path) == parent["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    work_path = ROOT / precision["source_report"]
    assert digest(work_path) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        adaptive_report=str(args.adaptive.resolve().relative_to(ROOT)),
        adaptive_report_sha256=digest(args.adaptive),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        operators=[],
        limitations=[
            "Conditional I32 weight-stationary partial-forwarding chain, not an asserted target dataflow or an output-stationary model.",
            "One/two adjacent logical K per stage, front/back K-tail placement, two sampled-window orders and three part schedules; no transparent bypass assumed.",
            "XOR activity compares the same register between successive tokens without stalls; zero-start/end transitions are separate. Clock/glitch/capacitance/voltage/leakage are unpriced.",
            "Zero product gating is allowed. Nonzero partial forwarding is counted separately and cannot be inferred from live multiplier count.",
            "Uncoalesced and coalesced FP32 output links are separate; batched coalescing retains multiple512B LOW partials instead of one free register.",
            "Selected source codes and total integer outputs match audited A9/S8; only LOW traverses the array in the vector-correction alternative. VPU/quantizer/queue costs remain additional.",
            "Counts do not establish device cycles, energy, full-network quality, novelty or applicability to another dataflow.",
        ],
    )
    for i, (identity, data, weight, _) in enumerate(operators(ROOT, work_path)):
        old = parent["operators"][i]
        control = adaptive["operators"][i]
        gate = audit["operators"][i]
        assert len(adaptive["operators"]) == len(audit["operators"]) == 48
        assert (identity["capture"], identity["layer"]) == (
            control["capture"],
            control["layer"],
        ) == (gate["capture"], gate["layer"]) and gate["passed"]
        assert identity["source_arrays_sha256"] == control["source_arrays_sha256"]
        historic = next(c for c in old["cases"] if c["key"] == "exact-producer-trim")
        weights = encoded_weights(weight, historic["groups"])
        selected = next(c for c in control["cases"] if c["name"] == "adaptive9-s8")
        cases, groups = measure(data, weights, selected)
        report["operators"].append(dict(**identity, groups=groups, cases=cases))
        if (i + 1) % 4 == 0:
            save_report(output / "report.json", report)
        print(
            json.dumps(
                dict(
                    operator=i,
                    contexts=sum(g["contexts"] for g in groups),
                    complete=True,
                )
            ),
            flush=True,
        )
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
