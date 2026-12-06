"""Independent complete-code oracle for causal prefix trials and receiver outputs."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_source_extension_statistics import headers
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_activation_high_correction import encoded_weights
from probe_spatial_digit_quality import error_record
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "audit_source_extension_statistics.py",
    "frozen_spatial_inputs.py",
    "probe_activation_high_correction.py",
    "probe_spatial_digit_quality.py",
    "winograd_precision_control.py",
    "winograd_error_observer.py",
    "winograd_reference.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def prefix_oracle(codes, active, budget, lanes):
    flags = (codes < -128) | (codes > 127)
    degree = flags.sum(axis=-1, dtype=np.uint16)
    refined = (degree > 0) & (degree <= budget)
    if budget == 0:
        visits = np.zeros(degree.shape, np.uint16)
    else:
        first = (
            np.argmax(np.cumsum(flags, axis=-1, dtype=np.uint16) > budget, axis=-1) + 1
        )
        visits = np.where(
            degree > budget,
            np.minimum(codes.shape[-1], ((first + lanes - 1) // lanes) * lanes),
            codes.shape[-1],
        )
        visits = np.where(active, visits, 0).astype(np.uint16)
    seen = np.count_nonzero(
        flags & (np.arange(codes.shape[-1]) < visits[..., None]), axis=-1
    ).astype(np.uint16)
    k = codes.shape[-1]
    fallback = active & ~refined
    counters = dict(
        threshold=budget,
        lanes=lanes,
        source_rows=active.size,
        active_rows=int(active.sum()),
        refined_rows=int(refined.sum()),
        coarse_rows=int(fallback.sum()),
        fine_encoder_values=int(visits.sum()),
        coarse_encoder_values=int(fallback.sum()) * k,
        total_encoder_values=int(visits.sum()) + int(fallback.sum()) * k,
        full_trial_lazy_encoder_values=(int(active.sum()) + int(fallback.sum())) * k,
        avoided_fine_encoder_values=int(active.sum()) * k - int(visits.sum()),
        fine_chunks=int(((visits + lanes - 1) // lanes).sum()),
        coarse_chunks=int(fallback.sum()) * ((k + lanes - 1) // lanes),
        rejected_before_full_trial_rows=int(np.count_nonzero(fallback & (visits < k))),
        range_observation_values=codes.size,
        retained_fp32_row_bytes=4 * k,
        retained_trial_low_bytes=k,
        retained_trial_mask_bytes=(k + 7) // 8,
    )
    return refined, visits, seen, counters


def receiving_oracle(codes, weights):
    k = codes.shape[-1]
    flags = (codes < -128) | (codes > 127)
    d = np.count_nonzero(flags, axis=-1)
    length = 5 + np.minimum(d, (k + 7) // 8)
    result = dict(
        source_header_bytes=int(length.sum()),
        matrix_vectors=0,
        padded_low_input_bytes=0,
        repeated_header_bytes=0,
        repair_opportunities=0,
        nonzero_weight_repair_products=0,
        conditional_compact_tail_inband_transactions=0,
    )
    for p in range(codes.shape[0]):
        for first in range(0, weights.shape[-1], 128):
            w = weights[p, :, first : first + 128]
            if not np.any(w):
                continue
            for row in range(codes.shape[1]):
                if not np.any(codes[p, row]):
                    continue
                positions = np.flatnonzero(flags[p, row])
                h = int(length[p, row])
                result["matrix_vectors"] += 1
                result["padded_low_input_bytes"] += 256
                result["repeated_header_bytes"] += h
                result["repair_opportunities"] += len(positions) * w.shape[-1]
                result["nonzero_weight_repair_products"] += int(
                    np.count_nonzero(w[positions])
                )
                result["conditional_compact_tail_inband_transactions"] += (
                    k + h + 255
                ) // 256
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    native = json.loads(args.source.read_text())
    assert native["status"] == "complete"

    def parent(document, key):
        path = ROOT / document[key]
        assert digest(path) == document[key + "_sha256"]
        return json.loads(path.read_text())

    old = parent(native, "source_report")
    affine = parent(old, "affine_report")
    adaptive = parent(affine, "adaptive_report")
    producer = parent(adaptive, "source_report")
    precision = parent(producer, "precision_report")
    workpath = ROOT / precision["source_report"]
    assert digest(workpath) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "No new prefix encoder, degree-budget function, receiver or work ledger imported. Uses complete historical-grid codes and a vector cumulative-count oracle for stopping, an older independent header parser, scalar panel counters and binary64 direct dots.",
            "Old source grids, loader/W8 and FP32 inverse definitions remain shared and hash-bound. Checks exact selected arithmetic and counters, not hardware scheduling, energy, queue throughput or final model quality.",
        ],
    )
    for i, (identity, data, weight, bias) in enumerate(operators(ROOT, workpath)):
        record = native["operators"][i]
        assert all(record[k] == v for k, v in identity.items())
        values = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        historic = next(
            c
            for c in producer["operators"][i]["cases"]
            if c["key"] == "exact-producer-trim"
        )
        weights = encoded_weights(weight, historic["groups"])
        path = ROOT / record["arrays"]
        assert digest(path) == record["arrays_sha256"]
        checked = []
        with np.load(path, allow_pickle=False) as saved:
            for case in record["cases"]:
                name = case["name"]
                accumulated = None
                source_count = integer_count = header_count = 0
                for g, (w, weight_step) in enumerate(weights):
                    x = values[:, :, 256 * g : 256 * (g + 1)]
                    coarse, fine = encode(x, 8), encode(x, 9)
                    active = np.any(x != 0, axis=-1)
                    threshold = (
                        8
                        if case["ratio"] is None
                        else min(
                            x.shape[-1], case["ratio"] * x.shape[-1] // w.shape[-1]
                        )
                    )
                    chosen, visits, seen, counts = prefix_oracle(
                        fine.codes, active, threshold, 128
                    )
                    group = case["groups"][g]
                    assert (
                        group["threshold"] == threshold
                        and group["full_output_width"] == w.shape[-1]
                    )
                    for field, value in counts.items():
                        assert group["encoder"][field] == value, (i, name, g, field)
                    np.testing.assert_array_equal(saved[f"{name}_g{g}_refined"], chosen)
                    np.testing.assert_array_equal(
                        saved[f"{name}_g{g}_fine_visits"], visits
                    )
                    np.testing.assert_array_equal(
                        saved[f"{name}_g{g}_degree_seen"], seen
                    )
                    codes = np.where(
                        chosen[..., None], fine.codes, coarse.codes
                    ).astype(np.int32)
                    steps = np.where(chosen, fine.steps, coarse.steps).astype(
                        np.float32
                    )
                    assert (
                        array_identity(codes) == group["source_codes"]
                        and array_identity(steps) == group["source_steps"]
                    )
                    payload = saved[f"{name}_g{g}_headers"]
                    headers(codes, steps, payload, sparse=False)
                    for field, value in receiving_oracle(codes, w).items():
                        assert group[field] == value, (i, name, g, field)
                    error = np.square(
                        codes.astype(np.float64) * steps[:, :, None]
                        - x.astype(np.float64)
                    ).sum(axis=-1)
                    np.testing.assert_array_equal(
                        error, saved[f"{name}_g{g}_source_error_squared"]
                    )
                    assert float(error.sum()) == group["source_error_squared"]
                    integer = (codes.astype(np.float64) @ w.astype(np.float64)).astype(
                        np.int32
                    )
                    assert array_identity(integer) == group["integer_output_identity"]
                    part = (
                        integer.astype(np.float32) * steps[:, :, None]
                    ) * weight_step[:, None, :]
                    accumulated = part if accumulated is None else accumulated + part
                    source_count += codes.size
                    integer_count += integer.size
                    header_count += payload.size
                result = restore_products(torch.from_numpy(accumulated), 2).numpy()
                if bias is not None:
                    result += bias[None, :, None, None]
                metrics, region = error_record(result, data["reference_fp64"])
                assert (
                    metrics == case["metrics"]
                    and array_identity(result) == case["output_identity"]
                )
                np.testing.assert_array_equal(
                    region, saved[name + "_region_error_squared"]
                )
                checked.append(
                    dict(
                        name=name,
                        source_values_checked=source_count,
                        integer_values_checked=integer_count,
                        header_bytes_checked=header_count,
                        final_values_checked=result.size,
                        passed=True,
                    )
                )
        assert record["inherited_controls"] == [
            c
            for c in old["operators"][i]["cases"]
            if c["name"] in ["fixed8", "fixed9", "adaptive9-s8", "zero-point8"]
        ]
        report["operators"].append(
            dict(
                capture=identity["capture"],
                layer=identity["layer"],
                cases=checked,
                passed=True,
            )
        )
        print(json.dumps(dict(operator=i, passed=True)), flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
