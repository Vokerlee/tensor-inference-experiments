"""Independent selection, integer, retirement and cost replay of range/carry rules."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_activation_high_correction import route_ledger
from audit_opportunistic_precision import metrics
from audit_post_affine_control import zero_point_rows
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from one_sided_post_precision import encode_limit
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode
from winograd_reference import transform_weights, transforms


ROOT = Path(__file__).resolve().parents[1]


def selection_counts(source, gate, chosen, degree, threshold, gain):
    active = np.any(source != 0, axis=-1)
    k = source.shape[-1]
    extra = int(np.sum(gate & ~chosen)) * k
    entries = int(degree[chosen].sum())
    return dict(
        threshold=threshold,
        gain=gain,
        source_rows=active.size,
        active_rows=int(active.sum()),
        gain_eligible_rows=int(gate.sum()),
        refined_rows=int(chosen.sum()),
        rejected_after_fine_rows=int((gate & ~chosen).sum()),
        sparse_high_entries=entries,
        reference_encoding_values=2 * source.size,
        range_observation_values=source.size,
        proposed_lazy_fine_encoding_values=k * int(gate.sum()),
        proposed_lazy_coarse_encoding_values=k * int(np.sum(active & ~chosen)),
        proposed_lazy_total_encoding_values=k * int(active.sum()) + extra,
        proposed_lazy_extra_encoding_values=extra,
        proposed_trial_code_write_bytes=256 * int(gate.sum()),
        proposed_accepted_trial_code_read_bytes=256 * int(chosen.sum()),
        logical_header_and_sparse_bytes=6 * active.size + 2 * entries,
        proposed_single_row_source_trial_and_packet_bytes=1282 + 2 * threshold,
    )


def replay(data, weight, bias, record, historical, arrays):
    source = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
    w = transform_weights(
        torch.from_numpy(weight), transforms(2, dtype=torch.float32)
    ).numpy()
    old_w = next(c for c in historical["cases"] if c["key"] == "exact-producer-trim")
    prepared = []
    for g, first in enumerate(range(0, source.shape[-1], 256)):
        value = source[:, :, first : first + 256]
        q8, s8, c8, _ = zero_point_rows(value)
        fine = encode(value, 9)
        degree = np.sum(((fine.codes + 128) // 256) != 0, axis=-1)
        for key, actual in (
            ("coarse_steps", s8),
            ("coarse_centers", c8),
            ("fine_steps", fine.steps),
            ("fine_degree", degree),
        ):
            np.testing.assert_array_equal(arrays[f"g{g}_{key}"], actual)
        e = encode_limit(w[:, first : first + 256].transpose(0, 2, 1), 127)
        rhs = e.codes.transpose(0, 2, 1)
        assert array_identity(rhs) == old_w["groups"][g]["weight_codes"]
        assert array_identity(e.steps) == old_w["groups"][g]["weight_steps"]
        prepared.append((value, q8, s8, c8, fine, degree, rhs, e.steps))
    checks = []
    for case in record["cases"]:
        if "gain" not in case:
            continue
        threshold, gain = case["threshold"], case["gain"]
        assert threshold in (1, 2, 4, 8) and gain in (1, 1.25, 1.5, 1.75)
        accumulated = None
        count = source_count = 0
        for g, (value, q8, s8, c8, fine, degree, rhs, ws) in enumerate(prepared):
            active = np.any(value != 0, axis=-1)
            gate = active & (
                s8 >= np.multiply(fine.steps, np.float32(gain), dtype=np.float32)
            )
            chosen = gate & (degree >= 1) & (degree <= threshold)
            np.testing.assert_array_equal(arrays[f"gain{gain:g}_g{g}_eligible"], gate)
            np.testing.assert_array_equal(
                arrays[f"{case['name']}_g{g}_refined"], chosen
            )
            q = np.where(chosen[..., None], fine.codes, q8).astype(np.int32)
            center = np.where(chosen, 0, c8).astype(np.int16)
            step = np.where(chosen, fine.steps, s8).astype(np.float32)
            group = case["groups"][g]
            for key, actual in (
                ("source_codes", q),
                ("source_centers", center),
                ("source_steps", step),
                ("refined_identity", chosen),
            ):
                assert array_identity(actual) == group[key]
            assert (
                selection_counts(value, gate, chosen, degree, threshold, gain)
                == group["selection"]
            )
            decoded = (q.astype(np.float64) + center[..., None]) * step[..., None]
            assert (
                float(np.sum((decoded - value.astype(np.float64)) ** 2, axis=-1).sum())
                == group["ideal_source_error_squared"]
            )
            exact = (
                (q.astype(np.float64) + center[..., None]) @ rhs.astype(np.float64)
            ).astype(np.int32)
            assert array_identity(exact) == group["integer_output_identity"]
            part = exact.astype(np.float32) * step[..., None]
            assert array_identity(part) == group["fp32_source_retirement_identity"]
            panels = (rhs.shape[-1] + 127) // 128
            for key, value_count in route_ledger(q, panels, threshold).items():
                assert group[key] == value_count, key
            assert group["matrix_high_vectors"] == 0
            sums = rhs.astype(np.int64).sum(1)
            offsets = contexts = 0
            for p in range(rhs.shape[0]):
                n = int(np.sum(center[p] != 0))
                for first in range(0, rhs.shape[-1], 128):
                    assert np.any(rhs[p, :, first : first + 128])
                    if np.any(sums[p, first : first + 128]):
                        offsets += n
                        contexts += bool(n)
            expected = dict(
                offset_correction_vectors=offsets,
                offset_padded_components=128 * offsets,
                offset_uncached_sum_read_bytes=256 * offsets,
                offset_once_per_context_sum_read_bytes=256 * contexts,
                prepared_weight_sum_padded_bytes=256 * rhs.shape[0] * panels,
            )
            for key, value_count in expected.items():
                assert group[key] == value_count, key
            part = part * ws[:, None, :]
            accumulated = part if accumulated is None else accumulated + part
            count += exact.size
            source_count += q.size
        output = restore_products(torch.from_numpy(accumulated), 2).numpy()
        if bias is not None:
            output += bias[None, :, None, None]
        assert array_identity(output) == case["output_identity"]
        actual, region = metrics(output, data["reference_fp64"])
        assert actual == case["metrics"]
        np.testing.assert_array_equal(
            region, arrays[case["name"] + "_region_error_squared"]
        )
        checks.append(
            dict(
                name=case["name"],
                source_values_checked=source_count,
                integer_values_checked=count,
                final_values_checked=output.size,
                passed=True,
            )
        )
    assert len(checks) == 16
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_activation_high_correction.py",
            "audit_opportunistic_precision.py",
            "audit_post_affine_control.py",
            "frozen_spatial_inputs.py",
            "one_sided_post_precision.py",
            "winograd_precision_control.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and len(source["operators"]) == 48
    affine_path = ROOT / source["affine_report"]
    assert digest(affine_path) == source["affine_report_sha256"]
    affine = json.loads(affine_path.read_text())
    adaptive_path = ROOT / affine["adaptive_report"]
    assert digest(adaptive_path) == affine["adaptive_report_sha256"]
    adaptive = json.loads(adaptive_path.read_text())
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
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "No new selector or sparse/offset executor imported; old scalar zero-point, FP32-F2, frozen W8 and inverse conventions are shared and bound to history.",
            "Verifies selected arithmetic and declared frontend/packet/route ledgers, not a physical streaming encoder, energy, target cycles or complete-network quality.",
        ],
    )
    for i, (identity, data, w, bias) in enumerate(operators(ROOT, work_path)):
        record = source["operators"][i]
        assert all(record[k] == v for k, v in identity.items())
        path = ROOT / record["arrays"]
        assert digest(path) == record["arrays_sha256"]
        old_path = ROOT / affine["operators"][i]["arrays"]
        assert digest(old_path) == affine["operators"][i]["arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays, np.load(
            old_path, allow_pickle=False
        ) as old_arrays:
            for case in record["cases"][:4]:
                golden = next(
                    c
                    for c in affine["operators"][i]["cases"]
                    if c["name"] == case["name"]
                )
                assert (
                    all(
                        case[k] == golden[k]
                        for k in ("metrics", "groups", "output_identity")
                    )
                    and case["historical_match"]
                )
                np.testing.assert_array_equal(
                    arrays[case["name"] + "_region_error_squared"],
                    old_arrays[case["name"] + "_region_error_squared"],
                )
            checks = replay(data, w, bias, record, parent["operators"][i], arrays)
        report["operators"].append(
            dict(
                capture=identity["capture"],
                layer=identity["layer"],
                cases=checks,
                passed=True,
            )
        )
        if (i + 1) % 12 == 0:
            save_report(output / "report.json", report)
        print(json.dumps(dict(operator=i, passed=True)), flush=True)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
