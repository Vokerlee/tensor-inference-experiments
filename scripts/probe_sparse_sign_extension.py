"""Replay the existing adaptive A9/S8 codes through signless product repair."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from opportunistic_precision import select_refinement
from probe_activation_high_correction import encoded_weights
from probe_opportunistic_precision import SOURCES as OLD_SOURCES
from probe_spatial_digit_quality import error_record
from sparse_sign_extension import multiply, pack, restore_codes, unpack
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys((Path(__file__).name, "sparse_sign_extension.py", *OLD_SOURCES))
)


def packets(source, saved, group):
    codes = source.codes
    low = np.empty(codes.shape, np.int8)
    flags = np.empty(codes.shape, np.bool_)
    headers = []
    degree = np.empty(codes.shape[:2], np.uint8)
    full_rows = codes.reshape(-1, codes.shape[-1])
    for row, (q, step) in enumerate(zip(full_rows, source.steps.flat, strict=True)):
        packet = pack(q, step)
        left, mask, decoded_step = unpack(packet)
        np.testing.assert_array_equal(restore_codes(left, mask), q)
        assert decoded_step.view(np.uint32) == step.view(np.uint32)
        low.reshape(full_rows.shape)[row] = left
        flags.reshape(full_rows.shape)[row] = mask
        degree.flat[row] = mask.sum()
        headers.append(packet.header)
    serialized = b"".join(headers)
    saved[f"g{group}_headers"] = np.frombuffer(serialized, np.uint8)
    saved[f"g{group}_degree"] = degree
    counts = dict(
        source_rows=len(full_rows),
        source_values=codes.size,
        source_low_payload_bytes=low.nbytes,
        source_scale_bytes=4 * len(full_rows),
        source_count_bytes=len(full_rows),
        source_index_bytes=int(degree.sum()),
        source_serialized_header_bytes=len(serialized),
        source_header_sha256=hashlib.sha256(serialized).hexdigest(),
        source_degree_histogram=np.bincount(degree.ravel(), minlength=9).tolist(),
        source_low_identity=array_identity(low),
        source_flag_identity=array_identity(flags),
    )
    return low, flags, counts


def work_counts(low, flags, weight):
    counts = dict(
        low_matrix_vectors=0,
        source_metadata_bytes_per_n_panel=0,
        padded_low_input_bytes_per_n_panel=0,
        overflow_flag_bits_per_n_panel=0,
        correction_opportunities_padded=0,
        correction_opportunities_actual=0,
        correction_nonzero_weight_products=0,
        native9_same_code_packed_input_bytes_per_n_panel=0,
        native_mixed8_9_same_code_packed_input_bytes_per_n_panel=0,
    )
    for plane in range(low.shape[0]):
        active = np.any(low[plane] != 0, axis=-1)
        degree = flags[plane].sum(axis=-1, dtype=np.int64)
        for start in range(0, weight.shape[-1], 128):
            w = weight[plane, :, start : start + 128]
            if not np.any(w):
                continue
            rows = int(active.sum())
            entries = int(degree[active].sum())
            counts["low_matrix_vectors"] += rows
            counts["padded_low_input_bytes_per_n_panel"] += rows * 256
            counts["source_metadata_bytes_per_n_panel"] += int(
                (5 + degree[active]).sum()
            )
            counts["overflow_flag_bits_per_n_panel"] += 256 * rows
            counts["correction_opportunities_padded"] += 128 * entries
            counts["correction_opportunities_actual"] += w.shape[1] * entries
            # Offline counting only: this is not an extra receiving product or
            # weight gathering performed by the runtime quantization controller.
            nz_per_k = np.count_nonzero(w, axis=1)
            counts["correction_nonzero_weight_products"] += int(
                np.sum(flags[plane, active] * nz_per_k[None, :], dtype=np.int64)
            )
            counts["native9_same_code_packed_input_bytes_per_n_panel"] += rows * 288
            counts["native_mixed8_9_same_code_packed_input_bytes_per_n_panel"] += int(
                np.where(degree[active] > 0, 288, 256).sum()
            )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    old = json.loads(args.source.read_text())
    audit = json.loads(args.audit.read_text())
    assert old["status"] == audit["status"] == "complete"
    assert audit["adaptive_report_sha256"] == digest(args.source)
    parent_path = ROOT / old["source_report"]
    assert digest(parent_path) == old["source_report_sha256"]
    parent = json.loads(parent_path.read_text())
    precision_path = ROOT / parent["precision_report"]
    assert digest(precision_path) == parent["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    work_path = ROOT / precision["source_report"]
    assert digest(work_path) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        operators=[],
        limitations=[
            "Same previously selected A9/S8 codes and quantization errors, not a new quality controller or novelty claim.",
            "Every I8 product is actually repaired in its upper byte, with independent direct integer and historical output oracles. NumPy block scratch is offline storage, not a proposed PE datapath.",
            "Restricted activation range [-255,255]; degree<=8; weights signed-I8; K<=256; I32 accumulation then existing FP32 retirement.",
            "Headers are actually serialized as little-endian FP32 step, U8 count, sorted U8 positions; HIGH signs follow LOW signs. Decoder scans K positions causally.",
            "Source packets, repeated padded N-panel transfers and same-code native9/mixed8-9 payloads are different ledgers. Physical side ports, fanout, alignment, queues, PE area/timing, weight programming and whole-network quality remain unmeasured.",
            "Native9 controls omit their common scale/mode headers and do not assume 256 nine-bit values fit the existing 256-byte interface. Unsigned8 remains a required stronger one-sided format control.",
            "No checkpoint/model download or GPU; host execution time is not target cycles or energy.",
        ],
    )
    for i, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        assert all(old["operators"][i][k] == v for k, v in identity.items())
        assert audit["operators"][i]["passed"]
        golden = next(
            c for c in old["operators"][i]["cases"] if c["name"] == "adaptive9-s8"
        )
        historic = next(
            c
            for c in parent["operators"][i]["cases"]
            if c["key"] == "exact-producer-trim"
        )
        weights = encoded_weights(weight, historic["groups"])
        coefficient = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        accumulated = None
        groups, saved = [], {}
        for g, (w, weight_step) in enumerate(weights):
            value = coefficient[:, :, 256 * g : 256 * (g + 1)]
            source = select_refinement(encode(value, 8), encode(value, 9), threshold=8)
            previous = golden["groups"][g]
            assert array_identity(source.codes) == previous["source_codes"]
            assert array_identity(source.steps) == previous["source_steps"]
            low, flags, packet_counts = packets(source, saved, g)
            integer = multiply(low, flags, w)
            direct = (source.codes.astype(np.float64) @ w.astype(np.float64)).astype(
                np.int32
            )
            np.testing.assert_array_equal(integer, direct)
            assert array_identity(integer) == previous["integer_output_identity"]
            fp32 = integer.astype(np.float32)
            assert array_identity(fp32) == previous["fp32_group_identity"]
            partial = (fp32 * source.steps[:, :, None]) * weight_step[:, None, :]
            accumulated = partial if accumulated is None else accumulated + partial
            counts = work_counts(low, flags, w)
            assert counts["low_matrix_vectors"] == previous["issued_vectors"]
            assert (
                counts["correction_opportunities_padded"]
                == 128 * previous["padded_vector_correction_steps"]
            )
            groups.append(
                dict(
                    source_codes=array_identity(source.codes),
                    source_steps=array_identity(source.steps),
                    integer_output_identity=array_identity(integer),
                    **packet_counts,
                    **counts,
                )
            )
        result = restore_products(torch.from_numpy(accumulated), 2).numpy()
        if bias is not None:
            result += bias[None, :, None, None]
        metrics, region = error_record(result, data["reference_fp64"])
        assert (
            metrics == golden["metrics"]
            and array_identity(result) == golden["output_identity"]
        )
        saved["region_error_squared"] = region
        path = output / f"operator{i:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                **identity,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                groups=groups,
                metrics=metrics,
                output_identity=array_identity(result),
                historical_match=True,
            )
        )
        if (i + 1) % 12 == 0:
            save_report(output / "report.json", report)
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
