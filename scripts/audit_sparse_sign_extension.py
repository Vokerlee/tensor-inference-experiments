"""Independently parse saved signless headers and replay native-wide dots.

Neither the packet implementation, byte-repair executor nor its work ledger
is imported. Old source encoders, frozen inputs and inverse conventions remain
shared and are bound to their historical hashes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import struct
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
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(dict.fromkeys((Path(__file__).name, *OLD_SOURCES)))


def parse_headers(codes, steps, payload, degrees):
    raw = payload.tobytes()
    cursor = 0
    # Independent byte extraction and signed interpretation, not split256.
    low = (codes & 255).astype(np.uint8).view(np.int8)
    expected = (codes < -128) | (codes > 127)
    observed = np.zeros_like(expected)
    for row, q in enumerate(codes.reshape(-1, codes.shape[-1])):
        if cursor + 5 > len(raw):
            raise ValueError("truncated header")
        step, degree = struct.unpack_from("<fB", raw, cursor)
        cursor += 5
        if degree > 8 or cursor + degree > len(raw):
            raise ValueError("invalid degree or truncated index list")
        if np.float32(step).view(np.uint32) != steps.flat[row].view(np.uint32):
            raise ValueError("scale differs from the historical quantizer")
        indices = list(raw[cursor : cursor + degree])
        cursor += degree
        if indices != sorted(set(indices)) or any(k >= len(q) for k in indices):
            raise ValueError("invalid sorted overflow list")
        if degree != degrees.flat[row]:
            raise ValueError("degree array and byte header disagree")
        left = low.reshape(-1, len(q))[row]
        restored = left.astype(np.int32)
        for k in indices:
            if left[k] == 0:
                raise ValueError("excluded +/-256 code")
            restored[k] += 256 if left[k] < 0 else -256
            observed.reshape(-1, len(q))[row, k] = True
        np.testing.assert_array_equal(restored, q)
    if cursor != len(raw):
        raise ValueError("trailing packet data")
    np.testing.assert_array_equal(observed, expected)
    return low, expected


def independent_ledger(codes, overflow, weight):
    rows = codes.shape[0] * codes.shape[1]
    degree = overflow.sum(axis=-1, dtype=np.int64)
    result = dict(
        source_rows=rows,
        source_values=codes.size,
        source_low_payload_bytes=codes.size,
        source_scale_bytes=4 * rows,
        source_count_bytes=rows,
        source_index_bytes=int(degree.sum()),
        source_serialized_header_bytes=int(5 * rows + degree.sum()),
        source_degree_histogram=np.bincount(degree.ravel(), minlength=9).tolist(),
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
    for p in range(codes.shape[0]):
        for first in range(0, weight.shape[-1], 128):
            w = weight[p, :, first : first + 128]
            if np.count_nonzero(w) == 0:
                continue
            for row in range(codes.shape[1]):
                if not np.any(codes[p, row]):
                    continue
                indices = np.flatnonzero(overflow[p, row])
                count = len(indices)
                result["low_matrix_vectors"] += 1
                result["source_metadata_bytes_per_n_panel"] += 5 + count
                result["padded_low_input_bytes_per_n_panel"] += 256
                result["overflow_flag_bits_per_n_panel"] += 256
                result["correction_opportunities_padded"] += 128 * count
                result["correction_opportunities_actual"] += w.shape[-1] * count
                result["correction_nonzero_weight_products"] += int(
                    np.count_nonzero(w[indices])
                )
                result["native9_same_code_packed_input_bytes_per_n_panel"] += 288
                result["native_mixed8_9_same_code_packed_input_bytes_per_n_panel"] += (
                    288 if count else 256
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    native = json.loads(args.source.read_text())
    assert native["status"] == "complete"
    oldpath = ROOT / native["source_report"]
    assert digest(oldpath) == native["source_report_sha256"]
    old = json.loads(oldpath.read_text())
    parentpath = ROOT / old["source_report"]
    assert digest(parentpath) == old["source_report_sha256"]
    parent = json.loads(parentpath.read_text())
    precisionpath = ROOT / parent["precision_report"]
    assert digest(precisionpath) == parent["precision_report_sha256"]
    precision = json.loads(precisionpath.read_text())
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
            "Independent saved-byte parser, scalar ledger and native-wide direct dot; no new packet, product-repair or ledger code imported.",
            "Old source encoders/loaders/W8/inverse conventions are shared. Correctness and declared counters are checked, not target energy, physical timing, area or full-network quality.",
        ],
    )
    for i, (identity, data, weight, bias) in enumerate(operators(ROOT, workpath)):
        record = native["operators"][i]
        assert all(record[k] == v for k, v in identity.items())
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
        path = ROOT / record["arrays"]
        assert digest(path) == record["arrays_sha256"]
        saved = np.load(path, allow_pickle=False)
        accumulated = None
        source_count = integer_count = header_count = 0
        for g, (w, weight_step) in enumerate(weights):
            value = coefficient[:, :, 256 * g : 256 * (g + 1)]
            source = select_refinement(encode(value, 8), encode(value, 9), threshold=8)
            group = record["groups"][g]
            previous = golden["groups"][g]
            assert (
                array_identity(source.codes)
                == group["source_codes"]
                == previous["source_codes"]
            )
            assert (
                array_identity(source.steps)
                == group["source_steps"]
                == previous["source_steps"]
            )
            payload = saved[f"g{g}_headers"]
            degrees = saved[f"g{g}_degree"]
            low, overflow = parse_headers(source.codes, source.steps, payload, degrees)
            assert array_identity(low) == group["source_low_identity"]
            assert array_identity(overflow) == group["source_flag_identity"]
            assert (
                hashlib.sha256(payload.tobytes()).hexdigest()
                == group["source_header_sha256"]
            )
            for key, expected in independent_ledger(source.codes, overflow, w).items():
                assert group[key] == expected, (i, g, key)
            direct = (source.codes.astype(np.float64) @ w.astype(np.float64)).astype(
                np.int32
            )
            assert (
                array_identity(direct)
                == group["integer_output_identity"]
                == previous["integer_output_identity"]
            )
            fp32 = direct.astype(np.float32)
            assert array_identity(fp32) == previous["fp32_group_identity"]
            partial = (fp32 * source.steps[:, :, None]) * weight_step[:, None, :]
            accumulated = partial if accumulated is None else accumulated + partial
            source_count += source.codes.size
            integer_count += direct.size
            header_count += payload.size
        result = restore_products(torch.from_numpy(accumulated), 2).numpy()
        if bias is not None:
            result += bias[None, :, None, None]
        metrics, region = error_record(result, data["reference_fp64"])
        assert metrics == record["metrics"] == golden["metrics"]
        assert (
            array_identity(result)
            == record["output_identity"]
            == golden["output_identity"]
        )
        np.testing.assert_array_equal(saved["region_error_squared"], region)
        saved.close()
        report["operators"].append(
            dict(
                capture=identity["capture"],
                layer=identity["layer"],
                source_values_checked=source_count,
                integer_values_checked=integer_count,
                header_bytes_checked=header_count,
                final_values_checked=result.size,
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
