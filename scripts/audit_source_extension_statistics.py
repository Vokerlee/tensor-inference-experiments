"""Independently verify source-format bytes and statistics, without receivers."""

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
from audit_post_affine_control import zero_point_rows
from experiment_evidence import save_report, source_provenance
from projection_fp8 import quantize
from projection_probe_data import arrays
from winograd_error_observer import subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "audit_post_affine_control.py",
    "projection_fp8.py",
    "projection_probe_data.py",
    "winograd_precision_control.py",
    "winograd_error_observer.py",
    "winograd_reference.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def headers(codes, steps, payload, *, sparse):
    raw = payload.tobytes()
    offset = 0
    bitmap = 0
    low = (codes & 255).astype(np.uint8)
    for row, q in enumerate(codes.reshape(-1, codes.shape[-1])):
        if offset + 5 > len(raw):
            raise ValueError("truncated scale/marker")
        scale, marker = struct.unpack_from("<fB", raw, offset)
        offset += 5
        if np.float32(scale).view(np.uint32) != steps.flat[row].view(np.uint32):
            raise ValueError("scale mismatch")
        k = len(q)
        if marker < 32:
            if sparse and marker > 8:
                raise ValueError("excess sparse degree")
            if not sparse and marker > min(31, (k + 7) // 8):
                raise ValueError("noncanonical long list")
            positions = list(raw[offset : offset + marker])
            offset += marker
            if (
                len(positions) != marker
                or positions != sorted(set(positions))
                or any(p >= k for p in positions)
            ):
                raise ValueError("bad index list")
            actual = np.zeros(k, bool)
            actual[positions] = True
        elif marker == 32 and not sparse:
            length = (k + 7) // 8
            body = raw[offset : offset + length]
            offset += length
            if len(body) != length:
                raise ValueError("truncated bitmap")
            bits = np.unpackbits(np.frombuffer(body, np.uint8), bitorder="little")
            if np.any(bits[k:]):
                raise ValueError("bitmap tail is nonzero")
            actual = bits[:k].astype(bool)
            if actual.sum() <= min(31, length):
                raise ValueError("noncanonical bitmap")
            bitmap += 1
        else:
            raise ValueError("invalid marker")
        np.testing.assert_array_equal(actual, (q < -128) | (q > 127))
        left = low.reshape(-1, k)[row].view(np.int8).astype(np.int32)
        if np.any(actual & (left == 0)):
            raise ValueError("excluded endpoint")
        restored = left + np.where(actual, np.where(left < 0, 256, -256), 0)
        np.testing.assert_array_equal(restored, q)
    if offset != len(raw):
        raise ValueError("trailing header bytes")
    return hashlib.sha256(low.tobytes()).hexdigest(), bitmap


def audit_group(values, record, saved, g):
    assert array_identity(values) == record["source_identity"]
    a8, a9 = encode(values, 8), encode(values, 9)
    degree = np.count_nonzero((a9.codes < -128) | (a9.codes > 127), axis=-1).astype(
        np.uint16
    )
    selected = (degree > 0) & (degree <= 8)
    q8, q9 = a8.codes, a9.codes
    qs = np.where(selected[..., None], q9, q8).astype(np.int32)
    ss = np.where(selected, a9.steps, a8.steps).astype(np.float32)
    qz, sz, cz, _ = zero_point_rows(values)
    fp8, sfp, _ = quantize(torch.from_numpy(values))
    representations = {
        "symmetric8": (q8, a8.steps),
        "symmetric9": (q9, a9.steps),
        "adaptive9-s8": (qs, ss),
        "zero-point8": (qz, sz),
    }
    for name, (q, step) in representations.items():
        assert array_identity(q) == record["source_code_identities"][name]
        assert array_identity(step) == record["source_step_identities"][name]
    assert (
        array_identity(sfp.numpy()) == record["source_step_identities"]["fp8-e4m3-pot"]
    )
    reconstructed = {
        name: q.astype(np.float64) * step[..., None]
        for name, (q, step) in representations.items()
    }
    reconstructed["zero-point8"] = (qz.astype(np.float64) + cz[..., None]) * sz[
        ..., None
    ]
    reconstructed["fp8-e4m3-pot"] = fp8.float().numpy().astype(np.float64)
    energy = np.square(values.astype(np.float64)).sum(axis=-1)
    np.testing.assert_array_equal(energy, saved[f"g{g}_reference_squared_energy"])
    assert float(energy.sum()) == record["reference_squared_energy"]
    for name, x in reconstructed.items():
        error = np.square(x - values.astype(np.float64)).sum(axis=-1)
        np.testing.assert_array_equal(error, saved[f"g{g}_{name}_error_squared"])
        expected = dict(
            sum_squared_error=float(error.sum()),
            relative_l2=(
                float(np.sqrt(error.sum() / energy.sum())) if energy.sum() else None
            ),
        )
        assert expected == record["ideal_source_errors"][name]
    np.testing.assert_array_equal(degree, saved[f"g{g}_fine_degree"])
    np.testing.assert_array_equal(selected, saved[f"g{g}_selected_fine"])
    full = saved[f"g{g}_symmetric9_headers"]
    sparse = saved[f"g{g}_adaptive9-s8_headers"]
    fullsha, bitmaps = headers(q9, a9.steps, full, sparse=False)
    sparsesha, _ = headers(qs, ss, sparse, sparse=True)
    assert (
        fullsha == record["actual_full9_low_sha256"]
        and sparsesha == record["actual_s8_low_sha256"]
    )
    rows = a9.steps.size
    k = values.shape[-1]
    active = np.any(values != 0, axis=-1)
    expected = dict(
        source_rows=rows,
        source_values=values.size,
        active_rows=int(active.sum()),
        source_fp32_bytes=values.nbytes,
        source_bf16_exact_values=int(
            np.count_nonzero((values.view(np.uint32) & 65535) == 0)
        ),
        nonnegative_active_rows=int(
            np.count_nonzero(active & np.all(values >= 0, axis=-1))
        ),
        nonpositive_active_rows=int(
            np.count_nonzero(active & np.all(values <= 0, axis=-1))
        ),
        selected_fine_rows=int(selected.sum()),
        full9_overflow_values=int(degree.sum()),
        full9_degree_histogram=np.bincount(degree.ravel(), minlength=257).tolist(),
        full9_bitmap_rows=bitmaps,
        full9_index_rows=rows - bitmaps,
        full9_header_bytes=full.size,
        s8_header_bytes=sparse.size,
        source_low_payload_bytes=values.size,
        logical_uniform_native9_payload_and_scale_bytes=rows * ((9 * k + 7) // 8 + 4),
        logical_mixed_native8_9_payload_scale_mode_bytes=int(
            np.where(degree > 0, (9 * k + 7) // 8, k).sum() + 5 * rows
        ),
        logical_symmetric8_payload_and_scale_bytes=values.size + 4 * rows,
        logical_zero_point8_payload_and_scale_z_bytes=values.size + 5 * rows,
        logical_fp8_payload_and_fp32_scale_bytes=values.size + 4 * rows,
        projected_full9_active_encoding_visits=int(active.sum()) * k,
        projected_s8_active_encoding_visits=(
            int(active.sum()) + int((active & ~selected).sum())
        )
        * k,
        projected_s8_failed_trial_extra_visits=int((active & ~selected).sum()) * k,
    )
    for key, value in expected.items():
        assert record[key] == value, key
    return values.size, full.size + sparse.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    native = json.loads(args.source.read_text())
    assert native["status"] == "complete"
    for key in ["sana", "ltx_capture"]:
        assert digest(ROOT / native[key + "_report"]) == native[key + "_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        entries=[],
        limitations=[
            "No new observer or packet/parser imported. Independent byte decoding, scalar zero-point8 and source/error/cost reconstruction. Old symmetric/FP8 quantizers and FP32 F2 conventions remain shared.",
            "Only recorded source encodings and ledgers are checked, not receiving/task quality, hardware timing, area, energy or novelty.",
        ],
    )
    for i, entry in enumerate(native["entries"]):
        path = ROOT / entry["source_arrays"]
        assert digest(path) == entry["source_arrays_sha256"]
        if entry["family"] == "sana-dc-ae-post-f2":
            with np.load(path, allow_pickle=False) as data:
                source = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
            grouped = [
                source[:, :, s : s + 256] for s in range(0, source.shape[-1], 256)
            ]
        else:
            # Use the established capture loader to verify all declared shards.
            parent = json.loads((ROOT / native["ltx_capture_report"]).read_text())
            call = next(
                c
                for c in parent["calls"]
                if all(
                    c[k] == entry[k]
                    for k in ["step", "block", "operation", "checkpoint_key"]
                )
            )
            source = arrays((ROOT / native["ltx_capture_report"]).parent, call)[
                "source_rows"
            ]
            grouped = [source.reshape(source.shape[0], -1, 256)]
        arraypath = ROOT / entry["arrays"]
        assert digest(arraypath) == entry["arrays_sha256"]
        total = bytecount = 0
        with np.load(arraypath, allow_pickle=False) as saved:
            assert len(grouped) == len(entry["groups"])
            for g, (value, record) in enumerate(
                zip(grouped, entry["groups"], strict=True)
            ):
                n, b = audit_group(value, record, saved, g)
                total += n
                bytecount += b
        report["entries"].append(
            dict(
                family=entry["family"],
                source_values_checked=total,
                header_bytes_checked=bytecount,
                passed=True,
            )
        )
        if (i + 1) % 24 == 0:
            print(json.dumps(dict(entries=i + 1, passed=True)), flush=True)
    assert len(report["entries"]) == 336
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
