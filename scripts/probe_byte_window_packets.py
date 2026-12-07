"""Measure actual lossless packets and memory beats on pinned current sources.

No weights, model downloads, receiving GEMMs or persistent activation packets.
All code/scale/offset words roundtrip. Stream-coalesced and independently
row-aligned byte layouts are materialized, not inferred from logical bitwidth.
Memory beat sizes are declared scenarios, not known target SRAM transactions.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_affine9_byte_windows import contexts
from byte_window_histogram import histogram, choose
from byte_window_packet import encode, encode_uniform, decode, reframe
from experiment_evidence import source_provenance, save_report
from frozen_affine9_sources import sana_sources, ltx_sources
from probe_affine9_byte_windows import SOURCES as ORIGINAL_SOURCES

ROOT = Path(__file__).resolve().parents[1]
LIMITS = (0, 1, 2, 4, 8, 16, 32, 64)
BEATS = (64, 128, 256)


def same_words(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def offset_metadata(chunk, source, valid_k):
    """Independent replay of the existing valid-lane mean's exact FP32 order."""
    inverse = np.float32(1 / valid_k)
    mean = chunk[..., :valid_k].sum(-1, dtype=np.float32) * inverse
    code_mean = (
        source.codes[..., :valid_k].sum(-1, dtype=np.int32).astype(np.float32) * inverse
    )
    code_mean -= np.float32(128)
    return mean - code_mean * source.steps


def verify_packet(packet, codes, z, steps, offset, *, alignment=1):
    decoded = decode(packet.payload, row_alignment=alignment)
    for actual, expected in (
        (decoded.codes, codes),
        (decoded.zero_point, z),
        (decoded.steps, steps),
    ):
        same_words(actual, expected)
    if offset is not None:
        same_words(decoded.offset, offset)
    else:
        assert decoded.offset is None


def packet_record(packet, codes, z, steps, offset, *, full_alignment_check):
    verify_packet(packet, codes, z, steps, offset)
    result = dict(
        encoded_bytes=len(packet.payload),
        packet_sha256=hashlib.sha256(packet.payload).hexdigest(),
        compact_row_bytes=list(packet.row_bytes),
        statistics=packet.statistics,
        row_aligned_bytes={},
        stream_beats={},
        row_aligned_beats={},
    )
    for beat in BEATS:
        framed = reframe(packet, beat)
        if full_alignment_check:
            verify_packet(framed, codes, z, steps, offset, alignment=beat)
        result["row_aligned_bytes"][str(beat)] = len(framed.payload)
        result["stream_beats"][str(beat)] = (len(packet.payload) + beat - 1) // beat
        result["row_aligned_beats"][str(beat)] = len(framed.payload) // beat
    return result


def accumulate(total, record, *, panels):
    for key in ("encoded_bytes",):
        total[key] = total.get(key, 0) + record[key]
    for name in (
        "row_aligned_bytes",
        "stream_beats",
        "row_aligned_beats",
        "statistics",
    ):
        target = total.setdefault(name, {})
        for key, value in record[name].items():
            target[key] = target.get(key, 0) + value
    for layout in ("stream", "row_aligned"):
        target = total.setdefault(layout + "_arg_read_beats", {})
        for key, value in record[layout + "_beats"].items():
            target[key] = target.get(key, 0) + value * panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = tuple(
        dict.fromkeys(
            (
                Path(__file__).name,
                "byte_window_packet.py",
                "integer_bitstream.py",
                "byte_window_selection.py",
                "byte_window_histogram.py",
                "audit_affine9_byte_windows.py",
                *ORIGINAL_SOURCES,
            )
        )
    )
    provenance = source_provenance(ROOT, sources)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    readers = (
        sana_sources(
            ROOT,
            ROOT / "results/sana-projection-capture-20261202",
            ROOT / "results/fused-center-sana-receivers-20261208/report.json",
        ),
        ltx_sources(
            ROOT,
            ROOT / "results/high-fifo-real-receiver-20261207/report.json",
            ROOT / "results/ltx-portable-native-projections-v2-20261202",
            ROOT / "results/fused-center-ltx-receivers-20261208/report.json",
        ),
    )
    report = dict(
        status="running",
        **provenance,
        scope=__doc__,
        groups={},
        calls=[],
        contexts=0,
        compact_packets=0,
        code_words_roundtripped=0,
        limitations=[
            "Functional serializer/decoder, not a synthesized formatter, physical bank map or energy/timing model.",
            "Lossless relative to the existing affine9 grid, not the original BF16 activations.",
            "Ordinary header8 versus uniform6 bytes; floating modes add4 bytes. Sparse bitmaps compete with indices rather than being excluded.",
            "A row-alignment contract is supplied externally; no hidden row-offset table or free alignment is credited.",
            "ARG reads assume source reuse across N panels without a free decoded-tile cache. GENERAL BF16 preservation and other consumers need a separate placement contract.",
            "All compact packets roundtrip; aligned packets for uniform and header8 additionally roundtrip in every context.",
        ],
    )
    details = args.output / "contexts.jsonl.gz"
    with gzip.open(details, "wt") as stream:
        for reader in readers:
            for tags, values, previous in reader:
                call = dict(**tags, outputs=[])
                for arithmetic, mode in (
                    ("reference", "a9"),
                    ("fp32", "a9-fp32-valid-mean"),
                ):
                    old = next(o for o in previous["outputs"] if o["mode"] == mode)
                    panels = (old["output_shape"][1] + 127) // 128
                    fingerprint, offset_hash = hashlib.sha256(), hashlib.sha256()
                    key = f"{tags['network']}/{tags['operation']}/{arithmetic}"
                    group = report["groups"].setdefault(
                        key,
                        dict(
                            source_rows=0,
                            source_values=0,
                            output_panels=panels,
                            controls={},
                        ),
                    )
                    for index, (source, m, k) in enumerate(
                        contexts(values, arithmetic)
                    ):
                        for item in (source.codes, source.steps, source.centers):
                            fingerprint.update(np.ascontiguousarray(item).tobytes())
                        codes, z, steps = (
                            source.codes[0, :m, :k],
                            -source.centers[0, :m].astype(np.int32),
                            source.steps[0, :m],
                        )
                        offset = None
                        if arithmetic == "fp32":
                            groups = (values.shape[1] + 255) // 256
                            first_m, first_k = (
                                (index // groups) * 128,
                                (index % groups) * 256,
                            )
                            chunk = np.zeros(source.codes.shape, np.float32)
                            chunk[0, :m, :k] = values[
                                first_m : first_m + m, first_k : first_k + k
                            ]
                            full_offset = offset_metadata(chunk, source, k)
                            offset_hash.update(full_offset.tobytes())
                            offset = full_offset[0, :m]
                        prefix, _, _ = histogram(codes)
                        record = dict(
                            call=len(report["calls"]),
                            context=index,
                            group=key,
                            valid_m=m,
                            valid_k=k,
                            source_codes=array_identity(codes),
                            controls={},
                        )
                        for family in ("uniform", "binary", "header"):
                            for limit in (None,) if family == "uniform" else LIMITS:
                                label = (
                                    "uniform"
                                    if family == "uniform"
                                    else f"{family}/limit{limit}"
                                )
                                packet = (
                                    encode_uniform(codes, z, steps, offset=offset)
                                    if family == "uniform"
                                    else encode(
                                        codes,
                                        z,
                                        steps,
                                        limit=limit,
                                        family=family,
                                        offset=offset,
                                    )
                                )
                                result = packet_record(
                                    packet,
                                    codes,
                                    z,
                                    steps,
                                    offset,
                                    full_alignment_check=family == "uniform"
                                    or (family == "header" and limit == 8),
                                )
                                if family != "uniform":
                                    independent = choose(
                                        prefix,
                                        z,
                                        limit=limit,
                                        family=family,
                                        floating=offset is not None,
                                    )
                                    for actual, expected in (
                                        ("dense_high_rows", "high_vectors"),
                                        ("sparse_weight_rows", "sparse_weight_rows"),
                                        (
                                            "signed_sparse_weight_rows",
                                            "negative_sparse_weight_rows",
                                        ),
                                    ):
                                        assert (
                                            packet.statistics[actual]
                                            == independent[expected]
                                        )
                                    result["service"] = independent
                                record["controls"][label] = result
                                accumulate(
                                    group["controls"].setdefault(label, {}),
                                    result,
                                    panels=panels,
                                )
                                report["compact_packets"] += 1
                                report["code_words_roundtripped"] += codes.size
                        stream.write(
                            json.dumps(record, separators=(",", ":"), allow_nan=False)
                            + "\n"
                        )
                        report["contexts"] += 1
                        group["source_rows"] += m
                        group["source_values"] += m * k
                    assert fingerprint.hexdigest() == old["source_grid_sha256"]
                    if arithmetic == "fp32":
                        assert offset_hash.hexdigest() == old["offset_metadata_sha256"]
                    call["outputs"].append(
                        dict(
                            arithmetic=arithmetic,
                            source_grid_sha256=fingerprint.hexdigest(),
                            offset_metadata_sha256=offset_hash.hexdigest()
                            if arithmetic == "fp32"
                            else None,
                        )
                    )
                report["calls"].append(call)
                save_report(args.output / "report.json", report)
                print("SOURCE_PACKETS", len(report["calls"]), flush=True)
    assert len(report["calls"]) == 68 and report["contexts"] == 3264
    report.update(
        status="complete",
        details=details.name,
        details_sha256=digest(details),
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
