"""Matched lossless bank/source storage and one-bank materialization checks.

No receiving products are run. Every actual packet is decoded against its
original code values; existing parent code identities bind all quantizers.
Compact live dense storage, fixed10 sources and shared scales are controls.
"""

import argparse
from collections import Counter
import json
import hashlib
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
import int8_bank_packets as bank
import packet_stream as stream
import radix_source_packet as source_packet
from probe_spatial_affine_winograd import windows
from regional_int8_quantization import encode_rows
from spatial_affine_winograd import split_codes, transform_source, transform_weights
from winograd_precision_control import coefficients, encode as encode_post


ROOT = Path(__file__).resolve().parents[1]


def streams(packets, key, saved, witness_tags):
    tight = stream.encode(packets, alignment=1)
    aligned = stream.encode(packets, alignment=64)
    assert stream.decode(tight)[0] == stream.decode(aligned)[0] == packets
    witnesses = []
    seen = set()
    for index, (payload, tag) in enumerate(zip(packets, witness_tags)):
        if tag in seen:
            continue
        seen.add(tag)
        array = f"witness-{key}-{tag}"
        saved[array] = np.frombuffer(payload, np.uint8)
        witnesses.append(dict(packet_index=index, array=array))
    return dict(
        stream_id=key,
        witnesses=witnesses,
        tight_sha256=hashlib.sha256(tight).hexdigest(),
        tight=stream.read_inventory(tight),
        aligned64=stream.read_inventory(aligned),
        aligned64_sha256=hashlib.sha256(aligned).hexdigest(),
    )


def bank_corpus(matrices, key, saved):
    chosen = []
    dense = []
    records = []
    formats = Counter()
    values_checked = 0
    writes = 0
    peak = 0
    for identity, matrix in matrices:
        variants = bank.variants(matrix)
        for data in variants.values():
            np.testing.assert_array_equal(bank.decode(data), matrix)
            values_checked += matrix.size
        format = min(variants, key=lambda f: len(variants[f]))
        packet = variants[format]
        expanded, cost = bank.materialize(packet)
        np.testing.assert_array_equal(
            expanded[: matrix.shape[0], : matrix.shape[1]], matrix
        )
        assert (
            not expanded[matrix.shape[0] :].any()
            and not expanded[:, matrix.shape[1] :].any()
        )
        if np.any(matrix):
            writes += cost["single_write_materialization_lower_bound_bytes"]
            peak = max(
                peak,
                len(packet) + cost["live_decode_bytes"] + cost["physical_bank_bytes"],
            )
        chosen.append(packet)
        dense.append(variants["dense"])
        formats[format] += 1
        records.append(
            dict(
                **identity,
                shape=list(matrix.shape),
                identity=array_identity(matrix),
                expanded_identity=array_identity(expanded),
                nonzeros=int(np.count_nonzero(matrix)),
                variant_bytes={f: len(p) for f, p in variants.items()},
                selected=format,
            )
        )
    return dict(
        kind=key,
        banks=records,
        formats=dict(formats),
        variant_values_checked=values_checked,
        expand_into_dense_bank_write_lower_bound_bytes=writes,
        one_bank_decode_packet_and_live_scratch_bytes=peak,
        **streams(chosen, key, saved, [r["selected"] for r in records]),
        dense_live_control={
            "tight": stream.read_inventory(stream.encode(dense, alignment=1)),
            "aligned64": stream.read_inventory(stream.encode(dense, alignment=64)),
        },
    )


def source_corpus(groups, key, saved):
    packets = []
    fixed = []
    records = []
    formats = Counter()
    checked = values = high_values = low_rows = high_rows = zero = 0
    for group, wide in groups:
        first = len(packets)
        lo, hi = split_codes(wide.astype(np.int32))
        high_values += int(np.count_nonzero(hi))
        values += wide.size
        low_rows += int(np.any(lo != 0, axis=-1).sum())
        high_rows += int(np.any(hi != 0, axis=-1).sum())
        zero += int(np.all(wide == 0, axis=-1).sum())
        for vector in wide.reshape(-1, wide.shape[-1]):
            choices = {
                f: source_packet.encode(vector, format=f) for f in ("radix", "fixed10")
            }
            for payload in choices.values():
                np.testing.assert_array_equal(source_packet.decode(payload), vector)
                checked += len(vector)
            format = min(choices, key=lambda f: len(choices[f]))
            packets.append(choices[format])
            fixed.append(choices["fixed10"])
            formats[format] += 1
        records.append(
            dict(
                group=group,
                shape=list(wide.shape),
                identity=array_identity(wide),
                first_packet=first,
                packets=len(packets) - first,
            )
        )
    return dict(
        kind=key,
        groups=records,
        values=values,
        high_nonzero_values=high_values,
        low_nonzero_vectors=low_rows,
        high_nonzero_vectors=high_rows,
        zero_vectors=zero,
        one_traversal_digit_carrier_bytes=256 * (low_rows + high_rows),
        variant_values_checked=checked,
        formats=dict(formats),
        **streams(packets, key, saved, [str(p[0]) for p in packets]),
        fixed10_control={
            "tight": stream.read_inventory(stream.encode(fixed, alignment=1)),
            "aligned64": stream.read_inventory(stream.encode(fixed, alignment=64)),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regional", type=Path, required=True)
    parser.add_argument("--precision", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "int8_bank_packets.py",
            "packet_stream.py",
            "radix_source_packet.py",
            "frozen_spatial_inputs.py",
            "regional_int8_quantization.py",
            "probe_spatial_affine_winograd.py",
            "spatial_affine_winograd.py",
            "winograd_precision_control.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    regional = json.loads(args.regional.read_text())
    precision = json.loads(args.precision.read_text())
    assert regional["status"] == precision["status"] == "complete"
    work = ROOT / regional["source_report"]
    assert (
        digest(work)
        == regional["source_report_sha256"]
        == precision["source_report_sha256"]
    )
    assert precision["regional_report_sha256"] == digest(args.regional)
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        regional_report=str(args.regional.resolve().relative_to(ROOT)),
        regional_report_sha256=digest(args.regional),
        precision_report=str(args.precision.resolve().relative_to(ROOT)),
        precision_report_sha256=digest(args.precision),
        operators=[],
        limitations=[
            "Lossless representations on reused frozen code values; no changed-network or new quantization-quality result",
            "Full streams and scales are hash-bound and independently regenerated; only representative packet bytes are retained to avoid duplicating model/operand datasets",
            "Cold independent read bounds and perfect-cache union are different models, not measured traffic",
            "Dense-bank write counts apply only to expansion into argument SRAM; compressed-resident inline loaders are a separate design with decoder and logical-delivery obligations",
            "Source packet inventory is one traversal without N-panel/digit replay and is not compulsory array input traffic",
            "Regional source quantization is consumer-region-dependent; overlapping native pixels do not imply shared encoded values",
        ],
    )
    save_report(args.output / "report.json", report)
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work)):
        reg = next(
            o
            for o in regional["operators"]
            if o["capture"] == identity["capture"] and o["layer"] == identity["layer"]
        )
        post = next(
            o
            for o in precision["operators"]
            if o["capture"] == identity["capture"] and o["layer"] == identity["layer"]
        )
        for key in ("source_arrays_sha256", "weight_fp32_sha256", "bias_fp32_sha256"):
            assert identity[key] == reg[key] == post[key]
        left, right = coefficients(data["patches"], weight)
        banks = {
            k: []
            for k in (
                "regional-low",
                "regional-high",
                "post-w8",
                "post-w9-low",
                "post-w9-high",
            )
        }
        sources = {
            k: []
            for k in (
                "source-regional",
                "source-post8",
                "source-post9",
                "source-post10",
            )
        }
        saved = {}
        scale_values = {}
        scales = {k: [] for k in ("regional", "post-w8", "post-w9", *sources)}
        zero_context = []
        for group, start in enumerate(range(0, weight.shape[1], 256)):
            a = encode_rows(data["patches"][:, start : start + 256], "linear")
            w = encode_rows(weight[:, start : start + 256], "linear")
            old = next(
                r
                for r in reg["execution"]
                if r["group"] == group and r["source_mode"] == "none"
            )
            assert (
                array_identity(a.codes) == old["source_code_identity"]
                and array_identity(w.codes) == old["weight_code_identity"]
            )
            raw = transform_source(windows(a.codes))
            sources["source-regional"].append((group, raw))
            native = (
                left[:, :, start : start + 256]
                .reshape(16, 4, len(a.codes), -1)
                .transpose(0, 2, 1, 3)
                .reshape(raw.shape)
            )
            zero_context.append(
                dict(
                    group=group,
                    regional_zero_rows_where_native_fp32_nonzero=int(
                        (np.all(raw == 0, -1) & np.any(native != 0, -1)).sum()
                    ),
                    regional_nonzero_rows_where_native_fp32_zero=int(
                        (np.any(raw != 0, -1) & np.all(native == 0, -1)).sum()
                    ),
                    native_fp32_zero_rows=int(np.all(native == 0, -1).sum()),
                )
            )
            for name, steps in [("source-regional", a.steps), ("regional", w.steps)]:
                key = f"scale-{name}-g{group}"
                scale_values[key] = steps
                scales[name].append(key)
            transformed = transform_weights(w.codes, factor_endpoints=True)
            lo, hi = split_codes(transformed)
            matrices = {"regional-low": lo, "regional-high": hi}
            for bits in (8, 9):
                encoded = encode_post(
                    right[:, start : start + 256].transpose(0, 2, 1), bits
                )
                codes = encoded.codes.transpose(0, 2, 1)
                oldcase = next(c for c in post["cases"] if c["key"] == f"a8w{bits}")[
                    "groups"
                ][group]
                assert array_identity(codes) == oldcase["weight_codes"]
                key = f"scale-post-w{bits}-g{group}"
                scale_values[key] = encoded.steps
                scales[f"post-w{bits}"].append(key)
                if bits == 8:
                    matrices["post-w8"] = codes.astype(np.int8)
                else:
                    low, high = split_codes(codes)
                    matrices.update({"post-w9-low": low, "post-w9-high": high})
            for name, matrix in matrices.items():
                for plane in range(16):
                    for first in range(0, len(weight), 128):
                        banks[name].append(
                            (
                                dict(group=group, plane=plane, output_start=first),
                                matrix[plane, :, first : first + 128],
                            )
                        )
            for bits in (8, 9, 10):
                encoded = encode_post(left[:, :, start : start + 256], bits)
                oldcase = next(c for c in post["cases"] if c["key"] == f"a{bits}w8")[
                    "groups"
                ][group]
                assert array_identity(encoded.codes) == oldcase["source_codes"]
                name = f"source-post{bits}"
                sources[name].append((group, encoded.codes))
                key = f"scale-{name}-g{group}"
                scale_values[key] = encoded.steps
                scales[name].append(key)
        bank_records = [bank_corpus(v, k, saved) for k, v in banks.items()]
        source_records = [source_corpus(v, k, saved) for k, v in sources.items()]
        target = args.output / f"operator{index:03d}.npz"
        np.savez_compressed(target, **saved)
        report["operators"].append(
            dict(
                **identity,
                banks=bank_records,
                sources=source_records,
                zero_context=zero_context,
                scale_allocations={
                    name: dict(
                        arrays=[
                            dict(key=k, identity=array_identity(scale_values[k]))
                            for k in keys
                        ],
                        bytes=sum(scale_values[k].nbytes for k in keys),
                    )
                    for name, keys in scales.items()
                },
                arrays=str(target.relative_to(ROOT)),
                arrays_sha256=digest(target),
            )
        )
        save_report(args.output / "report.json", report)
        print(
            f'operator {index}: {identity["layer"]}, matched packets verified',
            flush=True,
        )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
