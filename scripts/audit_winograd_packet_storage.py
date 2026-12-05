"""Independent original-code, packet and materialization replay.

Shares input loading and existing independent quantizer/transform audits only.
No new producer codec, directory, source packet or materializer is imported.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_spatial_digit_quality import encode_current
from audit_winograd_precision_control import encode_rows, transform
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from packet_storage_audit import check_banks, check_sources
from sparse_high_audit import split, transformed


ROOT = Path(__file__).resolve().parents[1]


def expected_inputs(data, weights, regional, precision):
    left, right = transform(data["patches"], weights)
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
        for k in ("source-regional", "source-post8", "source-post9", "source-post10")
    }
    scales = {k: [] for k in ("regional", "post-w8", "post-w9", *sources)}
    arrays = {}
    context = []
    for group, start in enumerate(range(0, weights.shape[1], 256)):
        codes, step, _, _ = encode_current(
            data["patches"][:, start : start + 256], "linear"
        )
        kernel, wstep, _, _ = encode_current(weights[:, start : start + 256], "linear")
        parent = next(
            r
            for r in regional["execution"]
            if r["group"] == group and r["source_mode"] == "none"
        )
        assert (
            array_identity(codes) == parent["source_code_identity"]
            and array_identity(kernel) == parent["weight_code_identity"]
        )
        raw, kernel_coefficients, _ = transformed(codes, kernel)
        raw = raw.astype(np.int32)
        sources["source-regional"].append((group, raw))
        native = (
            left[:, :, start : start + 256]
            .reshape(16, 4, len(codes), -1)
            .transpose(0, 2, 1, 3)
            .reshape(raw.shape)
        )
        context.append(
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
        for name, value in [("regional", wstep), ("source-regional", step)]:
            key = f"scale-{name}-g{group}"
            arrays[key] = value
            scales[name].append(key)
        lo, hi = split(kernel_coefficients)
        matrices = {
            "regional-low": lo.astype(np.int8),
            "regional-high": hi.astype(np.int8),
        }
        for bits in (8, 9):
            q, ws = encode_rows(right[:, start : start + 256].transpose(0, 2, 1), bits)
            q = q.transpose(0, 2, 1)
            parent = next(c for c in precision["cases"] if c["key"] == f"a8w{bits}")[
                "groups"
            ][group]
            assert array_identity(q) == parent["weight_codes"]
            key = f"scale-post-w{bits}-g{group}"
            arrays[key] = ws
            scales[f"post-w{bits}"].append(key)
            if bits == 8:
                matrices["post-w8"] = q.astype(np.int8)
            else:
                low, high = split(q)
                matrices.update(
                    {
                        "post-w9-low": low.astype(np.int8),
                        "post-w9-high": high.astype(np.int8),
                    }
                )
        for name, matrix in matrices.items():
            for plane in range(16):
                for first in range(0, len(weights), 128):
                    banks[name].append(
                        (
                            dict(group=group, plane=plane, output_start=first),
                            matrix[plane, :, first : first + 128],
                        )
                    )
        for bits in (8, 9, 10):
            q, ss = encode_rows(left[:, :, start : start + 256], bits)
            parent = next(c for c in precision["cases"] if c["key"] == f"a{bits}w8")[
                "groups"
            ][group]
            assert array_identity(q) == parent["source_codes"]
            name = f"source-post{bits}"
            sources[name].append((group, q))
            key = f"scale-{name}-g{group}"
            arrays[key] = ss
            scales[name].append(key)
    return banks, sources, scales, arrays, context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "packet_storage_audit.py",
            "audit_spatial_digit_quality.py",
            "audit_winograd_precision_control.py",
            "sparse_high_audit.py",
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    rp = ROOT / source["regional_report"]
    pp = ROOT / source["precision_report"]
    assert (
        digest(rp) == source["regional_report_sha256"]
        and digest(pp) == source["precision_report_sha256"]
    )
    regional = json.loads(rp.read_text())
    precision = json.loads(pp.read_text())
    assert regional["status"] == precision["status"] == "complete"
    work = ROOT / regional["source_report"]
    assert (
        digest(work)
        == regional["source_report_sha256"]
        == precision["source_report_sha256"]
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        original_bank_values_checked=0,
        original_source_values_checked=0,
    )
    save_report(args.output / "report.json", report)
    for identity, data, weight, bias in operators(ROOT, work):
        op = next(
            o
            for o in source["operators"]
            if o["capture"] == identity["capture"] and o["layer"] == identity["layer"]
        )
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
        for key, value in identity.items():
            assert op[key] == value
        for key in ("source_arrays_sha256", "weight_fp32_sha256", "bias_fp32_sha256"):
            assert op[key] == reg[key] == post[key]
        banks, sources, scales, arrays, context = expected_inputs(
            data, weight, reg, post
        )
        assert op["zero_context"] == context
        assert [r["kind"] for r in op["banks"]] == list(banks) and [
            r["kind"] for r in op["sources"]
        ] == list(sources)
        path = ROOT / op["arrays"]
        assert digest(path) == op["arrays_sha256"]
        with np.load(path, allow_pickle=False) as saved:
            allowed = {
                w["array"] for r in op["banks"] + op["sources"] for w in r["witnesses"]
            }
            assert set(saved.files) == allowed
            assert op["scale_allocations"] == {
                name: dict(
                    arrays=[
                        dict(key=k, identity=array_identity(arrays[k])) for k in keys
                    ],
                    bytes=sum(arrays[k].nbytes for k in keys),
                )
                for name, keys in scales.items()
            }
            for record in op["banks"]:
                key = record["kind"]
                assert record["stream_id"] == key
                report["original_bank_values_checked"] += check_banks(
                    banks[key], record, saved, array_identity
                )
            for record in op["sources"]:
                key = record["kind"]
                assert record["stream_id"] == key
                report["original_source_values_checked"] += check_sources(
                    sources[key], record, saved, array_identity
                )
        report["operators"].append(
            dict(
                capture=op["capture"],
                layer=op["layer"],
                bank_corpora_checked=5,
                source_corpora_checked=4,
            )
        )
        save_report(args.output / "report.json", report)
        print(f'audited {len(report["operators"])}: {op["layer"]}', flush=True)
    assert len(report["operators"]) == len(source["operators"])
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
