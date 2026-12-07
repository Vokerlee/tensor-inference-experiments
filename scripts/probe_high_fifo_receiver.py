"""Validate exact HIGH references against real pinned LTX weight tiles.

Predeclared first N128 output panel, all 256 native rows and full K, for twelve
captured projection inputs. Extra dense integer/FP64 products are offline
validation only. No timing is interpreted as accelerator performance.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_bounded_ltx_refinement import direct_sources, containing
from bounded_bf16_parameters import Parameters
from bounded_projection_refinement import weight_bank
from experiment_evidence import (
    complete_report,
    local_checkpoint,
    save_report,
    source_provenance,
)
from high_fifo_reference import multiply
from probe_bounded_ltx_refinement import metrics, verify_weight_capture
from unsigned_affine9 import encode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "high_fifo_reference.py",
    "binary_high_state.py",
    "unsigned_affine9.py",
    "post_affine_control.py",
    "producer_affine_quant.py",
    "bounded_bf16_parameters.py",
    "bounded_projection_refinement.py",
    "probe_bounded_ltx_refinement.py",
    "audit_bounded_ltx_refinement.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
)
LIMITS = (0, 1, 2, 4)


def checked_weight_panel(reader, tensor, expected):
    checksum = hashlib.sha256()
    selected = None
    blocks = []
    for first in range(0, tensor.shape[0], 128):
        value, raw_hash = reader.rows(tensor, first, 128)
        checksum.update(memoryview(value).cast("B"))
        blocks.append(dict(first=first, bf16_sha256=raw_hash))
        if first == 0:
            selected = value
    identity = dict(dtype="<f4", shape=list(tensor.shape), sha256=checksum.hexdigest())
    if identity != expected:
        raise ValueError(
            "full selected weight tensor differs from historical provenance"
        )
    return selected, dict(
        identity=identity, all_payload_blocks=blocks, full_tensor_verified=True
    )


def evaluate(values, weights, bias):
    batch, rows, width = values.shape
    if (
        (batch, rows) != (2, 128)
        or weights.shape != (128, width)
        or bias.shape != (128,)
    ):
        raise ValueError(
            "predeclared full native rows and first N128 weight panel required"
        )
    outputs = {
        (limit, reuse): np.zeros((batch, rows, 128), np.float32)
        for limit in LIMITS
        for reuse in (False, True)
    }
    reference = (
        values.reshape(-1, width).astype(np.float64) @ weights.astype(np.float64).T
    )
    reference += bias.astype(np.float64)[None]
    reference = reference.reshape(batch, rows, 128)
    contexts = []
    for group in range(width // 256):
        bank, weight_steps = weight_bank(weights[:, group * 256 : (group + 1) * 256])
        bank = bank[0]
        assert np.any(bank), "this screen counts active banks"
        independent_steps = containing(
            np.abs(weights[:, group * 256 : (group + 1) * 256]).max(-1), 127
        )
        np.testing.assert_array_equal(weight_steps, independent_steps)
        independent_codes = np.rint(
            weights[:, group * 256 : (group + 1) * 256] / independent_steps[:, None]
        ).astype(np.int32)
        np.testing.assert_array_equal(bank.astype(np.int32), independent_codes.T)
        for b in range(batch):
            chunk = values[b : b + 1, :, group * 256 : (group + 1) * 256].copy()
            source = encode(chunk)
            independent = direct_sources(chunk)["uniform-affine9-unsigned"]
            for actual, expected in zip(
                (source.codes, source.steps, source.centers), independent, strict=True
            ):
                np.testing.assert_array_equal(actual, expected)
            oracle = (
                independent[0][0].astype(np.int64) + independent[2][0, :, None]
            ) @ bank.astype(np.int64)
            oracle_source_scaled = np.multiply(
                oracle.astype(np.float32), independent[1][0, :, None], dtype=np.float32
            )
            oracle_scaled = np.multiply(
                oracle_source_scaled, independent_steps[None], dtype=np.float32
            )
            variants = []
            for limit in LIMITS:
                for reuse in (False, True):
                    replay = multiply(source, bank, degree_limit=limit, reuse=reuse)
                    np.testing.assert_array_equal(replay.integer, oracle)
                    source_scaled = np.multiply(
                        replay.integer.astype(np.float32),
                        source.steps[0, :, None],
                        dtype=np.float32,
                    )
                    scaled = np.multiply(
                        source_scaled, weight_steps[None], dtype=np.float32
                    )
                    np.testing.assert_array_equal(
                        source_scaled.view(np.uint32),
                        oracle_source_scaled.view(np.uint32),
                    )
                    np.testing.assert_array_equal(
                        scaled.view(np.uint32), oracle_scaled.view(np.uint32)
                    )
                    np.add(
                        outputs[limit, reuse][b], scaled, out=outputs[limit, reuse][b]
                    )
                    variants.append(
                        dict(
                            degree_limit=limit,
                            reuse=reuse,
                            work=replay.work,
                            references=replay.plan.references.tolist()
                            if reuse
                            else None,
                        )
                    )
            contexts.append(
                dict(
                    batch=b,
                    k_group=group,
                    source_codes=array_identity(source.codes),
                    source_steps=array_identity(source.steps),
                    source_centers=array_identity(source.centers),
                    weight_codes=array_identity(bank),
                    weight_steps=array_identity(weight_steps),
                    integer_oracle=array_identity(oracle.astype(np.int32)),
                    source_scaled_oracle=array_identity(oracle_source_scaled),
                    weight_scaled_oracle=array_identity(oracle_scaled),
                    variants=variants,
                )
            )
    final = []
    expected = None
    for (limit, reuse), output in outputs.items():
        np.add(output, bias[None, None], out=output)
        if expected is None:
            expected = output.copy()
        np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))
        total = {}
        for context in contexts:
            variant = next(
                v
                for v in context["variants"]
                if v["degree_limit"] == limit and v["reuse"] == reuse
            )
            for name, value in variant["work"].items():
                if name == "degree_limit":
                    continue
                total[name] = total.get(name, 0) + int(value)
        final.append(
            dict(
                degree_limit=limit,
                reuse=reuse,
                work=total,
                final_fp32_identity=array_identity(output),
                all_integer_and_scaled_words_exact=True,
                error_vs_native_weight_fp64_reference=metrics(
                    output.reshape(-1, 128), reference.reshape(-1, 128)
                ),
            )
        )
    return dict(
        contexts=contexts,
        outputs=final,
        reference_identity=array_identity(reference),
        source_values=int(values.size),
        unique_context_integer_words=len(contexts) * 128 * 128,
        compared_integer_words_across_variants=len(contexts) * 128 * 128 * 8,
        unique_final_fp32_words=int(expected.size),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", nargs="+", type=Path, required=True)
    parser.add_argument("--native-parent", type=Path, required=True)
    parser.add_argument("--weight-provenance", type=Path, required=True)
    parser.add_argument("--weight-capture", type=Path, required=True)
    parser.add_argument("--reference-service", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    native = complete_report(args.native_parent)
    historical = json.loads(args.weight_provenance.read_text())
    assert historical["status"] == "complete"
    weight_capture = verify_weight_capture(args.weight_capture, native, historical)
    old_weights = {row["checkpoint_key"]: row for row in historical["weights"]}
    checkpoint = local_checkpoint(native["repository"], native["revision"])
    reader = Parameters(
        checkpoint / "transformer",
        index_sha256=native["checkpoint_files_sha256"][
            "transformer/diffusion_pytorch_model.safetensors.index.json"
        ],
    )
    services = {}
    for directory in args.reference_service:
        data = complete_report(directory)
        assert data["reference_only"] and data["degree_limit"] not in services
        services[data["degree_limit"]] = {
            (row["step"], row["block"], row["operation"]): row
            for row in data["entries"]
        }
    assert set(services) == set(LIMITS)
    captured = {}
    parents = []
    for directory in args.capture:
        parent = complete_report(directory)
        assert parent["parent_report_sha256"] == digest(
            args.native_parent / "report.json"
        )
        parents.append(
            dict(
                directory=str(directory),
                report_sha256=digest(directory / "report.json"),
            )
        )
        for call in parent["calls"]:
            key = (call["step"], call["block"], call["operation"])
            assert key not in captured and call["anchors_match_bytes"]
            captured[key] = (directory, call)
    expected_calls = {
        (step, block, operation)
        for step in (0, 49)
        for block in (0, 23, 47)
        for operation in ("self_attention_out", "ffn_last")
    }
    assert set(captured) == expected_calls
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        captures=parents,
        weight_capture_identity=weight_capture,
        weight_provenance_sha256=digest(args.weight_provenance),
        output_panel=[0, 128],
        calls=[],
        weights=[],
        limitations=[
            "All native rows and full K, but only the first128 output columns per projection. No complete generated-output or task accuracy measurement.",
            "Whole selected weight tensors are newly hashed against historical native identities; only selected bias slices are read/hashed. No new whole-shard or full-bias integrity claim.",
            "Native FP64 reference uses original BF16 operands/weights; differences include both W8 and affine9 quantization. No independent calibration is fitted here.",
            "All dense integer and FP64 comparator products are offline validation, never runtime policy work. No target cycles, energy, physical FIFO lifetime or port behavior is measured by this numerical reference.",
        ],
    )
    target = args.output / "report.json"
    for block in (0, 23, 47):
        for operation in ("self_attention_out", "ffn_last"):
            metadata = next(
                w
                for w in native["weights"]
                if w["block"] == block and w["operation"] == operation
            )
            key = metadata["checkpoint_key"]
            tensor = reader.tensor(key, shape=tuple(metadata["shape"]))
            weights, weight_evidence = checked_weight_panel(
                reader, tensor, old_weights[key]["native_weight_identity"]
            )
            bias_tensor = reader.tensor(metadata["bias_key"], shape=(4096,))
            bias, bias_hash = reader.rows(bias_tensor, 0, 128)
            report["weights"].append(
                dict(
                    block=block,
                    operation=operation,
                    checkpoint_key=key,
                    selected_columns=[0, 128],
                    **weight_evidence,
                    header_sha256=tensor.header_sha256,
                    selected_bias_bf16_sha256=bias_hash,
                    shard_payload_hash_newly_verified=False,
                )
            )
            for step in (0, 49):
                directory, call = captured[step, block, operation]
                path = directory / call["arrays"]
                assert digest(path) == call["arrays_sha256"]
                with np.load(path) as arrays:
                    bits = arrays["bf16_bits"]
                    assert array_identity(bits) == call["bf16_bits_identity"]
                    values = (bits.astype(np.uint32) << 16).view(np.float32)
                    del bits
                result = evaluate(values, weights, bias)
                for output in result["outputs"]:
                    entry = services[output["degree_limit"]][step, block, operation]
                    previous = next(s for s in entry["summaries"] if s["tile"] == 128)
                    statistics = previous["totals"][
                        "live" if output["reuse"] else "direct"
                    ]
                    work = output["work"]
                    assert (
                        work["low_array_vectors"] + work["high_array_vectors"]
                        == statistics["array_jobs"]
                    )
                    assert (
                        work["sparse_weight_row_updates"]
                        == statistics["sparse_update_jobs"]
                    )
                report["calls"].append(
                    dict(
                        step=step,
                        block=block,
                        operation=operation,
                        input_shape=list(values.shape),
                        source_archive_sha256=call["arrays_sha256"],
                        **result,
                    )
                )
                save_report(target, report)
                print("RECEIVER", step, block, operation, flush=True)
    report.update(
        status="complete",
        parameter_payload_bytes_read=reader.payload_bytes_read,
        peak_parameter_read_bytes=reader.peak_payload_block_bytes,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(target, report)


if __name__ == "__main__":
    main()
