"""Replay FIFO-free value streams against the recorded real-weight receiver.

All rows and K groups are checked on the same first N128 panel. Selected
weight/bias blocks are rehashed; the earlier whole-weight hash remains parent
provenance and is not claimed to have been repeated. No new tensors are saved.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from bounded_bf16_parameters import Parameters
from bounded_projection_refinement import weight_bank
from experiment_evidence import (
    complete_report,
    local_checkpoint,
    save_report,
    source_provenance,
)
from high_fifo_reference import plan
from tagged_high_stream import Contract, schedule
from tagged_stream_values import replay
from unsigned_affine9 import encode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "tagged_stream_values.py",
    "tagged_high_stream.py",
    "high_fifo_reference.py",
    "binary_high_state.py",
    "unsigned_affine9.py",
    "post_affine_control.py",
    "producer_affine_quant.py",
    "bounded_bf16_parameters.py",
    "bounded_projection_refinement.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
)


def evaluate(values, weights, bias, previous):
    contexts = {(item["batch"], item["k_group"]): item for item in previous["contexts"]}
    outputs = {reuse: np.zeros((2, 128, 128), np.float32) for reuse in (False, True)}
    peak = 0
    integer_words = high_products = low_products = 0
    for group in range(values.shape[-1] // 256):
        bank, scales = weight_bank(weights[:, group * 256 : (group + 1) * 256])
        bank = bank[0]
        for batch in range(2):
            context = contexts[batch, group]
            source = encode(
                values[batch : batch + 1, :, group * 256 : (group + 1) * 256]
            )
            for value, name in (
                (source.codes, "source_codes"),
                (source.steps, "source_steps"),
                (source.centers, "source_centers"),
                (bank, "weight_codes"),
                (scales, "weight_steps"),
            ):
                assert array_identity(value) == context[name]
            refs = tuple(
                map(int, plan((source.codes[0] >> 8).astype(np.uint8)).references)
            )
            for reuse in (False, True):
                stream = schedule(
                    refs,
                    Contract(1, 128, 1, 7, "1r1w", group != 0),
                    reuse=reuse,
                )
                result = replay(
                    source,
                    bank,
                    scales,
                    outputs[reuse][batch] if group != 0 else None,
                    stream,
                )
                assert array_identity(result.integer) == context["integer_oracle"]
                outputs[reuse][batch] = result.output
                peak = max(peak, result.peak_pending_rows)
                integer_words += result.integer.size
                high_products += result.high_products
                low_products += result.low_products
    final = []
    for reuse, output in outputs.items():
        np.add(output, bias[None, None], out=output)
        identity = array_identity(output)
        reference = next(
            row
            for row in previous["outputs"]
            if row["degree_limit"] == 0 and row["reuse"] == reuse
        )
        assert identity == reference["final_fp32_identity"]
        final.append(dict(reuse=reuse, identity=identity))
    return dict(
        integer_words_compared=integer_words,
        final_words_compared=sum(value.size for value in outputs.values()),
        high_products=high_products,
        low_products=low_products,
        peak_pending_rows=peak,
        final_outputs=final,
        all_integer_and_final_fp32_hashes_match=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver", type=Path, required=True)
    parser.add_argument("--native-parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.receiver.read_text())
    assert parent["status"] == "complete" and len(parent["calls"]) == 12
    native = complete_report(args.native_parent)
    for capture in parent["captures"]:
        path = ROOT / capture["directory"] / "report.json"
        assert digest(path) == capture["report_sha256"]
        assert json.loads(path.read_text())["parent_report_sha256"] == digest(
            args.native_parent / "report.json"
        )
    checkpoint = local_checkpoint(native["repository"], native["revision"])
    reader = Parameters(
        checkpoint / "transformer",
        index_sha256=native["checkpoint_files_sha256"][
            "transformer/diffusion_pytorch_model.safetensors.index.json"
        ],
    )
    captured = {}
    for capture in parent["captures"]:
        directory = ROOT / capture["directory"]
        for call in complete_report(directory)["calls"]:
            captured[call["step"], call["block"], call["operation"]] = (directory, call)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        receiver_sha256=digest(args.receiver),
        native_parent_sha256=digest(args.native_parent / "report.json"),
        scope=__doc__,
        contract_template=Contract(1, 128, 1, 7, "1r1w", True).__dict__,
        previous_partial_rule="k_group != 0",
        whole_weight_hash_repeated=False,
        calls=[],
        selected_parameter_blocks=[],
    )
    for old_weight in parent["weights"]:
        block, operation = old_weight["block"], old_weight["operation"]
        metadata = next(
            item
            for item in native["weights"]
            if item["block"] == block and item["operation"] == operation
        )
        tensor = reader.tensor(
            metadata["checkpoint_key"], shape=tuple(metadata["shape"])
        )
        weights, raw = reader.rows(tensor, 0, 128)
        assert tensor.header_sha256 == old_weight["header_sha256"]
        assert raw == old_weight["all_payload_blocks"][0]["bf16_sha256"]
        bias, bias_hash = reader.rows(
            reader.tensor(metadata["bias_key"], shape=(4096,)), 0, 128
        )
        assert bias_hash == old_weight["selected_bias_bf16_sha256"]
        report["selected_parameter_blocks"].append(
            dict(
                block=block,
                operation=operation,
                weight_bf16_sha256=raw,
                bias_bf16_sha256=bias_hash,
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
            old = next(
                item
                for item in parent["calls"]
                if (item["step"], item["block"], item["operation"])
                == (step, block, operation)
            )
            assert old["source_archive_sha256"] == call["arrays_sha256"]
            result = evaluate(values, weights, bias, old)
            report["calls"].append(
                dict(step=step, block=block, operation=operation, **result)
            )
            save_report(args.output / "report.json", report)
            print("STREAM_VALUES", step, block, operation, flush=True)
    report.update(
        status="complete",
        parameter_payload_bytes_read=reader.payload_bytes_read,
        peak_parameter_read_bytes=reader.peak_payload_block_bytes,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
