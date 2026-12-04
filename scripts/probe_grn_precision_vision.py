"""Whole-model current-stat GRN/Linear integer controls on cached ConvNeXtV2.

Only eighteen MLP normalization/receiving pairs change. Each altered output
propagates through the entire model, and every new normalization statistic
belongs to that actual trajectory. No downloads, target timing or energy.
"""

import argparse
from contextlib import nullcontext
import json
import inspect
import os
from pathlib import Path
import resource

import numpy as np
from PIL import Image
from timm.layers.mlp import GlobalResponseNormMlp
import timm
import torch
from torchvision.datasets import Imagenette
from torchvision.models import ViT_B_16_Weights

from array_evidence_audit import array_identity, digest
from array_shards import ArrayShardWriter
from experiment_evidence import save_report, source_provenance
from grn_precision_torch import CASES, changed_mlps, prepare
from probe_cpu_code_budget_vision import load_images, load_model, metrics
from probe_spatial_precision_vision import inventory


ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / ".cache/tensor-inference-experiments/datasets"
SOURCES = (
    "probe_grn_precision_vision.py",
    "grn_precision_torch.py",
    "grn_gain_placement.py",
    "cpu_int8_matrix.py",
    "linear_pair_storage.py",
    "shared_zero_cohorts.py",
    "profile_spatial_source_packets.py",
    "probe_cpu_code_budget_vision.py",
    "probe_spatial_precision_vision.py",
    "vision_sample_indices.py",
    "array_shards.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def images(transform, args):
    if args.image is None:
        return load_images(
            transform, args.per_class, offset=args.sample_offset_per_class
        )
    path = args.image.resolve()
    path.relative_to(CACHE)
    dataset = Imagenette(CACHE, split="val", size="160px", download=False)
    matches = [
        target for name, target in dataset._samples if Path(name).resolve() == path
    ]
    if len(matches) != 1:
        raise ValueError(
            "single input must be an existing cached Imagenette validation image"
        )
    categories = ViT_B_16_Weights.IMAGENET1K_V1.meta["categories"]
    target = categories.index(dataset.classes[matches[0]][0])
    with Image.open(path) as image:
        values = transform(image.convert("RGB"))
    return (
        values[None],
        np.array([target], np.int64),
        [
            dict(
                path=str(path.relative_to(CACHE)),
                sha256=digest(path),
                target=target,
                processed_identity=array_identity(values.numpy()),
            )
        ],
    )


def validate_parent(model, image, path, mlps):
    parent = json.loads(path.read_text())
    assert (
        parent["status"] == "complete" and parent["native_parent_logits_byte_identical"]
    )
    assert array_identity(image.numpy()) == parent["processed_input_identity"]
    captured, handles = [], []

    def hook(name):
        def capture(layer, args, result):
            captured.append(
                dict(
                    layer=name + ".grn",
                    source_identity=array_identity(args[0].numpy()),
                    native_output_identity=array_identity(result.numpy()),
                )
            )

        return capture

    for name, layer in mlps.items():
        handles.append(layer.grn.register_forward_hook(hook(name)))
    try:
        output = model(image)
    finally:
        for handle in handles:
            handle.remove()
    assert len(captured) == len(parent["calls"]) == len(mlps)
    for observed, expected in zip(captured, parent["calls"], strict=True):
        for key in observed:
            assert observed[key] == expected[key], (observed["layer"], key)
    assert array_identity(output.numpy()) == parent["native_output_identity"]
    return dict(
        report=str(path.resolve().relative_to(ROOT)),
        sha256=digest(path),
        all_native_source_and_output_identities_match=True,
    )


def first_receiver_check(case, record, gain_parent, post_parent):
    if case == "paired-float" or record is None:
        return None
    gain = json.loads(gain_parent.read_text())["calls"][0]
    post = json.loads(post_parent.read_text())["calls"][0]
    case = record.get("effective_case", case)
    assert record["layer"] == gain["layer"] == post["layer"]
    if case == "weights8":
        expected = gain["fixed_reference_identity"]
    elif case.startswith("early"):
        placement = "activation" if case == "early8-a" else "weight"
        expected = next(
            c
            for c in gain["cases"]
            if c["case"] == "raw8" and c["placement"] == placement
        )["output_identity"]
    else:
        expected = next(c for c in post["cases"] if c["case"] == "post" + case[-1])[
            "output_identity"
        ]
    assert record["output_identity"] == expected, case
    return dict(first_receiver_local_output_byte_identical=True)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(ROOT, SOURCES)
    model, transform, preprocessing, checkpoint = load_model()
    # Match the original native capture's CPU parameter/input layout.
    model.to(memory_format=torch.contiguous_format)
    inputs, targets, manifest = images(transform, args)
    mlps = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, GlobalResponseNormMlp)
    }
    if len(mlps) != 18:
        raise ValueError("expected all eighteen ConvNeXtV2 GRN/Linear pairs")
    parent_proof = None
    if args.capture_parent:
        captured = json.loads(args.capture_parent.read_text())
        for key in ("repository", "revision", "files_sha256"):
            assert checkpoint[key] == captured["checkpoint"][key]
        assert manifest[0]["sha256"] == captured["image"]["sha256"]
        parent_proof = validate_parent(
            model, inputs[:1].contiguous(), args.capture_parent, mlps
        )
    bank, weights = prepare(mlps)
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    events, handles = inventory(model)
    native = []
    for index, image in enumerate(inputs):
        native.append(model(image[None].contiguous()).numpy())
        if index == 0:
            for handle in handles:
                handle.remove()
    native = np.concatenate(native)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        checkpoint=checkpoint,
        dataset=dict(
            name="existing Imagenette2-160 validation inputs",
            manifest=manifest,
            preprocessing=preprocessing,
            reused_inputs=True,
        ),
        settings=dict(
            cases=args.cases,
            selected_pairs=list(mlps),
            product_oracle="cpu-int8 except native/weights8/paired-float",
            norm_statistics="original source of EACH actual modified trajectory",
            parameter_memory_format="contiguous",
            source_group=256,
            output_panel=128,
            trace_chunk_images=5,
            shape_hybrid_threshold=4,
            shape_hybrid_rule="early8-w if M>=4*N else bf16-post8; prespecified scalar-work proxy, not target-cost optimum",
        ),
        weights=dict(
            format="static per-output/K256 symmetric W8, upward FP32 steps; no duplicate checkpoint/codebank",
            layers=weights,
        ),
        framework=dict(
            torch=torch.__version__,
            numpy=np.__version__,
            timm=timm.__version__,
            mlp_implementation_sha256=digest(
                Path(inspect.getsourcefile(GlobalResponseNormMlp))
            ),
            grn_implementation_sha256=digest(
                Path(inspect.getsourcefile(type(next(iter(mlps.values())).grn)))
            ),
        ),
        parent_validation=parent_proof,
        local_receiver_parents=[
            dict(report=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
            for p in (args.gain_parent, args.post_parent)
            if p is not None
        ],
        geometry=dict(
            events=events,
            matrix_convolution_macs=sum(row["mathematical_macs"] for row in events),
            selected_fc2_macs=sum(
                row["mathematical_macs"]
                for row in events
                if row["layer"] in {name + ".fc2" for name in mlps}
            ),
        ),
        cases=[],
        limitations=[
            "Bounded reused ten-class inputs, not ImageNet population or generative quality",
            "Only18 GRN/fc2 pairs change; the rest of the model remains native FP32",
            "Retention/codec counts are declared formats, not Python peak memory or measured physical transfers",
            "Alternative lossless BF16 counts use each current source; they are not another neural trajectory",
            "Fused ordinary postnorm consumption need not materialize the encoded postnorm source",
            "No source-row compaction or low-bit array speedup in these direct8 controls",
            "Dynamic weight programming/context reuse, diagnostic errors and codec-count work are not hardware-cost measurements",
            "No calibration, label-based decisions, extra controller GEMM, new weights or dataset downloads",
        ],
    )
    path = args.output / "report.json"
    save_report(path, report)
    current = None
    writer = None
    arrays = {}
    try:
        for case in ["native", *(case for case in args.cases if case != "native")]:
            records, arrays, outputs = [], {}, []
            writer = ArrayShardWriter(args.output, case)
            current = dict(case=case, status="running", calls=records)
            report["cases"].append(current)
            for index, image in enumerate(inputs):
                before = len(records)
                context = (
                    nullcontext()
                    if case == "native"
                    else changed_mlps(mlps, bank, case, records, arrays)
                )
                with context:
                    result = model(image[None].contiguous()).numpy()
                assert np.isfinite(result).all()
                if case == "native":
                    assert result.tobytes() == native[index : index + 1].tobytes()
                else:
                    assert len(records) - before == len(mlps)
                    for call in records[before:]:
                        call["input_index"] = index
                outputs.append(result)
                current["inputs_complete"] = index + 1
                if (index + 1) % 5 == 0:
                    writer.flush(arrays)
                save_report(
                    args.output / "progress.json",
                    dict(
                        status="running",
                        case=case,
                        inputs_complete=index + 1,
                        inputs_total=len(inputs),
                    ),
                )
            writer.flush(arrays)
            logits = np.concatenate(outputs)
            output_path = args.output / (case + ".npz")
            np.savez_compressed(output_path, logits=logits, labels=targets)
            current.update(
                status="complete",
                arrays=str(output_path.relative_to(ROOT)),
                arrays_sha256=digest(output_path),
                logits_identity=array_identity(logits),
                metrics=metrics(logits, targets, native),
                trace_shards=[
                    dict(
                        arrays=str((args.output / item["arrays"]).relative_to(ROOT)),
                        arrays_sha256=item["arrays_sha256"],
                    )
                    for item in writer.descriptors
                ],
            )
            if parent_proof and args.gain_parent and args.post_parent and records:
                current["parent_receiver_validation"] = first_receiver_check(
                    case, records[0], args.gain_parent, args.post_parent
                )
            counted = (
                "prebarrier_retained_format_bytes",
                "original_norm_state_bytes",
                "prebarrier_quantized_values",
                "current_weight_gain_values",
                "current_weight_quantized_values",
                "current_activation_gain_values",
                "postnorm_native_affine_values",
                "current_matrix_quantized_values",
                "receiving_mathematical_macs",
                "receiving_padded_products",
                "integer_output_dots",
                "prepared_context_bytes",
                "valid_result_fp32_bytes",
            )
            current["totals"] = {
                key: sum(call[key] for call in records) for key in counted
            }
            current["maximum_single_retained_format_bytes"] = max(
                (call["prebarrier_retained_format_bytes"] for call in records),
                default=0,
            )
            save_report(path, report)
            print(case, current["metrics"], flush=True)
        after = np.concatenate(
            [model(image[None].contiguous()).numpy() for image in inputs]
        )
        assert after.tobytes() == native.tobytes()
        report.update(
            status="complete",
            native_after_matches_bytes=True,
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_report(path, report)
        save_report(
            args.output / "progress.json",
            dict(status="complete", cases_complete=len(report["cases"])),
        )
    except Exception as error:
        if writer is not None:
            writer.flush(arrays)
            current["trace_shards"] = [
                dict(
                    arrays=str((args.output / item["arrays"]).relative_to(ROOT)),
                    arrays_sha256=item["arrays_sha256"],
                )
                for item in writer.descriptors
            ]
        report.update(
            status="failed",
            failure=repr(error),
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_report(path, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--per-class", type=int)
    inputs.add_argument("--image", type=Path)
    parser.add_argument("--sample-offset-per-class", type=int, default=10)
    parser.add_argument("--capture-parent", type=Path)
    parser.add_argument("--gain-parent", type=Path)
    parser.add_argument("--post-parent", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("HF_HUB_OFFLINE=1 and existing cached inputs required")
    if (
        args.per_class is not None
        and not 1 <= args.per_class <= 20
        or args.sample_offset_per_class < 0
    ):
        parser.error("bounded positive class count and nonnegative offset required")
    if "native" not in args.cases or len(args.cases) != len(set(args.cases)):
        parser.error("unique cases including native required")
    if (
        args.capture_parent
        and not args.image
        or bool(args.gain_parent) != bool(args.post_parent)
    ):
        parser.error(
            "capture parent requires one original image; gain/post parents must be paired"
        )
    run(args)


if __name__ == "__main__":
    main()
