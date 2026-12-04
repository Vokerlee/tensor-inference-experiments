"""Bounded CPU whole-model screen of activation budgets on cached vision data.

MLP Linear operands and optional pre-GRN source retention change. Fixed INT8
weight vectors are reconstructed as FP32, with a weights-only control. This is a numerical
control, not low-bit execution, engine timing or accelerator energy evaluation.
No checkpoint or dataset download is performed.
"""

import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import platform
import resource

import numpy as np
import timm
import torch
import torchvision
from PIL import Image
from safetensors.torch import load_file
from timm.layers.grn import GlobalResponseNorm
from torchvision.datasets import Imagenette
from torchvision.models import ViT_B_16_Weights

from array_evidence_audit import array_identity, digest
from array_shards import ArrayShardWriter
from code_budget_torch import POLICIES, modified_linears
from code_budget_weights import fixed_weights, prepare_weights
from experiment_evidence import (
    complete_report,
    local_checkpoint,
    save_report,
    source_provenance,
)
from grn_storage_context import MODES as GRN_MODES, STORAGE_POLICIES, modified_grns
from vision_sample_indices import select as select_image_indices

ROOT = Path(__file__).resolve().parents[1]
MODEL = (
    "timm/convnextv2_tiny.fcmae_ft_in22k_in1k",
    "b1dd46230e80bf4cc3fa0c3c905db2c3ec53a817",
)
DEFAULT_CASES = (
    "fine8",
    "uniform4",
    "budget4-t2",
    "budget4-t3",
    "budget6-t4",
    "prune1-t6",
    "prune2-t5",
    "prune2-t3",
    "hybrid4-prune2-t3",
)


def load_model():
    directory = local_checkpoint(*MODEL)
    config = json.loads((directory / "config.json").read_text())
    model = timm.create_model(
        config["architecture"],
        pretrained=False,
        num_classes=config["num_classes"],
        pretrained_cfg=config["pretrained_cfg"],
    )
    model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
    model.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    configuration = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**configuration, is_training=False)
    return (
        model,
        transform,
        configuration,
        {
            "repository": MODEL[0],
            "revision": MODEL[1],
            "files_sha256": {
                name: digest(directory / name)
                for name in ("config.json", "model.safetensors")
            },
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )


def load_images(transform, per_class, *, offset=0):
    cache = Path.home() / ".cache/tensor-inference-experiments/datasets"
    dataset = Imagenette(cache, split="val", size="160px", download=False)
    categories = ViT_B_16_Weights.IMAGENET1K_V1.meta["categories"]
    targets = [categories.index(names[0]) for names in dataset.classes]
    indices = select_image_indices(dataset._samples, per_class, offset=offset)
    images, labels, manifest = [], [], []
    for index in indices:
        path, target = dataset._samples[index]
        with Image.open(path) as image:
            values = transform(image.convert("RGB"))
        images.append(values)
        labels.append(targets[target])
        manifest.append(
            {
                "path": str(Path(path).relative_to(cache)),
                "sha256": digest(Path(path)),
                "target": targets[target],
                "processed_identity": array_identity(values.numpy()),
            }
        )
    return (
        torch.stack(images).contiguous(memory_format=torch.channels_last),
        np.array(labels, dtype=np.int64),
        manifest,
    )


def metrics(values, targets, reference=None):
    prediction = values.argmax(-1)
    result = {
        "samples": len(targets),
        "top1_correct": int(np.count_nonzero(prediction == targets)),
        "predictions": prediction.tolist(),
    }
    if reference is not None:
        delta = values.astype(np.float64) - reference.astype(np.float64)
        result.update(
            top1_reference_agreement=int(
                np.count_nonzero(prediction == reference.argmax(-1))
            ),
            logit_rmse=float(np.sqrt(np.mean(delta**2))),
            logit_relative_l2=float(
                np.linalg.norm(delta) / np.linalg.norm(reference.astype(np.float64))
            ),
        )
    return result


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if (
        args.per_class < 1
        or args.sample_offset_per_class < 0
        or args.per_class > 100
        or any(c not in POLICIES for c in args.cases)
        or len(set(args.cases)) != len(args.cases)
    ):
        raise ValueError(
            "bounded positive sample count and unique known cases required"
        )
    model, transform, configuration, checkpoint = load_model()
    images, targets, manifest = load_images(
        transform, args.per_class, offset=args.sample_offset_per_class
    )
    disjoint = None
    if args.disjoint_from:
        reference = complete_report(args.disjoint_from)
        old = reference["dataset"]["manifest"]
        if (
            {v["path"] for v in old} & {v["path"] for v in manifest}
            or {v["sha256"] for v in old} & {v["sha256"] for v in manifest}
            or {v["processed_identity"]["sha256"] for v in old}
            & {v["processed_identity"]["sha256"] for v in manifest}
        ):
            raise ValueError("requested holdout overlaps the reference image manifest")
        disjoint = {
            "campaign": args.disjoint_from.name,
            "report_sha256": digest(args.disjoint_from / "report.json"),
            "reference_images": len(old),
            "overlap_paths_or_file_hashes": 0,
            "overlap_processed_hashes": 0,
        }
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and ".mlp." in name
    }
    if not layers:
        raise ValueError("expected MLP Linear layers in the cached model")
    grns = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, GlobalResponseNorm)
    }
    if args.grn_storage != "none" and not grns:
        raise ValueError("GRN storage requires matching normalization layers")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        "metric_arithmetic": "float64-logit-norms-v1",
        **source_provenance(
            ROOT,
            (
                "probe_cpu_code_budget_vision.py",
                "code_budget_torch.py",
                "code_budget_weights.py",
                "grn_storage_context.py",
                "bf16_exponent_storage.py",
                "bf16_quantizer_storage.py",
                "integer_precision_budget.py",
                "integer_precision_family.py",
                "source_storage_counts.py",
                "linear_pair_storage.py",
                "experiment_evidence.py",
                "array_evidence_audit.py",
                "array_shards.py",
                "packet_source_torch.py",
                "integer_packet_budget.py",
                "vision_sample_indices.py",
            ),
        ),
        "checkpoint": checkpoint,
        "dataset": {
            "name": "Imagenette2-160 validation subset",
            "manifest": manifest,
            "preprocessing": configuration,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "timm": timm.__version__,
            "device": "cpu",
            "dtype": "float32",
            "threads": 2,
        },
        "settings": {
            "samples_per_class": args.per_class,
            "sample_offset_per_class": args.sample_offset_per_class,
            "group": 256,
            "cases": args.cases,
            "weights_int8": args.weights_int8,
            "grn_storage": args.grn_storage,
            "grn_storage_group": args.grn_storage_group,
            "grn_storage_policy": args.grn_storage_policy,
        },
        "eligible_layers": list(layers),
        "eligible_grns": list(grns),
        "fine8_reference_scope": "Receiving Linear activation query on the same GRN storage trajectory; this is not a separate globally fine-storage teacher",
        "cases": [],
        "artifact_layout": {"array_shard_images": args.array_shard_images},
        "limitations": [
            "Small fixed ten-class subset, not full ImageNet accuracy or statistical significance",
            "Complete model runs; modifications cover MLP Linear operands and optionally pre-GRN source retention; convolutions and the classifier head remain native",
            "Reconstructed FP32 operands and Torch kernels, not packed low-bit execution or the custom engine",
            "Integer bounds concern additional real source error relative to a fine INT8 query on each current input",
            "They do not certify original-source, receiving output or final network error; FP32 store is checked diagnostically",
            "All original inputs remain in this CPU oracle; no traffic or storage reduction is measured",
            "Coarse logical MAC share and added zeros are opportunities, not measured cycle/energy savings",
            "Every reader, producer range, FIFO, lookup port, weight format and supported multiplier mode needs hardware accounting",
            "Preserved GRN statistics are gathered from each current input before encoding, not from offline calibration; diagnostic recomputation is not required by that proposed path",
        ],
    }
    target = args.output / "report.json"
    if disjoint:
        report["dataset"]["disjoint_from"] = disjoint
    save_report(target, report)
    logits_by_case = {}
    try:
        weight_bank = None
        if args.weights_int8:
            weight_bank, report["weight_quantization"] = prepare_weights(
                layers, args.output / "fixed-weight-vectors.npz"
            )
            save_report(target, report)
        labels = (
            ("original", "weights8", *args.cases)
            if weight_bank
            else ("original", *args.cases)
        )
        for label in labels:
            calls, choices, outputs, grn_calls = [], {}, [], []
            shard_writer = ArrayShardWriter(args.output, label)
            case = {
                "case": label,
                "status": "running",
                "calls": calls,
                "grn_calls": grn_calls,
                "array_shards": shard_writer.descriptors,
            }
            report["cases"].append(case)
            save_report(target, report)
            context = (
                nullcontext()
                if label in ("original", "weights8")
                else modified_linears(layers, POLICIES[label], calls, choices)
            )
            with ExitStack() as stack:
                if weight_bank and label != "original":
                    stack.enter_context(fixed_weights(layers, weight_bank))
                if args.grn_storage != "none" and label not in ("original", "weights8"):
                    stack.enter_context(
                        modified_grns(
                            grns,
                            args.grn_storage,
                            grn_calls,
                            choices,
                            group=args.grn_storage_group,
                            policy_name=args.grn_storage_policy,
                        )
                    )
                stack.enter_context(context)
                for index in range(len(images)):
                    first, first_grn = len(calls), len(grn_calls)
                    outputs.append(model(images[index : index + 1]).numpy().copy())
                    for call in calls[first:]:
                        call["input_index"] = index
                    for call in grn_calls[first_grn:]:
                        call["input_index"] = index
                    if (
                        args.array_shard_images
                        and (index + 1) % args.array_shard_images == 0
                    ):
                        shard_writer.flush(choices)
                    if (index + 1) % 10 == 0:
                        print(label, index + 1, "/", len(images), flush=True)
            logits = np.concatenate(outputs)
            if not np.isfinite(logits).all():
                raise ValueError("nonfinite model output")
            if label == "original":
                repeat = model(images[:1]).numpy()
                if repeat.tobytes() != logits[:1].tobytes():
                    raise ValueError("native CPU repeat differs")
                report["native_repeat_byte_identical"] = True
            if args.array_shard_images:
                shard_writer.flush(choices)
            filename = label + ".npz"
            np.savez_compressed(
                args.output / filename, logits=logits, targets=targets, **choices
            )
            logits_by_case[label] = logits
            case.update(
                status="complete",
                arrays=filename,
                arrays_sha256=digest(args.output / filename),
                logits_identity=array_identity(logits),
                array_shards=shard_writer.descriptors,
                vs_native=metrics(logits, targets, logits_by_case["original"]),
                vs_fine8=(
                    metrics(logits, targets, logits_by_case["fine8"])
                    if "fine8" in logits_by_case
                    else None
                ),
                vs_weights8=(
                    metrics(logits, targets, logits_by_case["weights8"])
                    if "weights8" in logits_by_case
                    else None
                ),
            )
            integers = (
                "groups",
                "coarse_groups",
                "prune_groups",
                "source_values",
                "fine_zero_values",
                "selected_zero_values",
                "summary_array_bytes",
                "logical_macs",
                "coarse_logical_macs",
            )
            case["totals"] = {key: sum(call[key] for call in calls) for key in integers}
            case["totals"]["poststore_budget_violations"] = sum(
                call["fp64_diagnostic_poststore_budget_violations"] or 0
                for call in calls
            )
            save_report(target, report)
            print(label, case["vs_native"], flush=True)
        restored = model(images[:1]).numpy()
        if restored.tobytes() != logits_by_case["original"][:1].tobytes():
            raise ValueError("restored model no longer matches native")
        report.update(
            status="complete",
            restored_native_byte_identical=True,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_report(target, report)
    except Exception as error:
        report.update(status="failed", error=repr(error))
        save_report(target, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--sample-offset-per-class", type=int, default=0)
    parser.add_argument("--disjoint-from", type=Path)
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    parser.add_argument("--weights-int8", action="store_true")
    parser.add_argument("--array-shard-images", type=int, default=0)
    parser.add_argument("--grn-storage", choices=("none", *GRN_MODES), default="none")
    parser.add_argument(
        "--grn-storage-group", type=int, choices=(128, 256), default=256
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--grn-storage-policy", choices=tuple(STORAGE_POLICIES), default="fine8"
    )
    args = parser.parse_args()
    if args.array_shard_images < 0:
        parser.error("array shard interval must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
