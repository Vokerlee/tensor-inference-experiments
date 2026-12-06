"""Offline CPU DINOv3 task with actual grouped integer projection products.

All 48 Linear modules change. Patch embedding and QK/AV products stay native;
the complete matrix/conv denominator includes those unchanged operations.
The fixed existing gallery is an evaluator, never quantizer calibration.
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import timm
import torch

from array_evidence_audit import array_identity, digest
from code_budget_weights import encode_weight, fixed_weights
from convolution_geometry import inventory
from cpu_int8_matrix import prepare_weights
from experiment_evidence import save_report, source_provenance
from feature_benchmark import dataset, nearest
from frozen_feature_evaluation import evaluate, load_gallery
from integer_partial_inventory import PartialInventory
from lowbit_extension_torch import changed_linears
from modern_models import vision
from probe_lowbit_extension_vision import SOURCES as BASE_SOURCES, disk_guard
from probe_range_format_vision import FAMILY


ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / "reports/statistics/2026-11-24-attention-task/discovery"
CASES = (
    "native",
    "weights8",
    "uniform8",
    "uniform6",
    "uniform5",
    "linear5",
    "integer-fp4-m10",
    "lattice-proxy",
    "range-fp4-pot5",
)
SOURCES = tuple(
    dict.fromkeys(
        (
            *BASE_SOURCES,
            *FAMILY.sources,
            "probe_integer_feature_task.py",
            "frozen_feature_evaluation.py",
            "feature_benchmark.py",
            "modern_models.py",
            "activation_pilot.py",
            "integer_partial_inventory.py",
            "convolution_geometry.py",
        )
    )
)


def totals(records):
    return {
        key: sum(row.get(key, 0) for row in records.values())
        for key in {key for row in records.values() for key in row}
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--per-class", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit-queries", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.cases[0] != "native"
        or len(set(args.cases)) != len(args.cases)
        or not 1 <= args.per_class <= 3
        or args.offset < 0
        or (
            args.limit_queries is not None
            and not 1 <= args.limit_queries <= 100 * args.per_class
        )
    ):
        parser.error(
            "native-first unique cases and bounded positive query allocation required"
        )
    disk_guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(ROOT, SOURCES)
    started = time.monotonic()
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    model, data, checkpoint = vision(
        "dinov3-small", device="cpu", dtype=torch.float32, local_files_only=True
    )
    gallery, gallery_labels, gallery_record = load_gallery(GALLERY, checkpoint)
    if gallery.shape != (2000, 384):
        raise ValueError("the fixed 20-per-class CIFAR100 gallery is required")
    loader, allocation = dataset(
        data,
        train=False,
        per_class=args.per_class,
        offset=args.offset,
        download=False,
        workers=0,
        pin_memory=False,
    )
    count = args.limit_queries or len(loader)
    labels = torch.tensor(allocation["targets"][:count], dtype=torch.int64)
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear)
    }
    if len(layers) != 48 or model.global_pool != "avg":
        raise ValueError(
            "expected official average-pool DINOv3-small and its 48 linears"
        )
    integer_bank, restored_bank, weight_record = {}, {}, {}
    for name, layer in layers.items():
        q, step, restored = encode_weight(layer.weight)
        integer_bank[name] = prepare_weights(q, step)
        restored_bank[name] = restored
        weight_record[name] = dict(
            original=array_identity(layer.weight.detach().numpy()),
            codes=array_identity(q),
            steps=array_identity(step),
            restored=array_identity(restored.numpy()),
        )
    del q, step, restored
    first = next(iter(loader))[0]
    diagnostic_output = []
    geometry = inventory(
        model, lambda: diagnostic_output.append(model(first).numpy().copy())
    )
    geometry["selected_linear_macs"] = geometry["linear_macs"]
    geometry["selected_fraction"] = (
        geometry["linear_macs"] / geometry["matrix_and_conv_macs"]
    )
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        checkpoint=checkpoint,
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch.__version__,
            timm=timm.__version__,
            device="cpu",
            dtype="FP32",
            threads=2,
        ),
        dataset=dict(
            allocation=allocation,
            actual_queries=count,
            allocation_prefix=count < len(loader),
            previously_used_exploratory_inputs=True,
        ),
        gallery=dict(path=str(GALLERY.relative_to(ROOT)), **gallery_record),
        settings=dict(
            cases=args.cases,
            selected_layers=list(layers),
            weight_bank=weight_record,
            source_contract=FAMILY.source_contract,
            arithmetic=FAMILY.arithmetic,
            weight_contract="per-output-channel-k256-symmetric-int8-upward-fp32-scale-v1",
        ),
        geometry=geometry,
        cases=[],
        input_identities=[],
        limitations=[
            "All 48 fused QKV, attention-output and MLP linears use fixed W8 and current-input activation decisions. QK/AV SDPA, patch convolution and other operations remain native FP32; no Q/K/V role splitting is added.",
            "The common gallery was generated with GPU BF16. Current native query reference is CPU FP32, not a byte-identical repeat of the old BF16 experiment. Previously explored CIFAR100 allocations are not untouched holdouts.",
            "Input values and labels are stored only for reproducibility/evaluation; no labels or gallery features enter runtime encoders. weights8-only reconstructs W8 into FP32 and uses native Linear, a distinct arithmetic control.",
            "INT8 K256/N128 is a proposed numerical receiver geometry, not a confirmed native target mode. Stored four/five-bit formats still execute expanded INT8 products. Byte counters are logical layouts, not physical traffic or energy.",
            "Partial inventories observe already executed integer dots and add no matmul. Raw integer compression is hypothetical and precedes FP32 scaling: the fixed target output remains 128 FP32 scalars. Narrow integer widths do not establish native port speedup, energy savings, or compressibility of scaled/accumulated FP32 values.",
            "Hypothetical integer payloads include N128 padding; mode and shift bytes are separate. Scale/context transport, decoding, queues, transforms, accumulator residency and strongest no-partial-store baseline remain unpaid system costs.",
            "Geometry diagnostics, repeat validation and passive instrumentation are measurement work, not the runtime controller or target timing.",
        ],
    )
    arrays = dict(labels=labels.numpy())
    for case in args.cases:
        disk_guard()
        records, features = {}, []
        collectors = {name: PartialInventory() for name in layers}
        if case == "native":
            context = nullcontext()
        elif case == "weights8":
            context = fixed_weights(layers, restored_bank)
        else:
            context = changed_linears(
                layers,
                integer_bank,
                case,
                records,
                encoder=FAMILY.encoder,
                observers={
                    name: collector.observe for name, collector in collectors.items()
                },
            )
        with context:
            for index, (image, target) in enumerate(loader):
                if index >= count:
                    break
                identity = array_identity(image.numpy())
                if case == "native":
                    report["input_identities"].append(identity)
                elif identity != report["input_identities"][index]:
                    raise ValueError("query preprocessing changed between cases")
                if int(target[0]) != int(labels[index]):
                    raise ValueError("query target allocation changed")
                features.append(model(image).numpy().copy())
                if (index + 1) % 10 == 0 or index + 1 == count:
                    print(
                        json.dumps(dict(case=case, completed=index + 1, total=count)),
                        flush=True,
                    )
        values = np.concatenate(features)
        if case == "native":
            reference = values
            native_prediction = nearest(
                torch.from_numpy(values), gallery, gallery_labels
            )[0].numpy()
            np.testing.assert_array_equal(
                values[0].view(np.uint32), diagnostic_output[0][0].view(np.uint32)
            )
        metrics, evidence = evaluate(
            values, labels, gallery, gallery_labels, reference, native_prediction
        )
        arrays.update({case + "__" + key: value for key, value in evidence.items()})
        report["cases"].append(
            dict(
                name=case,
                metrics=metrics,
                output_identity=array_identity(values),
                layers=records,
                totals=totals(records),
                integer_partial_layers=(
                    {
                        name: collector.summary()
                        for name, collector in collectors.items()
                    }
                    if records
                    else {}
                ),
            )
        )
        np.savez_compressed(output / "features.npz", **arrays)
        save_report(output / "report.json", report)
        print(json.dumps(dict(case=case, metrics=metrics)), flush=True)
    for index, (image, _) in enumerate(loader):
        if index >= count:
            break
        np.testing.assert_array_equal(
            model(image).numpy().view(np.uint32),
            reference[index : index + 1].view(np.uint32),
        )
    for name, layer in layers.items():
        if (
            array_identity(layer.weight.detach().numpy())
            != weight_record[name]["original"]
        ):
            raise ValueError("model weight changed")
    report.update(
        status="complete",
        arrays=str((output / "features.npz").relative_to(ROOT)),
        arrays_sha256=digest(output / "features.npz"),
        native_repeat_identical=True,
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
