"""Bounded full-network quality controls for local spatial source precision.

Cached ConvNeXtV2/Imagenette only. Selected MLP output projections use explicit
row compaction and FP32 products of reconstructed operands. Source statistics
choose precision before those products. No calibration, model download, engine
timing or accelerator-energy measurement is performed.
"""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from code_budget_weights import prepare_weights
from experiment_evidence import save_report, source_provenance
from probe_cpu_code_budget_vision import load_images, load_model, metrics
from spatial_precision_torch import CASES, changed_linears


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_spatial_precision_vision.py",
    "spatial_precision.py",
    "spatial_precision_torch.py",
    "spatial_energy_budget.py",
    "integer_packet_budget.py",
    "integer_precision_budget.py",
    "shared_zero_cohorts.py",
    "code_budget_weights.py",
    "linear_pair_storage.py",
    "probe_cpu_code_budget_vision.py",
    "vision_sample_indices.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def inventory(model):
    events, handles = [], []

    def hook(name):
        def capture(layer, inputs, output):
            if isinstance(layer, torch.nn.Linear):
                macs = output.numel() * layer.in_features
            else:
                macs = (
                    output.numel()
                    * (layer.in_channels // layer.groups)
                    * np.prod(layer.kernel_size)
                )
            events.append(
                dict(
                    layer=name,
                    input_shape=list(inputs[0].shape),
                    output_shape=list(output.shape),
                    mathematical_macs=int(macs),
                )
            )

        return capture

    for name, layer in model.named_modules():
        if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
            handles.append(layer.register_forward_hook(hook(name)))
    return events, handles


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--sample-offset-per-class", type=int, default=10)
    parser.add_argument("--size", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not 1 <= args.per_class <= 20
        or args.sample_offset_per_class < 0
        or len(set(args.cases)) != len(args.cases)
        or "native" not in args.cases
    ):
        parser.error("bounded sample count and unique cases including native required")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("HF_HUB_OFFLINE=1 and existing cached inputs required")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(ROOT, SOURCES)
    model, transform, preprocessing, checkpoint = load_model()
    images, targets, manifest = load_images(
        transform, args.per_class, offset=args.sample_offset_per_class
    )
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and name.endswith(".mlp.fc2")
    }
    if len(layers) != 18:
        raise ValueError("expected all eighteen ConvNeXtV2 MLP output projections")
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    bank, weight_record = prepare_weights(layers, args.output / "weights.npz")
    events, handles = inventory(model)
    native = []
    for index, image in enumerate(images):
        native.append(model(image[None]).numpy())
        if index == 0:
            for handle in handles:
                handle.remove()
    native = np.concatenate(native)
    total_macs = sum(row["mathematical_macs"] for row in events)
    selected_macs = sum(
        row["mathematical_macs"] for row in events if row["layer"] in layers
    )
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        checkpoint=checkpoint,
        dataset=dict(
            name="Imagenette2-160 validation subset",
            manifest=manifest,
            preprocessing=preprocessing,
            offset_per_class=args.sample_offset_per_class,
        ),
        settings=dict(
            tile_size=args.size,
            selected_layers=list(layers),
            cases=args.cases,
            source_group=256,
            weight_contract=weight_record["format"],
        ),
        environment=dict(
            torch=torch.__version__,
            numpy=np.__version__,
            device="cpu",
            dtype="float32",
            threads=2,
        ),
        weights=weight_record,
        geometry=dict(
            events=events,
            matrix_convolution_macs=total_macs,
            selected_fc2_macs=selected_macs,
            selected_fc2_mac_fraction=selected_macs / total_macs,
        ),
        cases=[],
        limitations=[
            "Bounded ten-class validation subset, not ImageNet population accuracy or generation quality",
            "Only MLP output projections change; other graph operations retain native FP32 behavior",
            "Prepared per-output-channel K256 W8 weights are reconstructed FP32, not native hardware execution",
            "Products use ordinary Torch FP32 accumulation, not the grouped integer/POT partial contract of local screens",
            "Local fixed84 is a control inspired by WCC/STaMP, not their complete trained/global-sequence implementation",
            "Auto bounds source changes relative to fine8 coefficient coding in a real-linear inverse; FP32 inverse rounding and global network propagation are additional",
            "Normal source steps required by the budget prototype; unsupported numerical domains fail explicitly",
            "Each real edge row uses its declared direct fallback; no synthetic spatial padding counted as saved work",
            "Code/scale/mode bytes and physical product counts are conditional inventories, not memory transfers, cycles or joules",
            "Observers, source tiling, packed variable-width layout, output-state/scatter/inverse and final output bandwidth remain costs",
            "No low-bit multiplication speedup assumed; proposed 4/6 bit sources expand to an INT8 numerical contract",
            "No weights/calibration/data downloads, extra decision GEMM, output-informed policy or trained thresholds",
        ],
    )
    target = args.output / "report.json"
    save_report(target, report)
    try:
        ordered = ["native", *(case for case in args.cases if case != "native")]
        for case in ordered:
            calls, arrays, outputs = [], {}, []
            row = dict(case=case, status="running", calls=calls)
            report["cases"].append(row)
            for index, image in enumerate(images):
                before = len(calls)
                context = (
                    nullcontext()
                    if case == "native"
                    else changed_linears(
                        layers, bank, case, calls, arrays, size=args.size
                    )
                )
                with context:
                    logits = model(image[None]).numpy()
                if not np.isfinite(logits).all():
                    raise ValueError("nonfinite model logits")
                if (
                    case == "native"
                    and logits.tobytes() != native[index : index + 1].tobytes()
                ):
                    raise ValueError(
                        "native replay differs from the original trajectory"
                    )
                if case != "native" and len(calls) - before != len(layers):
                    raise ValueError("selected layers were not executed exactly once")
                for call in calls[before:]:
                    call["input_index"] = index
                outputs.append(logits)
                row["inputs_complete"] = index + 1
                save_report(
                    args.output / "progress.json",
                    dict(
                        status="running",
                        case=case,
                        inputs_complete=index + 1,
                        inputs_total=len(images),
                    ),
                )
            values = np.concatenate(outputs)
            arrays.update(logits=values, labels=targets)
            path = args.output / (case + ".npz")
            np.savez_compressed(path, **arrays)
            row.update(
                status="complete",
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                logits_identity=array_identity(values),
                metrics=metrics(values, targets, native),
            )
            counted = (
                "dense_mathematical_macs",
                "retained_mathematical_macs",
                "dense_k256_n128_products",
                "retained_k256_n128_products",
                "logical_code_bytes",
                "hypothetical_scale_bytes_int16",
                "source_scale_storage_bytes",
                "hypothetical_mode_bytes",
                "source_transform_adds",
                "inverse_transform_adds",
                "integer_square_values",
                "valid_final_fp32_bytes",
            )
            row["totals"] = {key: sum(call[key] for call in calls) for key in counted}
            row["whole_model_mathematical_mac_skip_fraction"] = (
                row["totals"]["dense_mathematical_macs"]
                - row["totals"]["retained_mathematical_macs"]
            ) / (len(images) * total_macs)
            save_report(target, report)
            print(
                case,
                row["metrics"]["top1_correct"],
                "correct",
                row["metrics"].get("top1_reference_agreement"),
                "native agreements, MAC skip",
                row["whole_model_mathematical_mac_skip_fraction"],
                "source bytes",
                row["totals"]["logical_code_bytes"],
                flush=True,
            )
        after = np.concatenate([model(image[None]).numpy() for image in images])
        if after.tobytes() != native.tobytes():
            raise ValueError("wrappers changed model state or original native replay")
        report.update(
            status="complete",
            native_after_matches_bytes=True,
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_report(target, report)
        save_report(
            args.output / "progress.json",
            dict(status="complete", cases_complete=len(report["cases"])),
        )
    except Exception as error:
        report.update(
            status="failed",
            failure=repr(error),
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_report(target, report)
        if outputs:
            partial = dict(arrays)
            partial["partial_logits"] = np.concatenate(outputs)
            np.savez_compressed(args.output / (case + "-partial.npz"), **partial)
        save_report(
            args.output / "progress.json",
            dict(status="failed", case=case, failure=repr(error)),
        )
        raise


if __name__ == "__main__":
    main()
