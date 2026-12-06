"""Bounded full-network 4/5-bit extension test on cached ConvNeXtV2 inputs.

Both MLP projections change and feed subsequent network computation. Numerical
products are CPU INT8/INT32 K256 with fixed W8, followed by ordered FP32 scales.
Only logits, hashes, input manifests and compact layer counters are retained.
No activation calibration, packed engine execution or target energy is claimed.
"""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import resource
import time
from collections.abc import Callable

import numpy as np
import timm
import torch

from array_evidence_audit import array_identity, digest
from code_budget_weights import encode_weight, fixed_weights
from cpu_int8_matrix import prepare_weights
from experiment_evidence import save_report, source_provenance
from lowbit_extension_torch import changed_linears
from lowbit_extension import encode
from probe_cpu_code_budget_vision import load_images, load_model, metrics
from probe_spatial_precision_vision import inventory


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "native",
    "weights8",
    "uniform8",
    "uniform6",
    "uniform5",
    "uniform4",
    "fixed8",
    "width16",
)
SOURCES = (
    Path(__file__).name,
    "lowbit_extension.py",
    "lowbit_extension_torch.py",
    "cpu_int8_matrix.py",
    "code_budget_weights.py",
    "linear_pair_storage.py",
    "probe_cpu_code_budget_vision.py",
    "probe_spatial_precision_vision.py",
    "vision_sample_indices.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


@dataclass(frozen=True)
class ExperimentFamily:
    cases: tuple[str, ...] = CASES
    encoder: Callable = encode
    scope: str = __doc__
    source_contract: str = (
        "current-source containing symmetric POT4/5/6/8; trial128; fixed8 or min(K,16*K/fullN)"
    )
    arithmetic: str = (
        "CPU INT8 dot/INT32 -> FP32 W-step multiply -> POT activation rescale -> ordered K256 FP32 sum -> bias"
    )
    sources: tuple[str, ...] = ()
    limitations: tuple[str, ...] = (
        "Proposed LOW4+index/bitmap layout counts are not emitted packets, physical traffic, target cycles or energy. INT4/INT5 are proposed storage/compute options, not confirmed target modes.",
        "Diagnostic nonzero-weight repair counts do not select a mode. Actual numerical receiving products use expanded INT8 codes, not a synthesized LOW4/repair circuit.",
    )


def disk_guard():
    available = os.statvfs("/mnt/c")
    if available.f_bavail * available.f_frsize < 4 * 1024**3:
        raise RuntimeError("Windows host free space below the 4 GiB research guard")


@torch.inference_mode()
def main(family=ExperimentFamily()):
    parser = argparse.ArgumentParser(description=family.scope)
    parser.add_argument("--per-class", type=int, default=1)
    parser.add_argument("--sample-offset-per-class", type=int, default=30)
    parser.add_argument(
        "--cases", nargs="+", choices=family.cases, default=list(family.cases)
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not 1 <= args.per_class <= 10
        or args.sample_offset_per_class < 0
        or len(set(args.cases)) != len(args.cases)
        or args.cases[0] != "native"
    ):
        parser.error(
            "1..10 per class, nonnegative offset and unique native-first cases required"
        )
    disk_guard()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(
        ROOT, tuple(dict.fromkeys((*SOURCES, *family.sources)))
    )
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    model, transform, preprocessing, checkpoint = load_model()
    images, targets, manifest = load_images(
        transform, args.per_class, offset=args.sample_offset_per_class
    )
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and ".mlp." in name
    }
    assert len(layers) == 36
    integer_bank, restored_bank, weights_record = {}, {}, {}
    for name, layer in layers.items():
        q, step, restored = encode_weight(layer.weight)
        integer_bank[name] = prepare_weights(q, step)
        restored_bank[name] = restored
        weights_record[name] = dict(
            original=array_identity(layer.weight.detach().numpy()),
            codes=array_identity(q),
            steps=array_identity(step),
            restored=array_identity(restored.numpy()),
        )
    del q, step, restored
    events, handles = inventory(model)
    report = dict(
        status="running",
        scope=family.scope,
        **provenance,
        checkpoint=checkpoint,
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch.__version__,
            timm=timm.__version__,
            threads=2,
            device="cpu",
        ),
        dataset=dict(
            name="Imagenette2-160 validation subset, original 1000-class head",
            manifest=manifest,
            preprocessing=preprocessing,
            offset_per_class=args.sample_offset_per_class,
            per_class=args.per_class,
            previously_used_exploratory_inputs=True,
        ),
        settings=dict(
            cases=args.cases,
            selected_layers=list(layers),
            weight_contract="per-output-channel-k256-symmetric-int8-upward-fp32-scale-v1",
            source_contract=family.source_contract,
            arithmetic=family.arithmetic,
            weight_bank=weights_record,
        ),
        cases=[],
        limitations=[
            "All 36 MLP linears change; convolutions, classifier and remaining operations retain native FP32. Old 18-output-projection controls are different scope.",
            "Fixed prepared W8 is identical across activation cases. weights8-only uses reconstructed FP32 weights and native FP32 Linear, a distinct declared arithmetic control.",
            "Complete source range is observed before the fine trial. Original source is retained until mode resolves; headers, conversion, buffers, ports, queues and observer costs remain necessary.",
            "These existing exploratory inputs are not an untouched holdout or full ImageNet population. No model or dataset is downloaded and no extra source/weight tensor copy is retained on disk.",
        ]
        + list(family.limitations),
    )
    arrays = dict(labels=targets)
    for case in args.cases:
        disk_guard()
        records, logits = {}, []
        if case == "native":
            context = nullcontext()
        elif case == "weights8":
            context = fixed_weights(layers, restored_bank)
        else:
            context = changed_linears(
                layers, integer_bank, case, records, encoder=family.encoder
            )
        with context:
            for index, image in enumerate(images):
                logits.append(model(image[None]).numpy().copy())
                if case == "native" and index == 0:
                    for handle in handles:
                        handle.remove()
                if (index + 1) % 10 == 0 or index + 1 == len(images):
                    print(
                        json.dumps(
                            dict(case=case, completed=index + 1, total=len(images))
                        ),
                        flush=True,
                    )
        values = np.concatenate(logits)
        if not np.isfinite(values).all():
            raise ArithmeticError("nonfinite model logits")
        arrays[case] = values
        totals = {
            key: sum(row.get(key, 0) for row in records.values())
            for key in {key for row in records.values() for key in row}
        }
        report["cases"].append(
            dict(
                name=case,
                metrics=metrics(values, targets, arrays["native"]),
                output_identity=array_identity(values),
                layers=records,
                totals=totals,
            )
        )
        if case == "native":
            whole = sum(row["mathematical_macs"] for row in events)
            selected = sum(
                row["mathematical_macs"] for row in events if row["layer"] in layers
            )
            report["geometry"] = dict(
                events=events,
                whole_mathematical_macs_per_image=whole,
                selected_mathematical_macs_per_image=selected,
                selected_fraction=selected / whole,
            )
        save_report(output / "report.json", report)
        print(
            json.dumps(dict(case=case, metrics=report["cases"][-1]["metrics"])),
            flush=True,
        )
    for index, image in enumerate(images):
        repeated = model(image[None]).numpy()
        np.testing.assert_array_equal(repeated, arrays["native"][index : index + 1])
    for name, layer in layers.items():
        assert (
            array_identity(layer.weight.detach().numpy())
            == weights_record[name]["original"]
        )
    path = output / "logits.npz"
    np.savez_compressed(path, **arrays)
    report.update(
        status="complete",
        arrays=str(path.relative_to(ROOT)),
        arrays_sha256=digest(path),
        native_repeat_identical=True,
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
