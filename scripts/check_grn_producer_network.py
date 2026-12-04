"""Substitute causal producer queries on actual audited whole-model trajectories.

This is numerical equivalence to a specified prior experiment, not an independent
integer oracle or a new population-quality measurement. The parent must have an
independent complete audit. Extra direct coding here is verification work and
is not proposed as a runtime hardware operation.
"""

import argparse
from contextlib import ExitStack
import inspect
import json
import os
from pathlib import Path
import resource

import numpy as np
from PIL import Image
from timm.layers.mlp import GlobalResponseNormMlp
import torch

from array_evidence_audit import array_identity, digest
from audit_grn_precision_vision import CACHE, open_arrays
from experiment_evidence import save_report, source_provenance
from grn_gain_placement import source as direct_source
from grn_precision_torch import changed_mlps, prepare
from grn_producer_source import source as producer_source
from probe_cpu_code_budget_vision import load_model


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "check_grn_producer_network.py",
    "grn_producer_source.py",
    "producer_range_join.py",
    "continuation_codec.py",
    "range_class_headers.py",
    "winograd_input_encoding.py",
    "grn_precision_torch.py",
    "grn_gain_placement.py",
    "shared_zero_cohorts.py",
    "cpu_int8_matrix.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
    "probe_cpu_code_budget_vision.py",
    "audit_grn_precision_vision.py",
)


def load_inputs(parent, transform):
    inputs = []
    for item in parent["dataset"]["manifest"]:
        path = (CACHE / item["path"]).resolve()
        path.relative_to(CACHE)
        assert digest(path) == item["sha256"]
        with Image.open(path) as image:
            value = transform(image.convert("RGB"))
        assert array_identity(value.numpy()) == item["processed_identity"]
        inputs.append(value)
    return inputs


@torch.inference_mode()
def run(args):
    provenance = source_provenance(ROOT, SOURCES)
    parent, audit = (json.loads(p.read_text()) for p in (args.parent, args.audit))
    assert parent["status"] == audit["status"] == "complete"
    assert not parent["experiments"]["dirty"] and not audit["experiments"]["dirty"]
    assert audit["parent"]["sha256"] == digest(args.parent)
    assert (
        parent["native_after_matches_bytes"] and audit["native_restore_byte_identical"]
    )
    model, transform, preprocessing, checkpoint = load_model()
    model.to(memory_format=torch.contiguous_format)
    assert (
        checkpoint == parent["checkpoint"]
        and preprocessing == parent["dataset"]["preprocessing"]
    )
    mlps = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, GlobalResponseNormMlp)
    }
    assert list(mlps) == parent["settings"]["selected_pairs"] and len(mlps) == 18
    assert (
        digest(Path(inspect.getsourcefile(GlobalResponseNormMlp)))
        == parent["framework"]["mlp_implementation_sha256"]
    )
    assert (
        digest(Path(inspect.getsourcefile(type(next(iter(mlps.values())).grn))))
        == parent["framework"]["grn_implementation_sha256"]
    )
    bank, weights = prepare(mlps)
    assert weights == parent["weights"]["layers"]
    inputs = load_inputs(parent, transform)
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        parents=[
            dict(report=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
            for p in (args.parent, args.audit)
        ],
        framework=dict(torch=torch.__version__, numpy=np.__version__),
        cases=[],
        limitations=[
            "Reused parent inputs, not an independent holdout",
            "Exactness is to the parent's declared algorithm, not FP32 model equivalence",
            "Native arithmetic, statistics and integer oracle have the same owner as the parent",
            "No causal lane/bank/port, source live-set or target energy is measured by framework inference",
            "Direct source recoding is offline checking work, not extra controller computation",
        ]
    )
    save_report(args.output / "report.json", report)
    try:
        native = next(row for row in parent["cases"] if row["case"] == "native")
        with ExitStack() as stack:
            saved = open_arrays(stack, native)
            for index, image in enumerate(inputs):
                assert (
                    model(image[None].contiguous()).numpy().tobytes()
                    == saved["logits"][index : index + 1].tobytes()
                )
            first_native = saved["logits"][:1].copy()
        for case in args.cases:
            previous = next(row for row in parent["cases"] if row["case"] == case)
            source_calls = []
            current = dict(case=case, status="running", source_calls=source_calls)
            report["cases"].append(current)
            records, outputs = [], []
            index = 0

            def encode(values, source_case):
                original = direct_source(values, source_case)
                actual = producer_source(values, source_case)
                for key in ("codes", "exponents", "widths"):
                    a, b = getattr(original, key), getattr(actual, key)
                    assert (
                        a.dtype == b.dtype
                        and a.shape == b.shape
                        and a.tobytes() == b.tobytes()
                    ), key
                assert (
                    actual.shape == original.shape
                    and actual.transformed == original.transformed
                )
                expected = previous["calls"][len(records)]
                assert array_identity(values) == expected["source_identity"]
                source_calls.append(
                    dict(
                        input_index=index,
                        layer=expected["layer"],
                        source_identity=array_identity(values),
                        code_identity=array_identity(actual.codes),
                        exponent_identity=array_identity(actual.exponents),
                        producer_panels=values.shape[-1] // 128,
                        exact_direct_query=True,
                    )
                )
                return actual

            with ExitStack() as stack:
                saved = open_arrays(stack, previous)
                for index, image in enumerate(inputs):
                    before = len(records)
                    with changed_mlps(
                        mlps, bank, case, records, {}, source_encoder=encode
                    ):
                        value = model(image[None].contiguous()).numpy()
                    assert (
                        value.tobytes() == saved["logits"][index : index + 1].tobytes()
                    ), (case, index)
                    for offset, record in enumerate(records[before:], start=before):
                        record["input_index"] = index
                        assert record == previous["calls"][offset], (
                            case,
                            index,
                            offset,
                        )
                    outputs.append(value)
                    current["inputs_complete"] = index + 1
                    if (index + 1) % 10 == 0:
                        save_report(args.output / "report.json", report)
                        print(
                            case,
                            index + 1,
                            "inputs: source codes, all records and logits exact",
                            flush=True,
                        )
                target = args.output / (case + ".npz")
                np.savez_compressed(
                    target, logits=np.concatenate(outputs), labels=saved["labels"]
                )
            assert len(records) == len(previous["calls"]) == 18 * len(inputs)
            current.update(
                status="complete",
                all_receiving_records_equal=True,
                all_logits_byte_identical=True,
                receiving_calls=len(records),
                arrays=str(target.relative_to(ROOT)),
                arrays_sha256=digest(target),
            )
            save_report(args.output / "report.json", report)
        assert (
            model(inputs[0][None].contiguous()).numpy().tobytes()
            == first_native.tobytes()
        )
        report.update(
            status="complete",
            native_before_all_images_equal=True,
            native_restored_first_image_equal=True,
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_report(args.output / "report.json", report)
    except Exception as error:
        report.update(status="failed", failure=repr(error))
        save_report(args.output / "report.json", report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=["early8-a", "early8-w", "shape-hybrid4"],
        default=["early8-a", "early8-w", "shape-hybrid4"],
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1" or len(set(args.cases)) != len(
        args.cases
    ):
        parser.error("offline existing inputs and unique cases required")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args)


if __name__ == "__main__":
    main()
