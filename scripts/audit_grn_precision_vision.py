"""Rerun the whole changed model with independent GRN integer receivers.

Rebuild current source statistics, code/scales and dynamic weights for each
actual trajectory. Check every receiving output and saved trace, not just
stored logits. Surrounding native operators keep their pinned framework owner.
No producer wrapper, encoding or CPU integer product implementation is imported.
"""

import argparse
from contextlib import ExitStack, nullcontext
import json
import inspect
from pathlib import Path
import resource

import numpy as np
from PIL import Image
from timm.layers.mlp import GlobalResponseNormMlp
import torch
import torch.nn.functional as functional

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from grn_precision_replay import changed
from audit_grn_gain_placement import prepare
from probe_cpu_code_budget_vision import load_model


ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / ".cache/tensor-inference-experiments/datasets"


def open_arrays(stack, entry):
    path = (ROOT / entry["arrays"]).resolve()
    path.relative_to(ROOT)
    assert digest(path) == entry["arrays_sha256"]
    return stack.enter_context(np.load(path, allow_pickle=False))


def check_metrics(values, labels, reference, row):
    prediction = values.argmax(-1)
    assert row["samples"] == len(labels)
    assert row["predictions"] == prediction.tolist()
    assert row["top1_correct"] == int(np.count_nonzero(prediction == labels))
    assert row["top1_reference_agreement"] == int(
        np.count_nonzero(prediction == reference.argmax(-1))
    )
    delta = values.astype(np.float64) - reference.astype(np.float64)
    assert np.isclose(
        row["logit_rmse"], np.sqrt(np.mean(delta**2)), rtol=2e-12, atol=1e-14
    )
    assert np.isclose(
        row["logit_relative_l2"],
        np.linalg.norm(delta) / np.linalg.norm(reference.astype(np.float64)),
        rtol=2e-12,
        atol=1e-14,
    )


@torch.inference_mode()
def run(path):
    report = json.loads(path.read_text())
    assert report["status"] == "complete" and report["native_after_matches_bytes"]
    assert not report["experiments"]["dirty"]
    model, transform, _, checkpoint = load_model()
    model.to(memory_format=torch.contiguous_format)
    assert checkpoint == report["checkpoint"]
    mlps = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, GlobalResponseNormMlp)
    }
    assert list(mlps) == report["settings"]["selected_pairs"] and len(mlps) == 18
    assert (
        digest(Path(inspect.getsourcefile(GlobalResponseNormMlp)))
        == report["framework"]["mlp_implementation_sha256"]
    )
    assert (
        digest(Path(inspect.getsourcefile(type(next(iter(mlps.values())).grn))))
        == report["framework"]["grn_implementation_sha256"]
    )
    bank = {}
    for name, layer in mlps.items():
        native = layer.fc2.weight.numpy()
        q, s, w = prepare(native)
        offset = functional.linear(
            layer.grn.bias, torch.from_numpy(w), layer.fc2.bias
        ).numpy()
        old = report["weights"]["layers"][name]
        for key, value in (
            ("original_identity", native),
            ("codes_identity", q),
            ("steps_identity", s),
            ("reconstructed_identity", w),
            ("offset_identity", offset),
        ):
            assert old[key] == array_identity(value), (name, key)
        assert old["logical_codes_and_steps_bytes"] == q.nbytes + s.nbytes
        bank[name] = q, s, w, offset
    inputs, labels = [], []
    for item in report["dataset"]["manifest"]:
        original = (CACHE / item["path"]).resolve()
        original.relative_to(CACHE)
        assert digest(original) == item["sha256"]
        with Image.open(original) as image:
            value = transform(image.convert("RGB"))
        assert array_identity(value.numpy()) == item["processed_identity"]
        inputs.append(value)
        labels.append(item["target"])
    labels = np.array(labels, np.int64)
    native = np.concatenate(
        [model(image[None].contiguous()).numpy() for image in inputs]
    )
    results = []
    for row in report["cases"]:
        assert row["status"] == "complete" and row["inputs_complete"] == len(inputs)
        with ExitStack() as stack:
            stored = open_arrays(stack, row)
            np.testing.assert_array_equal(stored["labels"], labels)
            assert array_identity(stored["logits"]) == row["logits_identity"]
            traces = {}
            for entry in row["trace_shards"]:
                shard = open_arrays(stack, entry)
                for key in shard.files:
                    assert key not in traces
                    traces[key] = shard
            seen = 0
            index = 0

            def callback(name, expected, arrays):
                nonlocal seen
                call = row["calls"][seen]
                assert call["input_index"] == index
                assert (
                    call["layer"] == name + ".grn"
                    and call["receiving_layer"] == name + ".fc2"
                )
                for key, value in expected.items():
                    assert call[key] == value, (row["case"], seen, key)
                for key, value in arrays.items():
                    full = call["trace_prefix"] + "-" + key
                    np.testing.assert_array_equal(
                        traces[full][full].view(np.uint8), value.view(np.uint8)
                    )
                seen += 1

            outputs = []
            for index, image in enumerate(inputs):
                context = (
                    nullcontext()
                    if row["case"] == "native"
                    else changed(mlps, bank, row["case"], callback)
                )
                with context:
                    outputs.append(model(image[None].contiguous()).numpy())
            actual = np.concatenate(outputs)
            assert actual.tobytes() == stored["logits"].tobytes(), row["case"]
            assert (
                seen
                == len(row["calls"])
                == (0 if row["case"] == "native" else 18 * len(inputs))
            )
            expected_trace_keys = sum(
                2
                + (2 if call.get("effective_case", row["case"]) == "early8-w" else 0)
                + (
                    1
                    if call.get("effective_case", row["case"]).startswith("early")
                    else 0
                )
                + (
                    1
                    if call.get("effective_case", row["case"])
                    in ("early8-a", "bf16-post6", "bf16-post8")
                    else 0
                )
                for call in row["calls"]
            )
            assert len(traces) == expected_trace_keys
            check_metrics(actual, labels, native, row["metrics"])
            for key, value in row["totals"].items():
                assert value == sum(call[key] for call in row["calls"])
            assert row["maximum_single_retained_format_bytes"] == max(
                (call["prebarrier_retained_format_bytes"] for call in row["calls"]),
                default=0,
            )
            results.append(
                dict(
                    case=row["case"],
                    receiving_calls=seen,
                    model_outputs_byte_identical=True,
                    actual_current_traces_byte_identical=True,
                    metrics_recomputed=True,
                )
            )
            print(
                row["case"],
                seen,
                "current receiving calls and logits independently replayed",
                flush=True,
            )
    after = np.concatenate(
        [model(image[None].contiguous()).numpy() for image in inputs]
    )
    assert after.tobytes() == native.tobytes()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "grn_precision_replay.py",
            "audit_grn_gain_placement.py",
            "spatial_grn_replay.py",
            "probe_cpu_code_budget_vision.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    results = run(args.evidence)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent=dict(
                report=str(args.evidence.resolve().relative_to(ROOT)),
                sha256=digest(args.evidence),
            ),
            cases=results,
            receiving_calls=sum(row["receiving_calls"] for row in results),
            native_restore_byte_identical=True,
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ),
    )


if __name__ == "__main__":
    main()
