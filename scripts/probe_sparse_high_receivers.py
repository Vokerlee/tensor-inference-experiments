"""Execute sparse HIGH on all frozen SANA and selected full-row LTX receivers.

Fixed limits0/1/2/4, ordinary/valid-mean/FP32-range controls; every output and
source grid must match dense execution. Source routing/metadata and per-panel
weight/vector service stay separate. No new models or tensor copies are made.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from pinned_receiver_inputs import ReceiverInputs
from probe_sana_ragged_mean import SOURCES as ORIGINAL_SOURCES
from ragged_affine_projection import prepare_weights, project
from sparse_high_receiver import Receiver

ROOT = Path(__file__).resolve().parents[1]
MODES = {
    "a9": ("reference", "none"),
    "a9-valid-mean": ("reference", "valid"),
    "a9-fp32-valid-mean": ("fp32", "valid"),
}
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "sparse_high_receiver.py",
            "pinned_receiver_inputs.py",
            "bounded_bf16_parameters.py",
            *ORIGINAL_SOURCES,
        )
    )
)


@torch.inference_mode()
def evaluate(
    values, weights, bias, historical=None, ltx_plain=None, *, fuse_integer_center=False
):
    inputs = torch.from_numpy(values.reshape(-1, values.shape[-1])).to(
        "cuda", torch.bfloat16
    )
    assert np.array_equal(inputs.float().cpu().numpy(), values.reshape(inputs.shape))
    prepared = prepare_weights(weights, bias)
    outputs = []
    for name, (arithmetic, mean) in MODES.items():
        expected, base = project(
            inputs, prepared, bits=9, arithmetic=arithmetic, mean=mean
        )
        fingerprint = array_identity(expected.cpu().numpy())
        if historical is not None:
            previous = next(o for o in historical["outputs"] if o["mode"] == name)
            assert fingerprint == previous["fp32_identity"]
            for field in (
                "source_grid_sha256",
                "offset_metadata_sha256",
                "weight_grid_sha256",
            ):
                assert base[field] == previous[field]
        if name == "a9" and ltx_plain is not None:
            assert (
                array_identity(expected.cpu().numpy().reshape(2, 128, 128)) == ltx_plain
            )
        for limit in (0, 1, 2, 4):
            receiver = Receiver(limit=limit, fuse_integer_center=fuse_integer_center)
            actual, record = project(
                inputs,
                prepared,
                bits=9,
                arithmetic=arithmetic,
                mean=mean,
                receiver=receiver,
            )
            assert array_identity(actual.cpu().numpy()) == fingerprint
            assert array_identity(
                actual.to(torch.bfloat16).float().cpu().numpy()
            ) == array_identity(expected.to(torch.bfloat16).float().cpu().numpy())
            for field in (
                "source_grid_sha256",
                "offset_metadata_sha256",
                "weight_grid_sha256",
            ):
                assert record[field] == base[field]
            source = record["receiver_work"]["sources"]
            panels = (weights.shape[0] + 127) // 128
            raw = source["raw_degree_histogram"]
            # Independent descriptor-free whole-K comparison: padding bits are
            # counted, even though their weight rows are known zeros.
            unmasked_dense = panels * sum(raw[d] for d in range(limit + 1, 256 - limit))
            unmasked_sparse = panels * sum(
                min(d, 256 - d) * raw[d] for d in range(257) if min(d, 256 - d) <= limit
            )
            outputs.append(
                dict(
                    mode=name,
                    limit=limit,
                    fp32_identity=fingerprint,
                    original_dense_host_high_calls=base["host_high_dot_calls"],
                    original_dense_logical_high_vectors=base[
                        "logical_high_dot_row_vectors"
                    ],
                    unmasked_high_dense_vectors=unmasked_dense,
                    unmasked_sparse_weight_row_reads=unmasked_sparse,
                    all_fp32_bf16_and_source_grids_exact=True,
                    **record,
                )
            )
    return outputs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=("sana", "ltx"), required=True)
    parser.add_argument(
        "--capture", type=Path, default=Path("results/sana-projection-capture-20261202")
    )
    parser.add_argument(
        "--frozen",
        type=Path,
        default=Path("results/sana-ragged-mean-receivers-v2-20261207/report.json"),
    )
    parser.add_argument(
        "--receiver",
        type=Path,
        default=Path("results/high-fifo-real-receiver-20261207/report.json"),
    )
    parser.add_argument(
        "--native-parent",
        type=Path,
        default=Path("results/ltx-portable-native-projections-v2-20261202"),
    )
    parser.add_argument(
        "--cuda-parent",
        type=Path,
        default=Path("results/cuda-affine-real-receiver-20261207/report.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fuse-integer-center", action="store_true")
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.backends.cuda.matmul.allow_tf32 = False
    report = dict(
        status="running",
        **provenance,
        scope=__doc__,
        network=args.network,
        calls=[],
        limitations=[
            "Frozen native inputs, not modified full-model trajectories.",
            "Actual CPU/CUDA functional sparse execution; no target sparse hardware synthesis or energy measurement.",
            "Source classification is host reference inspection, not an implemented hardware observer.",
            "Independent row histograms check unmasked routing counts, not physical storage/ports.",
        ],
    )
    if args.fuse_integer_center:
        report["integer_center_fusion_requested"] = True

    def save():
        save_report(args.output / "report.json", report)

    save()
    if args.network == "sana":
        parent = json.loads((args.capture / "report.json").read_text())
        frozen = json.loads(args.frozen.read_text())
        assert (
            parent["status"] == frozen["status"] == "complete"
            and parent["read_only_capture_matches_native_bytes"]
        )
        assert frozen["parent_report_sha256"] == digest(args.capture / "report.json")
        report.update(
            parent_report_sha256=digest(args.capture / "report.json"),
            frozen_report_sha256=digest(args.frozen),
        )
        for previous in parent["weights"]:
            path = args.capture / previous["arrays"]
            assert digest(path) == previous["arrays_sha256"]
            with np.load(path, allow_pickle=False) as data:
                weights = data["weight"]
            assert array_identity(weights) == previous["weight_identity"]
            for number, call in enumerate(parent["calls"]):
                if call["block"] != previous["block"]:
                    continue
                path = args.capture / call["arrays"]
                assert digest(path) == call["arrays_sha256"]
                with np.load(path, allow_pickle=False) as data:
                    values = data["source_rows"]
                historical = next(
                    c for c in frozen["calls"] if c["capture_call"] == number
                )
                report["calls"].append(
                    dict(
                        capture_call=number,
                        block=call["block"],
                        step=number // 28,
                        source_archive_sha256=digest(path),
                        outputs=evaluate(
                            values,
                            weights,
                            None,
                            historical=historical,
                            fuse_integer_center=args.fuse_integer_center,
                        ),
                    )
                )
                save()
                print("SPARSE_RECEIVER", "sana", number, flush=True)
        assert len(report["calls"]) == 56
    else:
        parents = json.loads(args.cuda_parent.read_text())
        assert parents["status"] == "complete"
        assert parents["receiver_sha256"] == digest(args.receiver)
        assert parents["native_parent_sha256"] == digest(
            args.native_parent / "report.json"
        )
        inputs = ReceiverInputs(ROOT, args.receiver, args.native_parent)
        report.update(
            receiver_sha256=digest(args.receiver),
            cuda_parent_sha256=digest(args.cuda_parent),
        )
        for values, weights, bias, previous in inputs.cases():
            old = next(
                c
                for c in parents["calls"]
                if all(c[k] == previous[k] for k in ("block", "step", "operation"))
            )
            plain = next(
                x["final_fp32_identity"] for x in old["outputs"] if x["bits"] == 9
            )
            report["calls"].append(
                dict(
                    block=previous["block"],
                    step=previous["step"],
                    operation=previous["operation"],
                    outputs=evaluate(
                        values,
                        weights,
                        bias,
                        ltx_plain=plain,
                        fuse_integer_center=args.fuse_integer_center,
                    ),
                )
            )
            save()
            print(
                "SPARSE_RECEIVER",
                "ltx",
                previous["block"],
                previous["step"],
                previous["operation"],
                flush=True,
            )
        assert len(report["calls"]) == 12
        report.update(
            selected_parameters=inputs.selected_parameters,
            parameter_payload_bytes_read=inputs.reader.payload_bytes_read,
        )
    report.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    save()


if __name__ == "__main__":
    main()
