"""Execute exact byte-window receivers against hash-pinned SANA/LTX projections.

Both baseline and current-header windows use thresholds4/8/16/32. Every FP32
and stored BF16 output must match the earlier dense receiver, with identical
source/weight grids and floating metadata. Independent histogram counts bind
all array, sparse weight-row and integer/floating restoration work.
"""

import argparse
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from byte_window_receiver import Receiver
from experiment_evidence import source_provenance, save_report, complete_report
from frozen_affine9_sources import sana_sources
from pinned_receiver_inputs import ReceiverInputs
from probe_sparse_high_receivers import SOURCES as ORIGINAL_SOURCES
from ragged_affine_projection import prepare_weights, project

ROOT = Path(__file__).resolve().parents[1]
MODES = {"a9": ("reference", "none"), "a9-fp32-valid-mean": ("fp32", "valid")}
LIMITS = (4, 8, 16, 32)
FAMILIES = ("binary", "header")
PRODUCT_FIELDS = {
    "logical_low_array_vectors": "low_vectors",
    "logical_high_array_vectors": "high_vectors",
    "sparse_weight_row_reads": "sparse_weight_rows",
    "sparse_integer_vector_adds": "sparse_vector_adds",
    "signed_sparse_weight_rows": "negative_sparse_weight_rows",
    "integer_center_vector_uses": "nonzero_integer_center_vectors",
    "floating_offset_vector_uses": "floating_offset_vectors",
}
SOURCE_FIELDS = {
    "source_center_updates": "source_center_updates",
    "additional_source_selector_bits": "additional_source_selector_bits",
    "additional_source_counter_bits": "additional_source_counter_bits",
    "sparse_index_bits": "signed_index_bits",
}


def cases(network):
    """Use already local payloads, with hash checks before opening parameters."""
    frozen_path = (
        ROOT / f"results/fused-center-{network}-receivers-20261208/report.json"
    )
    frozen = complete_report(frozen_path.parent)
    if network == "sana":
        capture = ROOT / "results/sana-projection-capture-20261202"
        parent = complete_report(capture)
        weights = {record["block"]: record for record in parent["weights"]}
        current_block, cached = None, None
        for tags, values, previous in sana_sources(ROOT, capture, frozen_path):
            if current_block != tags["block"]:
                entry = weights[tags["block"]]
                path = capture / entry["arrays"]
                assert digest(path) == entry["arrays_sha256"]
                with np.load(path, allow_pickle=False) as archive:
                    cached = archive["weight"]
                assert array_identity(cached) == entry["weight_identity"]
                current_block = tags["block"]
            yield tags, values, cached, None, previous
    else:
        reader = ReceiverInputs(
            ROOT,
            ROOT / "results/high-fifo-real-receiver-20261207/report.json",
            ROOT / "results/ltx-portable-native-projections-v2-20261202",
        )
        assert frozen["receiver_sha256"] == digest(
            ROOT / "results/high-fifo-real-receiver-20261207/report.json"
        )
        previous = {(c["block"], c["step"], c["operation"]): c for c in frozen["calls"]}
        for values, weights, bias, record in reader.cases():
            tags = {key: record[key] for key in ("block", "step", "operation")}
            tags["network"] = network
            tags["source_archive_sha256"] = record["source_archive_sha256"]
            old = previous[tags["block"], tags["step"], tags["operation"]]
            yield tags, values, weights, bias, old


@torch.inference_mode()
def evaluate(values, weights, bias, previous):
    inputs = torch.from_numpy(values.reshape(-1, values.shape[-1])).to(
        "cuda", torch.bfloat16
    )
    assert np.array_equal(inputs.float().cpu().numpy(), values.reshape(inputs.shape))
    prepared = prepare_weights(weights, bias)
    outputs = []
    for mode, (arithmetic, mean) in MODES.items():
        baseline, old = project(
            inputs, prepared, bits=9, arithmetic=arithmetic, mean=mean
        )
        expected = array_identity(baseline.cpu().numpy())
        stored = array_identity(baseline.to(torch.bfloat16).float().cpu().numpy())
        historical = next(o for o in previous["outputs"] if o["mode"] == mode)
        assert expected == historical["fp32_identity"]
        for key in (
            "source_grid_sha256",
            "weight_grid_sha256",
            "offset_metadata_sha256",
        ):
            assert old[key] == historical[key]
        for family in FAMILIES:
            for limit in LIMITS:
                actual, record = project(
                    inputs,
                    prepared,
                    bits=9,
                    arithmetic=arithmetic,
                    mean=mean,
                    receiver=Receiver(limit=limit, family=family),
                )
                assert array_identity(actual.cpu().numpy()) == expected
                assert (
                    array_identity(actual.to(torch.bfloat16).float().cpu().numpy())
                    == stored
                )
                for key in (
                    "source_grid_sha256",
                    "weight_grid_sha256",
                    "offset_metadata_sha256",
                ):
                    assert record[key] == old[key]
                assert (
                    record["receiver_work"]["products"][
                        "additional_policy_matrix_products"
                    ]
                    == 0
                )
                outputs.append(
                    dict(
                        mode=mode,
                        family=family,
                        limit=limit,
                        fp32_identity=expected,
                        bf16_expanded_identity=stored,
                        all_words_and_grids_exact=True,
                        **record,
                    )
                )
    return outputs


def audit_groups(calls, oracle, network):
    """Compare executed work with a separately implemented offline histogram."""
    totals = {}
    for call in calls:
        for output in call["outputs"]:
            key = f"{network}/{call['operation']}/{output['arithmetic']}"
            control = f"{output['family']}/limit{output['limit']}"
            total = totals.setdefault(key, {}).setdefault(control, {})
            work = output["receiver_work"]
            for domain, mapping in (
                ("products", PRODUCT_FIELDS),
                ("sources", SOURCE_FIELDS),
            ):
                for actual, expected in mapping.items():
                    total[expected] = total.get(expected, 0) + work[domain][actual]
    for key, controls in totals.items():
        for control, total in controls.items():
            expected = oracle["groups"][key]["controls"][control]
            for name, value in total.items():
                assert value == expected[name], (
                    key,
                    control,
                    name,
                    value,
                    expected[name],
                )
    return totals


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=("sana", "ltx"), required=True)
    parser.add_argument("--oracle-counts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = tuple(
        dict.fromkeys(
            (
                Path(__file__).name,
                "byte_window_receiver.py",
                "byte_window_selection.py",
                "frozen_affine9_sources.py",
                *ORIGINAL_SOURCES,
            )
        )
    )
    provenance = source_provenance(ROOT, sources)
    oracle = complete_report(args.oracle_counts.parent)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.5)
    report = dict(
        status="running",
        **provenance,
        scope=__doc__,
        network=args.network,
        oracle_sha256=digest(args.oracle_counts),
        calls=[],
        limitations=[
            "Functional CPU/CUDA execution with host classification, not a synthesized observer or timing/energy measurement.",
            "Fixed windows/threshold controls on frozen native inputs, not a full modified-network trajectory or acceptance threshold.",
            "Ordinary integer centers and pre-scale floating-mode restoration are charged separately; original floating offsets remain unchanged.",
            "Reference copied LOW/HIGH/center operands are not packed SRAM or zero-copy hardware views.",
        ],
    )
    for tags, values, weights, bias, previous in cases(args.network):
        report["calls"].append(
            dict(**tags, outputs=evaluate(values, weights, bias, previous))
        )
        save_report(args.output / "report.json", report)
        print("BYTE_WINDOW_RECEIVER", args.network, len(report["calls"]), flush=True)
    assert len(report["calls"]) == (56 if args.network == "sana" else 12)
    report.update(
        independent_histogram_totals=audit_groups(
            report["calls"], oracle, args.network
        ),
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
